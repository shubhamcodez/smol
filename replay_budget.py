"""Train each saved proposal again at a longer wall-clock budget.

Reads scales/<size>/iterations/*.py. Writes scales/<size>/replay-<seconds>/metrics.jsonl.
Does not edit the search ledger or architecture.py. Refuses to start while
scale_experiment.py is running, because both processes load model.py.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import psutil

from loop import evaluate


ROOT = Path(__file__).resolve().parent
SCALES = ("10m", "50m", "100m", "150m", "200m")


def search_is_running() -> bool:
    for proc in psutil.process_iter(["cmdline"]):
        command = proc.info.get("cmdline") or []
        if any("scale_experiment.py" in part for part in command):
            return True
    return False


def saved_trials(scale_dir: Path, name: str) -> list[dict]:
    """Sources archived by the search, then any evaluator copies not already listed."""
    trials: list[dict] = []
    seen: set[str] = set()
    folder = scale_dir / "iterations"
    if folder.exists():
        for source in sorted(folder.glob("*.py")):
            meta_path = source.with_suffix(".json")
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            seen.add(source.stem)
            trials.append({"stem": source.stem, "source": source, "meta": meta})
    artifacts = scale_dir / "artifacts"
    if artifacts.exists():
        for run_dir in sorted(path for path in artifacts.iterdir() if path.is_dir()):
            source = run_dir / "source.py"
            if not source.exists():
                continue
            stem = run_dir.name[len(name) + 1 :] if run_dir.name.startswith(name + "-") else run_dir.name
            if stem in seen:
                continue
            candidate_path = run_dir / "candidate.json"
            metrics_path = run_dir / "metrics.json"
            candidate = {}
            if candidate_path.exists():
                candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
            elif metrics_path.exists():
                candidate = json.loads(metrics_path.read_text(encoding="utf-8")).get("candidate") or {}
            seen.add(stem)
            trials.append({"stem": stem, "source": source, "meta": {"candidate": candidate}})
    return trials


def replay_scale(name: str, budget_seconds: float) -> None:
    scale_dir = ROOT / "scales" / name
    sources = saved_trials(scale_dir, name)
    if not sources:
        print(f"[{name}] no saved sources", flush=True)
        return
    out_dir = scale_dir / f"replay-{int(budget_seconds)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "metrics.jsonl"
    done = set()
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line).get("stem"))
    model_path = ROOT / "model.py"
    backup = out_dir / "model.py.before-replay"
    if not backup.exists():
        shutil.copy2(model_path, backup)
    try:
        for trial in sources:
            stem = trial["stem"]
            source = trial["source"]
            if stem in done:
                continue
            meta = trial["meta"]
            candidate = meta.get("candidate")
            if not candidate:
                print(f"[{name}] {stem} has no candidate; skipping", flush=True)
                continue
            print(f"[{name}] {stem} {budget_seconds:.0f}s", flush=True)
            shutil.copy2(source, model_path)
            metrics = evaluate(
                out_dir / "candidate.json",
                candidate,
                f"{name}-{stem}",
                out_dir / "artifacts",
                budget_seconds,
                "cuda",
                64,
                32,
                None,
                [meta["paper_id"]] if meta.get("paper_id") else [],
                1337,
            )
            row = {
                "scale": name,
                "stem": stem,
                "iteration": meta.get("iteration"),
                "phase": meta.get("phase"),
                "paper_id": meta.get("paper_id") or "",
                "idea": meta.get("idea") or "",
                "budget_seconds": budget_seconds,
                "score": metrics.get("score"),
                "bpb": metrics.get("bpb"),
                "validation_loss": metrics.get("validation_loss"),
                "mean_benchmark_acc": metrics.get("mean_benchmark_acc"),
                "task_accuracy": metrics.get("task_accuracy"),
                "parameter_count": metrics.get("parameter_count"),
                "training_steps": metrics.get("training_steps"),
                "training_seconds": metrics.get("training_seconds"),
            }
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            print(f"[{name}] {stem} score {row['score']} bpb {row['bpb']}", flush=True)
    finally:
        if backup.exists():
            shutil.copy2(backup, model_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget-seconds", type=float, default=600.0)
    parser.add_argument("--scales", default=",".join(SCALES))
    args = parser.parse_args()
    if search_is_running():
        raise SystemExit("scale_experiment.py is running; the replay waits until that process exits")
    for name in [part.strip() for part in args.scales.split(",") if part.strip()]:
        replay_scale(name, args.budget_seconds)


if __name__ == "__main__":
    main()
