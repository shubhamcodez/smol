"""Fixed-step transfer matrix for Study 1 kept architectures.

Trains each scales/<source>/architecture.py at every Study 1 width for the same
optimizer step count. Writes scales/transfer-v2/metrics.jsonl. Does not touch
search ledgers or architecture.py files. Refuses while scale_experiment.py runs.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import psutil

from loop import evaluate
from scale_experiment import SCALES, candidate_for, scale_dir


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.py"
OUT_ROOT = ROOT / "scales" / "transfer-v2"
DEFAULT_STEPS = 200


def search_is_running() -> bool:
    for proc in psutil.process_iter(["cmdline"]):
        command = proc.info.get("cmdline") or []
        if any("scale_experiment.py" in part for part in command):
            return True
    return False


def load_best(scale_name: str) -> dict[str, Any]:
    path = scale_dir({"name": scale_name}) / "best.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_log() -> list[dict[str, Any]]:
    path = OUT_ROOT / "metrics.jsonl"
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def done_keys(rows: list[dict[str, Any]]) -> set[tuple[str, str]]:
    keys: set[tuple[str, str]] = set()
    for row in rows:
        if row.get("status") == "crash":
            continue
        source = str(row.get("source") or "")
        target = str(row.get("target") or "")
        if source and target:
            keys.add((source, target))
    return keys


def append_row(row: dict[str, Any]) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with (OUT_ROOT / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def run_cell(
    source: dict[str, Any],
    target: dict[str, Any],
    steps: int,
    model_backup: Path,
) -> None:
    source_name = source["name"]
    target_name = target["name"]
    arch = scale_dir(source) / "architecture.py"
    if not arch.exists():
        append_row(
            {
                "source": source_name,
                "target": target_name,
                "status": "crash",
                "steps_requested": steps,
                "idea": f"missing architecture at {arch}",
                "score": None,
                "bpb": None,
            }
        )
        print(f"[{source_name}->{target_name}] missing architecture", flush=True)
        return

    best = load_best(source_name)
    candidate = candidate_for(
        target,
        learning_rate=float(best.get("learning_rate") or 3e-4),
        weight_decay=float(best.get("weight_decay") or 0.1),
    )
    run_id = f"xfer-{source_name}-at-{target_name}-s{steps}"
    shutil.copy2(arch, MODEL_PATH)
    print(
        f"[{source_name}->{target_name}] {steps} steps lr={candidate['learning_rate']} wd={candidate['weight_decay']}",
        flush=True,
    )
    try:
        metrics = evaluate(
            OUT_ROOT / f"{run_id}-candidate.json",
            candidate,
            run_id,
            OUT_ROOT / "artifacts",
            max(float(steps) * 5.0, 600.0),
            "cuda",
            64,
            32,
            None,
            [f"keep:{source_name}"],
            1337,
            max_steps=steps,
        )
    except Exception as error:
        append_row(
            {
                "source": source_name,
                "target": target_name,
                "status": "crash",
                "steps_requested": steps,
                "idea": str(error)[:300],
                "score": None,
                "bpb": None,
            }
        )
        print(f"[{source_name}->{target_name}] crash {error}", flush=True)
        return
    finally:
        if model_backup.exists():
            shutil.copy2(model_backup, MODEL_PATH)

    trained = metrics.get("candidate") or candidate
    trained_steps = int(metrics.get("training_steps") or 0)
    seq = int(trained.get("max_seq_len") or candidate["max_seq_len"])
    batch = int(trained.get("batch_size") or candidate["batch_size"])
    append_row(
        {
            "source": source_name,
            "target": target_name,
            "status": "ok",
            "steps_requested": steps,
            "score": metrics.get("score"),
            "bpb": metrics.get("bpb"),
            "validation_loss": metrics.get("validation_loss"),
            "mean_benchmark_acc": metrics.get("mean_benchmark_acc"),
            "task_accuracy": metrics.get("task_accuracy"),
            "parameter_count": metrics.get("parameter_count"),
            "training_seconds": metrics.get("training_seconds"),
            "training_steps": trained_steps,
            "tokens": trained_steps * batch * seq,
            "learning_rate": trained.get("learning_rate"),
            "weight_decay": trained.get("weight_decay"),
            "run_id": metrics.get("run_id"),
            "source_best_iteration": best.get("iteration"),
            "source_best_paper_id": best.get("paper_id"),
        }
    )
    print(
        f"[{source_name}->{target_name}] score {metrics.get('score')} bpb {metrics.get('bpb')} steps {trained_steps}",
        flush=True,
    )


def format_matrix(rows: list[dict[str, Any]], field: str) -> str:
    names = [scale["name"] for scale in SCALES]
    by_pair = {
        (str(row.get("source")), str(row.get("target"))): row
        for row in rows
        if row.get("status") == "ok"
    }
    header = "| source \\ target | " + " | ".join(names) + " |"
    sep = "|---|" + "|".join(["---:"] * len(names)) + "|"
    lines = [header, sep]
    for source in names:
        cells = []
        for target in names:
            row = by_pair.get((source, target))
            if not row or row.get(field) is None:
                cells.append("")
            else:
                cells.append(f"{float(row[field]):.3f}")
        lines.append(f"| {source} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(rows: list[dict[str, Any]], steps: int) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    ok = sum(1 for row in rows if row.get("status") == "ok")
    crash = sum(1 for row in rows if row.get("status") == "crash")
    text = (
        f"# Fixed-step transfer matrix ({steps} steps)\n\n"
        f"Logged cells: {len(rows)} (ok={ok}, crash={crash}). "
        "Each cell trains a Study 1 kept architecture at a target width from scratch.\n\n"
        "## Score (lower better)\n\n"
        f"{format_matrix(rows, 'score')}\n\n"
        "## Bits per byte\n\n"
        f"{format_matrix(rows, 'bpb')}\n"
    )
    (OUT_ROOT / "report.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--sources", default=",".join(scale["name"] for scale in SCALES))
    parser.add_argument("--targets", default=",".join(scale["name"] for scale in SCALES))
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.steps < 1:
        raise SystemExit("--steps must be positive")

    rows = load_log()
    if args.report_only:
        write_report(rows, args.steps)
        return
    if search_is_running():
        raise SystemExit("scale_experiment.py is running; wait for the GPU")

    source_names = {name.strip() for name in args.sources.split(",") if name.strip()}
    target_names = {name.strip() for name in args.targets.split(",") if name.strip()}
    sources = [scale for scale in SCALES if scale["name"] in source_names]
    targets = [scale for scale in SCALES if scale["name"] in target_names]
    done = done_keys(rows)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    backup = OUT_ROOT / "model.py.before-transfer"
    if not backup.exists():
        shutil.copy2(MODEL_PATH, backup)

    try:
        for source in sources:
            for target in targets:
                key = (source["name"], target["name"])
                if key in done:
                    print(f"[{source['name']}->{target['name']}] already logged", flush=True)
                    continue
                run_cell(source, target, args.steps, backup)
    finally:
        if backup.exists():
            shutil.copy2(backup, MODEL_PATH)

    write_report(load_log(), args.steps)


if __name__ == "__main__":
    main()
