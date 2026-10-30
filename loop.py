"""A bounded hill-climbing research loop with an append-only experiment ledger."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from checkpointing import checkpoint_paths
from grok_propose import find_method_paper, load_api_key, propose_architecture
from research_notes import context_for_prompt, note_path as research_note_path, set_decision, write_note
from papers import append_row, known_ids, paper_url, utc_now
from scores import record_our_run, seed_references


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.py"
MODEL_KEEP = ROOT / "checkpoints" / "model_keep.py"
MODEL_BASELINE = ROOT / "checkpoints" / "model_baseline.py"
MIN_IMPROVEMENT = 1e-2
LEDGER_COLUMNS = [
    "timestamp_utc",
    "run_id",
    "status",
    "score",
    "bpb",
    "validation_loss",
    "mean_benchmark_acc",
    "parameter_count",
    "training_backend",
    "paper_ids",
    "mutation",
    "candidate_json",
]


def canonical(candidate: dict[str, Any]) -> str:
    return json.dumps(candidate, sort_keys=True, separators=(",", ":"))


def short_hash(candidate: dict[str, Any]) -> str:
    return hashlib.sha256(canonical(candidate).encode("utf-8")).hexdigest()[:10]


_STATUS_COLOR = {
    "keep": "32",
    "baseline": "36",
    "discard": "33",
    "crash": "31",
}


def _log(label: str, message: str = "") -> None:
    padded = f"{label:<8}"
    color = _STATUS_COLOR.get(label)
    if color:
        padded = f"\033[{color}m{padded}\033[0m"
    print(f"{padded} {message}".rstrip(), flush=True)


def _score_text(metrics: dict[str, Any]) -> str:
    return (
        f"score {metrics['score']:.4f}    "
        f"bpb {metrics['bpb']:.4f}    "
        f"acc {float(metrics['mean_benchmark_acc']):.1%}"
    )


def write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def append_ledger(path: Path, metrics: dict[str, Any], status: str, mutation: str) -> None:
    exists = path.exists() and path.stat().st_size > 0
    paper_ids = metrics.get("paper_ids") or []
    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": metrics["run_id"],
        "status": status,
        "score": f'{metrics["score"]:.9f}',
        "bpb": f'{metrics["bpb"]:.9f}',
        "validation_loss": f'{metrics["validation_loss"]:.9f}',
        "mean_benchmark_acc": f'{metrics["mean_benchmark_acc"]:.9f}',
        "parameter_count": metrics["parameter_count"],
        "training_backend": metrics["training_backend"],
        "paper_ids": ",".join(paper_ids),
        "mutation": mutation,
        "candidate_json": canonical(metrics["candidate"]),
    }
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LEDGER_COLUMNS, delimiter="\t")
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def append_crash(
    path: Path,
    run_id: str,
    mutation: str,
    candidate: dict[str, Any],
    error: Exception,
    paper_ids: list[str],
) -> None:
    exists = path.exists() and path.stat().st_size > 0
    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "status": "crash",
        "score": "",
        "bpb": "",
        "validation_loss": "",
        "mean_benchmark_acc": "",
        "parameter_count": "",
        "training_backend": "",
        "paper_ids": ",".join(paper_ids),
        "mutation": f"{mutation}; {type(error).__name__}: {str(error)[:300]}",
        "candidate_json": canonical(candidate),
    }
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LEDGER_COLUMNS, delimiter="\t")
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def promote_checkpoint(run_dir: Path, best_root: Path) -> None:
    paths = checkpoint_paths(best_root)
    paths["dir"].mkdir(parents=True, exist_ok=True)
    for name in ("model.pt", "candidate.json", "metrics.json", "meta.json"):
        source = run_dir / name
        if source.exists():
            shutil.copy2(source, paths["dir"] / name)


def evaluate(
    candidate_path: Path,
    candidate: dict[str, Any],
    run_id: str,
    artifacts: Path,
    budget_seconds: float,
    training_backend: str,
    benchmark_limit: int,
    bpb_batches: int,
    init_checkpoint: Path | None,
    paper_ids: list[str],
    benchmark_seed: int,
    max_steps: int | None = None,
) -> dict[str, Any]:
    write_json(candidate_path, candidate)
    command = [
        sys.executable,
        str(ROOT / "fixed_benchmark.py"),
        "--candidate",
        str(candidate_path),
        "--run-id",
        run_id,
        "--artifacts",
        str(artifacts),
        "--budget-seconds",
        str(budget_seconds),
        "--training-backend",
        training_backend,
        "--benchmark-limit",
        str(benchmark_limit),
        "--benchmark-seed",
        str(benchmark_seed),
        "--bpb-batches",
        str(bpb_batches),
        "--paper-ids",
        ",".join(paper_ids),
    ]
    if init_checkpoint is not None:
        command.extend(["--init-checkpoint", str(init_checkpoint)])
    if max_steps is not None:
        command.extend(["--max-steps", str(max_steps)])
    completed = subprocess.run(
        command,
        cwd=ROOT,
        timeout=budget_seconds + 2400.0,
        check=False,
    )
    metrics_path = artifacts / run_id / "metrics.json"
    if completed.returncode == 0 and metrics_path.exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    raise RuntimeError(f"evaluator failed with exit code {completed.returncode}")


def snapshot_architecture(resume: bool) -> None:
    MODEL_KEEP.parent.mkdir(parents=True, exist_ok=True)
    if resume and MODEL_KEEP.exists():
        shutil.copy2(MODEL_KEEP, MODEL_PATH)
        _log("resume", f"architecture  {MODEL_KEEP}")
    else:
        shutil.copy2(MODEL_PATH, MODEL_KEEP)
    if not MODEL_BASELINE.exists():
        shutil.copy2(MODEL_PATH, MODEL_BASELINE)


def restore_architecture() -> None:
    if MODEL_KEEP.exists():
        shutil.copy2(MODEL_KEEP, MODEL_PATH)


def accept_architecture() -> None:
    MODEL_KEEP.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(MODEL_PATH, MODEL_KEEP)


def architecture_imports() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "from model import ModelConfig, TransformerLM; "
            "TransformerLM(ModelConfig(n_layer=2, n_embd=128, n_head=4, n_kv_head=2, "
            "intermediate_size=256, max_seq_len=128))",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=180,
        check=False,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout)[-1500:]
        raise RuntimeError(detail)


def write_progress_plot(ledger: Path, output: Path) -> None:
    """Save the kept / discarded / running-best chart. No window is opened."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not ledger.exists():
        return
    with ledger.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    points: list[tuple[str, float, str]] = []
    for row in rows:
        try:
            bpb = float(row["bpb"])
        except (TypeError, ValueError):
            continue
        points.append((row.get("status") or "", bpb, row.get("mutation") or ""))
    if not points:
        return

    kept_x: list[int] = []
    kept_y: list[float] = []
    kept_labels: list[str] = []
    discard_x: list[int] = []
    discard_y: list[float] = []
    running: list[float] = []
    best: float | None = None
    for index, (status, bpb, mutation) in enumerate(points):
        if status in {"baseline", "keep"}:
            label = "baseline" if status == "baseline" else mutation.split("||", 1)[0].strip()
            kept_x.append(index)
            kept_y.append(bpb)
            kept_labels.append((label or status)[:48])
            if best is None or bpb < best:
                best = bpb
        else:
            discard_x.append(index)
            discard_y.append(bpb)
        if best is None:
            best = bpb
        running.append(best)

    kept_improvements = sum(1 for status, _, _ in points if status == "keep")
    figure, axis = plt.subplots(figsize=(12, 6))
    axis.plot(range(len(points)), running, color="#3cb043", linewidth=2, label="Running best", zorder=2)
    axis.scatter(discard_x, discard_y, c="#b0b0b0", s=18, label="Discarded", zorder=3)
    axis.scatter(kept_x, kept_y, c="#3cb043", s=42, label="Kept", zorder=4)
    for x_pos, y_pos, label in zip(kept_x, kept_y, kept_labels):
        axis.annotate(
            label,
            (x_pos, y_pos),
            textcoords="offset points",
            xytext=(4, 6),
            rotation=35,
            fontsize=8,
            color="#2e8b34",
            ha="left",
            va="bottom",
        )
    axis.set_title(
        f"Autoresearch Progress: {len(points)} Experiments, {kept_improvements} Kept Improvements"
    )
    axis.set_xlabel("Experiment #")
    axis.set_ylabel("Validation BPB (lower is better)")
    axis.grid(True, color="#dddddd")
    axis.legend(frameon=False, loc="upper right")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)
    plt.close(figure)


def tail_text(path: Path, limit: int = 15) -> str:
    if not path.exists():
        return ""
    return "\n".join(path.read_text(encoding="utf-8").splitlines()[-limit:])


def remember_paper(paper_id: str, title: str, idea: str, url: str = "") -> None:
    if not paper_id or paper_id in known_ids(ROOT / "papers.tsv"):
        return
    if not url and re.fullmatch(r"\d{4}\.\d{4,5}", paper_id):
        url = paper_url(paper_id)
    append_row(
        ROOT / "papers.tsv",
        {
            "timestamp_utc": utc_now(),
            "arxiv_id": paper_id,
            "title": title,
            "venue": "",
            "year": "",
            "status": "read",
            "idea": " ".join(idea.split())[:400],
            "run_id": "",
            "notes": "proposed by grok",
            "url": url,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, default=ROOT / "candidate.json")
    parser.add_argument("--best", type=Path, default=ROOT / "best.json")
    parser.add_argument("--ledger", type=Path, default=ROOT / "results.tsv")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints" / "best")
    parser.add_argument("--resume-checkpoint", type=Path, default=None,
                        help="Warm-start from this checkpoint dir (default: checkpoints/best if present with --resume)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from --checkpoint-dir (candidate + weights)")
    parser.add_argument("--scores", type=Path, default=ROOT / "scores.tsv")
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--budget-seconds", type=float, default=30.0)
    parser.add_argument("--training-backend", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--benchmark-limit", type=int, default=64)
    parser.add_argument("--bpb-batches", type=int, default=32)
    parser.add_argument("--reset", action="store_true",
                        help="Delete best.json and results.tsv before starting")
    args = parser.parse_args()

    if args.iterations < 0:
        raise ValueError("iterations must be non-negative")
    if args.budget_seconds <= 0:
        raise ValueError("budget-seconds must be positive")
    args.artifacts.mkdir(parents=True, exist_ok=True)

    seed_references(args.scores)
    api_key = load_api_key()
    if not api_key:
        raise SystemExit("XAI_API_KEY is missing from .env")
    snapshot_architecture(args.resume)
    _log("loop", "each trial tries one new pretraining idea, then rewrites model.py")

    if args.reset:
        if args.ledger.exists():
            args.ledger.unlink()
        if args.best.exists():
            args.best.unlink()

    init_checkpoint: Path | None = None
    if args.resume or args.resume_checkpoint is not None:
        init_checkpoint = args.resume_checkpoint or args.checkpoint_dir
        ckpt_candidate = init_checkpoint / "candidate.json"
        if not (init_checkpoint / "model.pt").exists():
            raise SystemExit(f"cannot resume; missing {init_checkpoint / 'model.pt'}")
        if ckpt_candidate.exists():
            best = json.loads(ckpt_candidate.read_text(encoding="utf-8"))
            write_json(args.best, best)
            _log("resume", f"candidate  {ckpt_candidate}")
        else:
            best = json.loads((args.best if args.best.exists() else args.candidate).read_text(encoding="utf-8"))
    else:
        source = args.best if args.best.exists() else args.candidate
        best = json.loads(source.read_text(encoding="utf-8"))

    session = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    benchmark_seed = int(hashlib.sha256(session.encode("utf-8")).hexdigest()[:8], 16)
    # Every arm in this session starts from the same weights and the same 64-per-task draw.
    session_init: Path | None = None
    if init_checkpoint is not None:
        session_init = args.artifacts / f"{session}-init"
        if session_init.exists():
            shutil.rmtree(session_init)
        shutil.copytree(init_checkpoint, session_init)
    baseline_id = f"{session}-baseline-{short_hash(best)}"
    print(flush=True)
    _log("baseline", baseline_id)
    best_metrics = evaluate(
        args.candidate,
        best,
        baseline_id,
        args.artifacts,
        args.budget_seconds,
        args.training_backend,
        args.benchmark_limit,
        args.bpb_batches,
        session_init,
        [],
        benchmark_seed,
    )
    append_ledger(args.ledger, best_metrics, "baseline", "none")
    record_our_run(args.scores, best_metrics, "baseline")
    write_json(args.best, best)
    promote_checkpoint(args.artifacts / baseline_id, args.checkpoint_dir)
    resumed = "resumed" if best_metrics.get("resumed_from_checkpoint") else "fresh"
    _log("baseline", f"{_score_text(best_metrics)}    {resumed}")

    accepted = 0
    for index in range(args.iterations):
        trial_papers: list[str] = []
        note_path = None
        tried = context_for_prompt()
        try:
            print(flush=True)
            found = find_method_paper(
                api_key,
                results_tail=tail_text(args.ledger),
                papers_tail=tail_text(ROOT / "papers.tsv"),
                known=known_ids(ROOT / "papers.tsv"),
                tried=tried,
            )
            _log("search", f"{found['arxiv_id']}  {found['title']}")
            _log("", found["query"])
            arch = propose_architecture(
                api_key,
                MODEL_PATH.read_text(encoding="utf-8"),
                found,
                results_tail=tail_text(args.ledger),
                candidate_json=json.dumps(best, indent=2),
                best_score=float(best_metrics["score"]),
                tried=tried,
            )
            note_path = write_note(
                research_note_path(arch.paper_id),
                title=arch.paper_title,
                abstract=arch.abstract,
                core_idea=arch.idea,
                math_basis=arch.math_basis,
                source="paper",
                ident=arch.paper_id,
            )
            remember_paper(arch.paper_id, arch.paper_title, arch.idea)
            MODEL_PATH.write_text(arch.source, encoding="utf-8")
            architecture_imports()
        except Exception as error:
            restore_architecture()
            if note_path is not None:
                set_decision(note_path, "rejected", str(error))
            run_id = f"{session}-trial{index + 1:02d}-search"
            append_crash(args.ledger, run_id, "method search", best, error, [])
            _log("discard", f"{run_id}  {error}")
            continue
        proposal = best
        mutation = arch.idea
        paper_line = arch.paper_line
        trial_papers = [arch.paper_id]
        run_id = f"{session}-trial{index + 1:02d}-{short_hash(proposal)}"
        _log("trial", f"{index + 1:02d}  {mutation}")
        if paper_line:
            _log("paper", paper_line)
            mutation = f"{mutation} || {paper_line}"
        try:
            metrics = evaluate(
                args.candidate,
                proposal,
                run_id,
                args.artifacts,
                args.budget_seconds,
                args.training_backend,
                args.benchmark_limit,
                args.bpb_batches,
                session_init,
                trial_papers,
                benchmark_seed,
            )
        except Exception as error:
            write_json(args.candidate, best)
            restore_architecture()
            if note_path is not None:
                set_decision(note_path, "rejected", str(error))
            append_crash(args.ledger, run_id, mutation, proposal, error, trial_papers)
            _log("discard", f"{index + 1:02d}  {error}")
            continue

        improved = metrics["score"] < best_metrics["score"] - MIN_IMPROVEMENT
        status = "keep" if improved else "discard"
        if note_path is not None:
            set_decision(
                note_path,
                "accepted" if improved else "rejected",
                _score_text(metrics) + f"    vs best {float(metrics['score']) - float(best_metrics['score']):+.4f}",
            )
        append_ledger(args.ledger, metrics, status, mutation)
        record_our_run(args.scores, metrics, status)
        delta = float(metrics["score"]) - float(best_metrics["score"])
        _log(status, f"{_score_text(metrics)}    vs best {delta:+.4f}")
        if improved:
            best = proposal
            best_metrics = metrics
            accepted += 1
            write_json(args.best, best)
            promote_checkpoint(args.artifacts / run_id, args.checkpoint_dir)
            accept_architecture()
            for paper_id in trial_papers:
                subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "papers.py"),
                        "mark",
                        paper_id,
                        "--status",
                        "applied",
                        "--run-id",
                        run_id,
                    ],
                    cwd=ROOT,
                    check=False,
                    capture_output=True,
                    text=True,
                )
        else:
            restore_architecture()
            for paper_id in trial_papers:
                subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "papers.py"),
                        "mark",
                        paper_id,
                        "--status",
                        "rejected",
                        "--run-id",
                        run_id,
                    ],
                    cwd=ROOT,
                    check=False,
                    capture_output=True,
                    text=True,
                )
        write_json(args.candidate, best)

    summary = {
        "accepted_trials": accepted,
        "attempted_trials": args.iterations,
        "best_score": best_metrics["score"],
        "best_bpb": best_metrics["bpb"],
        "best_mean_benchmark_acc": best_metrics["mean_benchmark_acc"],
        "best_validation_loss": best_metrics["validation_loss"],
        "best_candidate": best,
        "checkpoint": str(args.checkpoint_dir.resolve()),
        "ledger": str(args.ledger.resolve()),
    }
    summary_path = args.artifacts / f"{session}-summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(flush=True)
    _log("done", f"{accepted}/{args.iterations} kept")
    _log(
        "best",
        f"score {best_metrics['score']:.4f}    "
        f"bpb {best_metrics['bpb']:.4f}    "
        f"acc {float(best_metrics['mean_benchmark_acc']):.1%}    "
        f"loss {best_metrics['validation_loss']:.4f}",
    )
    plot_path = ROOT / "progress.png"
    try:
        write_progress_plot(args.ledger, plot_path)
    except Exception as error:
        _log("plot", f"skipped  {error}")
    else:
        _log("plot", str(plot_path))


if __name__ == "__main__":
    main()
