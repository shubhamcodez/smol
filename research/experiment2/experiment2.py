"""Experiment 2: agent-edited model.py, 10M-first gate, promote on keep.

Does not call xAI. Edits are applied by the agent to research/experiment2/model.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXP))

from loop import evaluate  # noqa: E402
from papers import append_row, paper_url, utc_now  # noqa: E402
from scale_experiment import SCALES, record_citation  # noqa: E402
from hparams import exp2_candidate  # noqa: E402

MODEL_PATH = EXP / "model.py"  # working copy the agent edits
KEPT_PATH = EXP / "model.kept.py"  # last keep (never overwrite on discard)
ROOT_MODEL = ROOT / "model.py"
BASE_PATH = ROOT / "base.py"
STEPS_PATH = EXP / "steps.json"
LEDGER_PATH = EXP / "papers.tsv"
METRICS_PATH = EXP / "metrics.jsonl"
BEST_PATH = EXP / "best.json"
APPLIED_PATH = EXP / "applied_edits.json"
KEEP_EPS = 0.01
ITERATIONS = 100
PROMOTE_SCALES = [s for s in SCALES if s["name"] != "10m"]


def require_steps() -> int:
    if not STEPS_PATH.exists():
        raise SystemExit("steps.json missing (run calibration / restore steps.json).")
    payload = json.loads(STEPS_PATH.read_text(encoding="utf-8"))
    steps = int(payload["steps"])
    if steps < 1:
        raise SystemExit("invalid steps")
    return steps


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def install_model(source: Path) -> None:
    shutil.copy2(source, ROOT_MODEL)


def save_kept_model() -> None:
    """Persist the trained root model as the new keep + working copy."""
    shutil.copy2(ROOT_MODEL, KEPT_PATH)
    shutil.copy2(ROOT_MODEL, MODEL_PATH)


def restore_kept_model() -> None:
    """Throw away a failed candidate; put the last keep back everywhere."""
    source = KEPT_PATH if KEPT_PATH.exists() else MODEL_PATH
    shutil.copy2(source, MODEL_PATH)
    shutil.copy2(source, ROOT_MODEL)


def append_metric(row: dict[str, Any]) -> None:
    with METRICS_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def read_metrics() -> list[dict[str, Any]]:
    if not METRICS_PATH.exists():
        return []
    return [json.loads(line) for line in METRICS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]


def ensure_ledger() -> None:
    if LEDGER_PATH.exists():
        return
    LEDGER_PATH.write_text(
        "timestamp_utc\tarxiv_id\ttitle\tvenue\tyear\tstatus\tidea\trun_id\tnotes\turl\n",
        encoding="utf-8",
    )


def load_best() -> dict[str, Any]:
    if BEST_PATH.exists():
        return json.loads(BEST_PATH.read_text(encoding="utf-8"))
    return {}


def save_best(payload: dict[str, Any]) -> None:
    BEST_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def scale_by_name(name: str) -> dict[str, Any]:
    for scale in SCALES:
        if scale["name"] == name:
            return scale
    raise SystemExit(f"unknown scale {name}")


def train_one(
    *,
    iteration: int,
    phase: str,
    paper_id: str,
    idea: str,
    scale_name: str,
    steps: int,
    status_hint: str,
) -> dict[str, Any]:
    scale = scale_by_name(scale_name)
    candidate = exp2_candidate(scale)
    run_id = f"cursor-i{iteration:03d}-{scale_name}"
    artifacts = EXP / "artifacts"
    artifacts.mkdir(exist_ok=True)
    print(
        f"[exp2] i{iteration} {phase} {scale_name} {steps} steps lr={candidate['learning_rate']:.2e}",
        flush=True,
    )
    try:
        metrics = evaluate(
            EXP / f"{run_id}-candidate.json",
            candidate,
            run_id,
            artifacts,
            max(float(steps) * 5.0, 600.0),
            "cuda",
            64,
            32,
            None,
            [paper_id] if paper_id else [],
            1337,
            max_steps=steps,
        )
        row = {
            "iteration": iteration,
            "phase": phase,
            "status": status_hint,
            "paper_id": paper_id,
            "idea": idea,
            "scale": scale_name,
            "steps": steps,
            "bpb": metrics.get("bpb"),
            "score": metrics.get("score"),
            "mean_benchmark_acc": metrics.get("mean_benchmark_acc"),
            "parameter_count": metrics.get("parameter_count"),
            "training_steps": metrics.get("training_steps"),
            "learning_rate": candidate["learning_rate"],
            "weight_decay": candidate["weight_decay"],
            "model_sha256": file_hash(ROOT_MODEL),
            "run_id": metrics.get("run_id"),
            "editor": "experiment2",
        }
    except Exception as error:
        row = {
            "iteration": iteration,
            "phase": phase,
            "status": "crash",
            "paper_id": paper_id,
            "idea": str(error)[:300],
            "scale": scale_name,
            "steps": steps,
            "bpb": None,
            "parameter_count": scale["target"],
            "learning_rate": candidate["learning_rate"],
            "model_sha256": file_hash(ROOT_MODEL),
            "editor": "experiment2",
        }
        print(f"[exp2] crash {scale_name}: {error}", flush=True)
    append_metric(row)
    return row


def spearman(xs: list[float], ys: list[float]) -> float:
    def ranks(vals: list[float]) -> list[float]:
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        rank = [0.0] * len(vals)
        i = 0
        while i < len(vals):
            j = i
            while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                rank[order[k]] = avg
            i = j + 1
        return rank

    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    denx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    deny = math.sqrt(sum((b - my) ** 2 for b in ry))
    if denx == 0 or deny == 0:
        return 0.0
    return num / (denx * deny)


def slope_logparams_bpb(params: list[int], bpbs: list[float]) -> float:
    xs = [math.log(p) for p in params]
    ys = bpbs
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else 0.0


def analyze_widths(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [
        row
        for row in rows
        if row.get("bpb") is not None
        and row.get("parameter_count") is not None
        and row.get("scale") not in {"summary", "all", "10m-gate"}
        and row.get("status") != "crash"
    ]
    ok = sorted(ok, key=lambda row: int(row["parameter_count"]))
    if len(ok) < 2:
        return {"spearman": None, "slope": None, "adjacent_ordered": None, "mean_bpb": None}
    params = [int(row["parameter_count"]) for row in ok]
    bpbs = [float(row["bpb"]) for row in ok]
    adjacent_ok = all(bpbs[i] > bpbs[i + 1] for i in range(len(bpbs) - 1))
    return {
        "spearman": spearman([math.log(p) for p in params], bpbs),
        "slope": slope_logparams_bpb(params, bpbs),
        "adjacent_ordered": adjacent_ok,
        "mean_bpb": sum(bpbs) / len(bpbs),
        "bpb_by_scale": {row["scale"]: row["bpb"] for row in ok},
    }


def write_report(rows: list[dict[str, Any]], steps: int) -> None:
    by_iter: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_iter.setdefault(int(row["iteration"]), []).append(row)
    lines = [
        f"# Experiment 2 report (S={steps} steps, 10M-first gate)",
        "",
        "Editor: agent (no xAI). Gate: 10M BPB; promote on keep only.",
        "",
        "| Iter | Status | Paper | 10M BPB | mean BPB (promoted) | Spearman | slope |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for iteration in sorted(by_iter):
        group = by_iter[iteration]
        gate = next((r for r in group if r.get("scale") == "10m-gate"), None)
        summary = next((r for r in group if r.get("scale") == "summary"), None)
        head = gate or summary or group[0]
        bpb10 = next((r.get("bpb") for r in group if r.get("scale") == "10m"), None)
        status = head.get("status")
        mean = (summary or {}).get("mean_bpb")
        rho = (summary or {}).get("spearman")
        slope = (summary or {}).get("slope")
        lines.append(
            f"| {iteration} | {status} | {head.get('paper_id', '')} | "
            f"{'' if bpb10 is None else f'{float(bpb10):.4f}'} | "
            f"{'' if mean is None else f'{float(mean):.4f}'} | "
            f"{'' if rho is None else f'{float(rho):.3f}'} | "
            f"{'' if slope is None else f'{float(slope):.4f}'} |"
        )
    lines.append("")
    path = EXP / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[exp2] wrote {path}", flush=True)


def cmd_baseline(steps: int) -> None:
    ensure_ledger()
    if not MODEL_PATH.exists():
        shutil.copy2(BASE_PATH, MODEL_PATH)
    install_model(MODEL_PATH)
    row = train_one(
        iteration=0,
        phase="baseline",
        paper_id="",
        idea="base.py",
        scale_name="10m",
        steps=steps,
        status_hint="baseline",
    )
    if row.get("bpb") is None:
        raise SystemExit("baseline 10M failed")
    save_kept_model()
    save_best(
        {
            "iteration": 0,
            "bpb_10m": row["bpb"],
            "paper_id": "",
            "idea": "base.py",
            "model_sha256": row["model_sha256"],
        }
    )
    append_metric(
        {
            "iteration": 0,
            "phase": "baseline",
            "status": "baseline",
            "paper_id": "",
            "idea": "base.py",
            "scale": "10m-gate",
            "steps": steps,
            "bpb": row["bpb"],
            "editor": "experiment2",
        }
    )
    print(f"[exp2] baseline 10M BPB={row['bpb']:.4f}", flush=True)


def cmd_train_10m(args: argparse.Namespace, steps: int) -> None:
    ensure_ledger()
    if not MODEL_PATH.exists():
        raise SystemExit("model.py missing")
    install_model(MODEL_PATH)
    before = file_hash(MODEL_PATH)
    # Agent should have already written edits into MODEL_PATH; sync to root.
    install_model(MODEL_PATH)
    after = file_hash(ROOT_MODEL)
    if after == before and args.require_change:
        # Compare to previous kept hash in best.json if present
        best = load_best()
        if best.get("model_sha256") == after:
            raise SystemExit("model hash unchanged vs best — noop; apply a real code edit")

    row = train_one(
        iteration=args.iteration,
        phase="paper",
        paper_id=args.paper_id,
        idea=args.idea,
        scale_name="10m",
        steps=steps,
        status_hint="pending",
    )
    if row.get("status") == "crash" or row.get("bpb") is None:
        restore_kept_model()
        append_metric(
            {
                "iteration": args.iteration,
                "phase": "paper",
                "status": "crash",
                "paper_id": args.paper_id,
                "idea": args.idea,
                "scale": "10m-gate",
                "steps": steps,
                "bpb": None,
                "editor": "experiment2",
            }
        )
        _ledger(args, "rejected", "crash")
        print("[exp2] CRASH — restored kept model", flush=True)
        return

    best = load_best()
    best_bpb = float(best["bpb_10m"]) if best.get("bpb_10m") is not None else None
    bpb = float(row["bpb"])
    improved = best_bpb is not None and bpb <= best_bpb - KEEP_EPS
    status = "keep" if improved else "discard"
    append_metric(
        {
            "iteration": args.iteration,
            "phase": "paper",
            "status": status,
            "paper_id": args.paper_id,
            "idea": args.idea,
            "scale": "10m-gate",
            "steps": steps,
            "bpb": bpb,
            "best_bpb_10m": best_bpb,
            "delta_bpb": None if best_bpb is None else bpb - best_bpb,
            "model_sha256": row["model_sha256"],
            "editor": "experiment2",
        }
    )
    if improved:
        save_kept_model()
        save_best(
            {
                "iteration": args.iteration,
                "bpb_10m": bpb,
                "paper_id": args.paper_id,
                "idea": args.idea,
                "model_sha256": row["model_sha256"],
            }
        )
        _ledger(args, "applied", f"bpb_10m={bpb}")
        record_citation(
            {"arxiv_id": args.paper_id, "title": args.paper_id, "year": "20" + args.paper_id[:2]},
            "cursor",
            args.idea,
            "applied",
        )
        print(
            f"[exp2] KEEP 10M BPB={bpb:.4f} (best was {best_bpb:.4f}, Δ={bpb - best_bpb:+.4f}). "
            f"Run --promote next.",
            flush=True,
        )
    else:
        restore_kept_model()
        _ledger(args, "rejected", f"bpb_10m={bpb}")
        record_citation(
            {"arxiv_id": args.paper_id, "title": args.paper_id, "year": "20" + args.paper_id[:2]},
            "cursor",
            args.idea,
            "rejected",
        )
        delta = None if best_bpb is None else bpb - best_bpb
        print(
            f"[exp2] DISCARD 10M BPB={bpb:.4f} (best {best_bpb}, Δ={delta}). Restored kept model.",
            flush=True,
        )


def cmd_promote(args: argparse.Namespace, steps: int) -> None:
    ensure_ledger()
    install_model(MODEL_PATH)
    rows = []
    for scale in PROMOTE_SCALES:
        row = train_one(
            iteration=args.iteration,
            phase="paper",
            paper_id=args.paper_id,
            idea=args.idea,
            scale_name=scale["name"],
            steps=steps,
            status_hint="keep",
        )
        rows.append(row)
        if row.get("status") == "crash":
            print("[exp2] promote aborted after crash", flush=True)
            break
    # Include 10m row from metrics for analysis
    prior = [
        r
        for r in read_metrics()
        if int(r["iteration"]) == args.iteration and r.get("scale") == "10m"
    ]
    stats = analyze_widths(prior + rows)
    append_metric(
        {
            "iteration": args.iteration,
            "phase": "paper",
            "status": "keep",
            "paper_id": args.paper_id,
            "idea": args.idea,
            "scale": "summary",
            "steps": steps,
            "bpb": stats.get("mean_bpb"),
            "mean_bpb": stats.get("mean_bpb"),
            "spearman": stats.get("spearman"),
            "slope": stats.get("slope"),
            "adjacent_ordered": stats.get("adjacent_ordered"),
            "bpb_by_scale": stats.get("bpb_by_scale"),
            "editor": "experiment2",
        }
    )
    print(
        f"[exp2] promote done mean_bpb={stats.get('mean_bpb')} "
        f"rho={stats.get('spearman')} slope={stats.get('slope')}",
        flush=True,
    )


def _ledger(args: argparse.Namespace, status: str, notes: str) -> None:
    ensure_ledger()
    append_row(
        LEDGER_PATH,
        {
            "timestamp_utc": utc_now(),
            "arxiv_id": args.paper_id,
            "title": getattr(args, "title", None) or args.paper_id,
            "venue": "",
            "year": str(getattr(args, "year", None) or ("20" + args.paper_id[:2])),
            "status": status,
            "idea": args.idea,
            "run_id": f"cursor-i{args.iteration:03d}",
            "notes": notes,
            "url": paper_url(args.paper_id),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--train-10m", action="store_true")
    parser.add_argument("--promote", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--iteration", type=int, default=0)
    parser.add_argument("--paper-id", default="")
    parser.add_argument("--idea", default="")
    parser.add_argument("--title", default="")
    parser.add_argument("--year", default="")
    parser.add_argument(
        "--require-change",
        action="store_true",
        help="Refuse train-10m if model hash matches best kept hash",
    )
    args = parser.parse_args()
    steps = require_steps()
    EXP.mkdir(parents=True, exist_ok=True)

    if args.report_only:
        write_report(read_metrics(), steps)
        return
    if args.baseline:
        cmd_baseline(steps)
        write_report(read_metrics(), steps)
        return
    if args.train_10m:
        if not args.paper_id or not args.idea or args.iteration < 1:
            raise SystemExit("--train-10m needs --iteration >=1 --paper-id --idea")
        cmd_train_10m(args, steps)
        write_report(read_metrics(), steps)
        return
    if args.promote:
        if not args.paper_id or not args.idea or args.iteration < 1:
            raise SystemExit("--promote needs --iteration >=1 --paper-id --idea")
        cmd_promote(args, steps)
        write_report(read_metrics(), steps)
        return
    raise SystemExit("specify --baseline | --train-10m | --promote | --report-only")


if __name__ == "__main__":
    main()
