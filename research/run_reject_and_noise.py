"""Fresh-seed same-seed noise + promote a sample of near-miss rejects.

1) Fresh seeds {1342,1343,1344}: unmodified base and champion at 10M (paired).
2) Reject promotes: LFM/MoE near-miss discards at 10M/50M/100M/200M.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "experiment-mamba"))

from hparams import exp2_candidate  # noqa: E402
from loop import evaluate  # noqa: E402
from scale_experiment import SCALES  # noqa: E402

OUT = ROOT / "research" / "ablations"
ART = OUT / "artifacts"
RESULTS = OUT / "results.jsonl"
STEPS = 2048
FRESH_SEEDS = [1342, 1343, 1344]

FAMILY_BASE = {
    "transformer": ROOT / "base.py",
    "mamba": ROOT / "research" / "experiment-mamba" / "base.py",
    "lfm": ROOT / "research" / "experiment-lfm" / "base.py",
    "moe": ROOT / "research" / "experiment-moe" / "base.py",
}
FAMILY_CHAMP = {
    "transformer": ROOT / "research" / "experiment2" / "model.kept.py",
    "mamba": ROOT / "research" / "experiment-mamba" / "model.kept.py",
    "lfm": ROOT / "research" / "experiment-lfm" / "model.kept.py",
    "moe": ROOT / "research" / "experiment-moe" / "model.kept.py",
}

# Near-miss rejects with saved sources (improving but |delta|<eps, or mild worse).
REJECTS = [
    ("lfm", 44, "Squared ReLU near-miss"),
    ("lfm", 32, "Bias on near-miss"),
    ("lfm", 38, "LR×0.5 mild-worse"),
    ("moe", 35, "WD cap near-miss"),
    ("moe", 94, "aux 0.001 near-miss"),
    ("moe", 37, "Dropout 0.1 mild-worse"),
]


def scale_by_name(name: str) -> dict[str, Any]:
    for scale in SCALES:
        if scale["name"] == name:
            return scale
    raise SystemExit(f"unknown scale {name}")


def done_keys() -> set[str]:
    if not RESULTS.exists():
        return set()
    keys = set()
    for line in RESULTS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("status") == "ok":
            keys.add(row["key"])
    return keys


def append_row(row: dict[str, Any]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with RESULTS.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def reject_source(family: str, iteration: int) -> Path:
    return (
        ROOT
        / "research"
        / f"experiment-{family}"
        / "artifacts"
        / f"{family}-i{iteration:03d}-10m"
        / "source.py"
    )


def run_one(
    *,
    key: str,
    family: str,
    scale_name: str,
    phase: str,
    seed: int,
    beta2: float,
    idea: str,
    source: Path,
    keep_iter: int | None = None,
) -> None:
    if key in done_keys():
        print(f"[skip] {key}", flush=True)
        return
    if not source.exists():
        row = {
            "key": key,
            "status": "crash",
            "phase": phase,
            "family": family,
            "error": f"missing source {source}",
        }
        append_row(row)
        print(f"[crash] {key}: missing source", flush=True)
        return
    shutil.copy2(source, ROOT / "model.py")
    scale = scale_by_name(scale_name)
    candidate = exp2_candidate(scale, seed=seed, beta2=beta2)
    run_id = key.replace("/", "_").replace("=", "")
    cand_path = OUT / f"{run_id}-candidate.json"
    OUT.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    cand_path.write_text(json.dumps(candidate, indent=2) + "\n", encoding="utf-8")
    print(f"[run] {key} src={source.name}", flush=True)
    t0 = time.perf_counter()
    try:
        metrics = evaluate(
            cand_path,
            candidate,
            run_id,
            ART,
            max(float(STEPS) * 5.0, 600.0),
            "cuda",
            64,
            32,
            None,
            [],
            int(seed),
            max_steps=STEPS,
        )
        row = {
            "key": key,
            "status": "ok",
            "phase": phase,
            "family": family,
            "scale": scale_name,
            "seed": seed,
            "beta2": beta2,
            "lr_mult": 1.0,
            "learning_rate": candidate["learning_rate"],
            "idea": idea,
            "keep_iter": keep_iter,
            "source": str(source),
            "bpb": metrics.get("bpb"),
            "score": metrics.get("score"),
            "mean_benchmark_acc": metrics.get("mean_benchmark_acc"),
            "parameter_count": metrics.get("parameter_count"),
            "training_steps": metrics.get("training_steps"),
            "training_seconds": metrics.get("training_seconds"),
            "wall_seconds": time.perf_counter() - t0,
            "run_id": run_id,
        }
        print(f"[ok] {key} bpb={row['bpb']}", flush=True)
    except Exception as exc:
        row = {
            "key": key,
            "status": "crash",
            "phase": phase,
            "family": family,
            "scale": scale_name,
            "seed": seed,
            "idea": idea,
            "keep_iter": keep_iter,
            "source": str(source),
            "error": str(exc)[:500],
            "traceback": traceback.format_exc()[-1000:],
            "wall_seconds": time.perf_counter() - t0,
        }
        print(f"[crash] {key}: {exc}", flush=True)
    append_row(row)


def jobs_fresh_seed_noise() -> list[dict[str, Any]]:
    jobs = []
    for family in ["mamba", "lfm", "moe", "transformer"]:
        for seed in FRESH_SEEDS:
            # two identical unmodified runs -> same-seed repeatability on fresh seeds
            for rep in (1, 2):
                jobs.append(
                    {
                        "key": f"fresh_noise/{family}/base/10m/seed{seed}/rep{rep}",
                        "family": family,
                        "scale_name": "10m",
                        "phase": "fresh_same_seed_noise",
                        "seed": seed,
                        "beta2": 0.95,
                        "idea": f"unmodified base fresh-seed repeat {rep}",
                        "source": FAMILY_BASE[family],
                        "keep_iter": None,
                    }
                )
            jobs.append(
                {
                    "key": f"fresh_noise/{family}/champ/10m/seed{seed}",
                    "family": family,
                    "scale_name": "10m",
                    "phase": "fresh_champ_seed",
                    "seed": seed,
                    "beta2": 0.95,
                    "idea": "champion on fresh seed",
                    "source": FAMILY_CHAMP[family],
                    "keep_iter": {"mamba": 11, "lfm": 11, "moe": 34, "transformer": 58}[family],
                }
            )
    return jobs


def jobs_reject_promotes() -> list[dict[str, Any]]:
    jobs = []
    for family, it, idea in REJECTS:
        src = reject_source(family, it)
        for scale_name in ["10m", "50m", "100m", "200m"]:
            jobs.append(
                {
                    "key": f"reject_promo/{family}/i{it}/{scale_name}/seed1337",
                    "family": family,
                    "scale_name": scale_name,
                    "phase": "reject_promote",
                    "seed": 1337,
                    "beta2": 0.95,
                    "idea": idea,
                    "source": src,
                    "keep_iter": it,
                }
            )
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["all", "noise", "rejects"], default="all")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    lock = OUT / "reject_noise.pid"
    # Exclusive create so a second simultaneous launch exits.
    try:
        fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(str(os.getpid()) + "\n")
    except FileExistsError:
        print(f"[ablations] lock {lock} exists; exiting", flush=True)
        return
    jobs: list[dict[str, Any]] = []
    if args.suite in {"all", "noise"}:
        jobs.extend(jobs_fresh_seed_noise())
    if args.suite in {"all", "rejects"}:
        jobs.extend(jobs_reject_promotes())
    print(f"[ablations] {len(jobs)} jobs; {len(done_keys())} done keys", flush=True)
    try:
        for job in jobs:
            run_one(**job)
        print("[ablations] suite finished", flush=True)
    finally:
        try:
            lock.unlink(missing_ok=True)
        except OSError:
            pass


if __name__ == "__main__":
    main()
