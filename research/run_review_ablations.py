"""Review ablations: transformer ladder, beta2+LR sweep, multi-seed 10M noise.

Writes append-only JSONL to research/ablations/results.jsonl and skips completed keys.
"""
from __future__ import annotations

import argparse
import json
import math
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
SEEDS = [1337, 1338, 1339, 1340, 1341]
LR_MULTS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]

FAMILY_BASE = {
    "transformer": ROOT / "base.py",
    "mamba": ROOT / "research" / "experiment-mamba" / "base.py",
    "lfm": ROOT / "research" / "experiment-lfm" / "base.py",
    "moe": ROOT / "research" / "experiment-moe" / "base.py",
}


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
        if row.get("status") in {"ok", "crash"}:
            keys.add(row["key"])
    return keys


def append_row(row: dict[str, Any]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with RESULTS.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def install_base(family: str) -> None:
    src = FAMILY_BASE[family]
    if not src.exists():
        raise SystemExit(f"missing base model for {family}: {src}")
    shutil.copy2(src, ROOT / "model.py")


def run_one(
    *,
    key: str,
    family: str,
    scale_name: str,
    phase: str,
    seed: int,
    beta2: float,
    lr_mult: float,
    idea: str,
) -> None:
    finished = done_keys()
    if key in finished:
        print(f"[skip] {key}", flush=True)
        return
    install_base(family)
    scale = scale_by_name(scale_name)
    candidate = exp2_candidate(scale, seed=seed, beta2=beta2)
    base_lr = float(candidate["learning_rate"])
    candidate["learning_rate"] = min(3e-3, max(1e-5, base_lr * float(lr_mult)))
    run_id = key.replace("/", "_").replace("=", "")
    cand_path = OUT / f"{run_id}-candidate.json"
    OUT.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    cand_path.write_text(json.dumps(candidate, indent=2) + "\n", encoding="utf-8")
    print(
        f"[run] {key} family={family} scale={scale_name} seed={seed} "
        f"beta2={beta2} lr={candidate['learning_rate']:.3e} ({lr_mult}x)",
        flush=True,
    )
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
            "lr_mult": lr_mult,
            "learning_rate": candidate["learning_rate"],
            "idea": idea,
            "bpb": metrics.get("bpb"),
            "score": metrics.get("score"),
            "mean_benchmark_acc": metrics.get("mean_benchmark_acc"),
            "parameter_count": metrics.get("parameter_count"),
            "last_train_loss": metrics.get("last_train_loss"),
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
            "beta2": beta2,
            "lr_mult": lr_mult,
            "idea": idea,
            "error": str(exc)[:500],
            "traceback": traceback.format_exc()[-1000:],
            "wall_seconds": time.perf_counter() - t0,
        }
        print(f"[crash] {key}: {exc}", flush=True)
    append_row(row)


def jobs_transformer_ladder() -> list[dict[str, Any]]:
    jobs = []
    for scale in SCALES:
        name = scale["name"]
        jobs.append(
            {
                "key": f"xfmr_ladder/{name}/seed1337/b2=0.95/lr1.0",
                "family": "transformer",
                "scale_name": name,
                "phase": "transformer_ladder",
                "seed": 1337,
                "beta2": 0.95,
                "lr_mult": 1.0,
                "idea": "unmodified transformer base ladder",
            }
        )
    return jobs


def jobs_beta2_lr_sweep() -> list[dict[str, Any]]:
    jobs = []
    for family in ["transformer", "mamba", "lfm", "moe"]:
        for mult in LR_MULTS:
            jobs.append(
                {
                    "key": f"beta2_lr/{family}/10m/seed1337/b2=0.999/lr{mult}",
                    "family": family,
                    "scale_name": "10m",
                    "phase": "beta2_lr_sweep",
                    "seed": 1337,
                    "beta2": 0.999,
                    "lr_mult": mult,
                    "idea": f"beta2=0.999 lr_mult={mult}",
                }
            )
    return jobs


def jobs_seed_noise() -> list[dict[str, Any]]:
    jobs = []
    for family in ["transformer", "mamba", "lfm", "moe"]:
        for seed in SEEDS:
            # default beta2 noise floor
            jobs.append(
                {
                    "key": f"seed_noise/{family}/10m/seed{seed}/b2=0.95/lr1.0",
                    "family": family,
                    "scale_name": "10m",
                    "phase": "seed_noise_default",
                    "seed": seed,
                    "beta2": 0.95,
                    "lr_mult": 1.0,
                    "idea": "unmodified base multi-seed",
                }
            )
            # beta2=0.999 multi-seed at default LR
            jobs.append(
                {
                    "key": f"seed_noise/{family}/10m/seed{seed}/b2=0.999/lr1.0",
                    "family": family,
                    "scale_name": "10m",
                    "phase": "seed_noise_beta2",
                    "seed": seed,
                    "beta2": 0.999,
                    "lr_mult": 1.0,
                    "idea": "beta2=0.999 multi-seed",
                }
            )
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=["all", "ladder", "beta2", "seeds"],
        default="all",
    )
    args = parser.parse_args()
    jobs: list[dict[str, Any]] = []
    if args.suite in {"all", "ladder"}:
        jobs.extend(jobs_transformer_ladder())
    if args.suite in {"all", "beta2"}:
        jobs.extend(jobs_beta2_lr_sweep())
    if args.suite in {"all", "seeds"}:
        jobs.extend(jobs_seed_noise())
    print(f"[ablations] {len(jobs)} jobs queued; {len(done_keys())} already done", flush=True)
    for job in jobs:
        run_one(**job)
    print("[ablations] suite finished", flush=True)


if __name__ == "__main__":
    main()
