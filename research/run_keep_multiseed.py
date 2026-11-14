"""Multi-seed 10M re-tests of Exp.2 keeps + mid-width beta2=0.999 ladders.

Catalog keeps are rebuilt by replaying the known keep mutators (functional
code matches model.kept.py). Transformer intermediates have no saved sources,
so only the transformer champion is re-tested.

Appends to research/ablations/results.jsonl; skips completed keys.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(ROOT / "research" / "experiment-mamba"))

from family_rsi_loop import (  # noqa: E402
    apply_mutation,
    mut_beta2_999,
    mut_embed_norm,
    mut_layerscale,
    mut_wd_001,
)
from hparams import exp2_candidate  # noqa: E402
from loop import evaluate  # noqa: E402
from scale_experiment import SCALES  # noqa: E402

OUT = ROOT / "research" / "ablations"
ART = OUT / "artifacts"
KEEP_SRC = OUT / "keep_sources"
RESULTS = OUT / "results.jsonl"
STEPS = 2048
SEEDS = [1337, 1338, 1339, 1340, 1341]

Mutator = Callable[[str], str]

# Known Exp.2 keeps in apply order (from metrics + model.kept headers).
CATALOG_KEEPS: dict[str, list[tuple[int, str, str, Mutator]]] = {
    "mamba": [
        (1, "1711.05101", "AdamW β2=0.999", mut_beta2_999),
        (2, "2302.13971", "Cap weight decay at 0.01 (LLaMA-style)", mut_wd_001),
        (7, "2103.17239", "CaiT LayerScale on residual branches", mut_layerscale),
        (11, "2502.02732", "Peri-LN: RMSNorm after embeddings", mut_embed_norm),
    ],
    "lfm": [
        (1, "1711.05101", "AdamW β2=0.999", mut_beta2_999),
        (7, "2103.17239", "CaiT LayerScale on residual branches", mut_layerscale),
        (11, "2502.02732", "Peri-LN: RMSNorm after embeddings", mut_embed_norm),
    ],
    "moe": [
        (6, "2103.17239", "CaiT LayerScale on residual branches", mut_layerscale),
        (10, "2502.02732", "Peri-LN: RMSNorm after embeddings", mut_embed_norm),
        (34, "1606.04838", "Adam β2 cycle", mut_beta2_999),
    ],
}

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
        # Only skip successful rows so crashes can be retried.
        if row.get("status") == "ok":
            keys.add(row["key"])
    return keys


def append_row(row: dict[str, Any]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with RESULTS.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def strip_rsi_comments(src: str) -> str:
    return "\n".join(line for line in src.splitlines() if not line.startswith("# RSI edit"))


def build_catalog_keep_sources() -> dict[tuple[str, int], Path]:
    """Replay keep mutators; verify final matches model.kept functionally."""
    KEEP_SRC.mkdir(parents=True, exist_ok=True)
    paths: dict[tuple[str, int], Path] = {}
    for family, steps in CATALOG_KEEPS.items():
        src = FAMILY_BASE[family].read_text(encoding="utf-8")
        for iteration, paper_id, idea, mutator in steps:
            src = apply_mutation(src, paper_id, f"{idea} @i{iteration}", mutator)
            out = KEEP_SRC / f"{family}_i{iteration:03d}.py"
            out.write_text(src, encoding="utf-8")
            paths[(family, iteration)] = out
            print(
                f"[src] {family} i{iteration} sha={hashlib.sha256(src.encode()).hexdigest()[:12]}",
                flush=True,
            )
        champ = FAMILY_CHAMP[family].read_text(encoding="utf-8")
        if strip_rsi_comments(src) != strip_rsi_comments(champ):
            raise SystemExit(f"{family}: reconstructed champion != model.kept.py")
        print(f"[src] {family} champion matches model.kept.py", flush=True)
    # Transformer champion only
    t_out = KEEP_SRC / "transformer_i058.py"
    shutil.copy2(FAMILY_CHAMP["transformer"], t_out)
    paths[("transformer", 58)] = t_out
    print("[src] transformer i58 from model.kept.py", flush=True)
    return paths


def install_source(path: Path) -> None:
    shutil.copy2(path, ROOT / "model.py")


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
    source: Path,
    keep_iter: int | None = None,
) -> None:
    finished = done_keys()
    if key in finished:
        print(f"[skip] {key}", flush=True)
        return
    if not source.exists():
        raise SystemExit(f"missing source {source}")
    install_source(source)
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
        f"beta2={beta2} src={source.name}",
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
            "keep_iter": keep_iter,
            "source": str(source),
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
            "keep_iter": keep_iter,
            "source": str(source),
            "error": str(exc)[:500],
            "traceback": traceback.format_exc()[-1000:],
            "wall_seconds": time.perf_counter() - t0,
        }
        print(f"[crash] {key}: {exc}", flush=True)
    append_row(row)


def jobs_keep_multiseed(paths: dict[tuple[str, int], Path]) -> list[dict[str, Any]]:
    jobs = []
    # Catalog keeps + transformer champion
    for family, steps in CATALOG_KEEPS.items():
        for iteration, paper_id, idea, _ in steps:
            src = paths[(family, iteration)]
            for seed in SEEDS:
                jobs.append(
                    {
                        "key": f"keep_seed/{family}/i{iteration}/10m/seed{seed}",
                        "family": family,
                        "scale_name": "10m",
                        "phase": "keep_multiseed",
                        "seed": seed,
                        # Keep file owns its optimizer settings; harness beta2 is
                        # overridden inside configure_optimizers when the edit set it.
                        "beta2": 0.95,
                        "lr_mult": 1.0,
                        "idea": f"i{iteration} {idea}",
                        "source": src,
                        "keep_iter": iteration,
                    }
                )
    src_t = paths[("transformer", 58)]
    for seed in SEEDS:
        jobs.append(
            {
                "key": f"keep_seed/transformer/i58/10m/seed{seed}",
                "family": "transformer",
                "scale_name": "10m",
                "phase": "keep_multiseed",
                "seed": seed,
                "beta2": 0.95,
                "lr_mult": 1.0,
                "idea": "i58 GEGLU+LR champion",
                "source": src_t,
                "keep_iter": 58,
            }
        )
    return jobs


def jobs_beta2_midwidth() -> list[dict[str, Any]]:
    """Unmodified base with beta2=0.999 at 50M/100M/200M (seed 1337)."""
    jobs = []
    for family in ["transformer", "mamba", "lfm", "moe"]:
        for scale_name in ["50m", "100m", "200m"]:
            jobs.append(
                {
                    "key": f"beta2_ladder/{family}/{scale_name}/seed1337/b2=0.999/lr1.0",
                    "family": family,
                    "scale_name": scale_name,
                    "phase": "beta2_midwidth",
                    "seed": 1337,
                    "beta2": 0.999,
                    "lr_mult": 1.0,
                    "idea": "unmodified beta2=0.999 mid-width",
                    "source": FAMILY_BASE[family],
                    "keep_iter": None,
                }
            )
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=["all", "keeps", "beta2mid", "build-only"],
        default="all",
    )
    args = parser.parse_args()
    paths = build_catalog_keep_sources()
    if args.suite == "build-only":
        print("[done] sources only", flush=True)
        return
    jobs: list[dict[str, Any]] = []
    if args.suite in {"all", "keeps"}:
        jobs.extend(jobs_keep_multiseed(paths))
    if args.suite in {"all", "beta2mid"}:
        jobs.extend(jobs_beta2_midwidth())
    print(f"[ablations] {len(jobs)} jobs queued; {len(done_keys())} already done", flush=True)
    for job in jobs:
        run_one(**job)
    print("[ablations] suite finished", flush=True)


if __name__ == "__main__":
    main()
