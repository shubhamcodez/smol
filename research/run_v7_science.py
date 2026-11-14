"""v7 science bar: multi-seed width ladders, longer-horizon, random reject promotes.

Priority order (skip completed keys in results.jsonl):
  1) multi-seed width: champ vs beta2=0.999 at 50M/150M/200M, seeds 1337-1339
  2) longer-horizon: champ vs beta2 at 50M for 10x steps (20480)
  3) random reject promotes: 10 uniform discards/arm on then-best, 3 seeds, 50M/200M
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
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
    catalog_for,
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
REJECT_SRC = OUT / "reject_sources_v7"
RESULTS = OUT / "results.jsonl"
LOCK = OUT / "v7_science.pid"

STEPS_DEFAULT = 2048
STEPS_LONG = 20480  # 10x
WIDTH_SEEDS = [1337, 1338, 1339]
WIDTH_SCALES = ["50m", "150m", "200m"]
REJECT_SEEDS = [1337, 1338, 1339]
REJECT_SCALES = ["50m", "200m"]
N_REJECTS = 10
REJECT_RNG = 7

Mutator = Callable[[str], str]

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
CHAMP_ITER = {"transformer": 58, "mamba": 11, "lfm": 11, "moe": 34}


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


def build_keep_sources() -> dict[tuple[str, int], Path]:
    KEEP_SRC.mkdir(parents=True, exist_ok=True)
    paths: dict[tuple[str, int], Path] = {}
    for family, steps in CATALOG_KEEPS.items():
        src = FAMILY_BASE[family].read_text(encoding="utf-8")
        for iteration, paper_id, idea, mutator in steps:
            src = apply_mutation(src, paper_id, f"{idea} @i{iteration}", mutator)
            out = KEEP_SRC / f"{family}_i{iteration:03d}.py"
            out.write_text(src, encoding="utf-8")
            paths[(family, iteration)] = out
    t_out = KEEP_SRC / "transformer_i058.py"
    shutil.copy2(FAMILY_CHAMP["transformer"], t_out)
    paths[("transformer", 58)] = t_out
    return paths


def then_best_keep_iter(family: str, discard_iter: int) -> int | None:
    """Last keep iteration strictly before discard_iter (None = unmodified base)."""
    keeps = [it for it, *_ in CATALOG_KEEPS[family] if it < discard_iter]
    return keeps[-1] if keeps else None


def then_best_source(family: str, discard_iter: int, keep_paths: dict[tuple[str, int], Path]) -> Path:
    kb = then_best_keep_iter(family, discard_iter)
    if kb is None:
        return FAMILY_BASE[family]
    return keep_paths[(family, kb)]


def parse_discards(family: str) -> list[dict[str, Any]]:
    sub = f"experiment-{family}"
    tsv = ROOT / "research" / sub / "papers.tsv"
    rows: list[dict[str, Any]] = []
    best = None
    for line in tsv.read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.split("\t")
        status, idea, run, notes = parts[5], parts[6], parts[7], parts[8]
        m_bpb = re.search(r"bpb_10m=([0-9.]+)", notes)
        m_it = re.search(r"i(\d+)", run)
        if not m_bpb or not m_it:
            continue
        bpb = float(m_bpb.group(1))
        it = int(m_it.group(1))
        art = ROOT / "research" / sub / "artifacts" / f"{family}-i{it:03d}-10m" / "source.py"
        if status == "applied":
            best = bpb
            continue
        if status != "rejected":
            continue
        rows.append(
            {
                "family": family,
                "iteration": it,
                "idea": idea,
                "bpb": bpb,
                "best": best,
                "delta": None if best is None else bpb - best,
                "saved_source": art if art.exists() else None,
            }
        )
    return rows


def find_mutator(family: str, idea: str) -> tuple[str, str, Mutator] | None:
    """Match papers.tsv idea to a catalog mutator (strip @iN / trailing)."""
    target = idea.strip().lower()
    for paper_id, cat_idea, mut in catalog_for(family):
        if cat_idea.strip().lower() == target:
            return paper_id, cat_idea, mut
    # fuzzy: prefix match
    for paper_id, cat_idea, mut in catalog_for(family):
        if target.startswith(cat_idea.strip().lower()) or cat_idea.strip().lower().startswith(target):
            return paper_id, cat_idea, mut
    return None


def materialize_reject_sources(keep_paths: dict[tuple[str, int], Path]) -> list[dict[str, Any]]:
    """Uniform sample of N_REJECTS discards/arm; write reject source on then-best."""
    REJECT_SRC.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    rng = random.Random(REJECT_RNG)
    for family in ["mamba", "lfm", "moe"]:
        disc = parse_discards(family)
        if len(disc) < N_REJECTS:
            raise SystemExit(f"{family}: only {len(disc)} discards")
        sample = rng.sample(disc, N_REJECTS)
        sample.sort(key=lambda x: x["iteration"])
        for row in sample:
            it = int(row["iteration"])
            then_src = then_best_source(family, it, keep_paths)
            out = REJECT_SRC / f"{family}_i{it:03d}_on_thenbest.py"
            if row["saved_source"] is not None and family != "mamba":
                # Prefer saved source only if it was already stacked correctly;
                # for gate-recall we re-apply onto then-best via mutator when possible.
                matched = find_mutator(family, row["idea"])
                if matched is not None:
                    paper_id, cat_idea, mut = matched
                    base_txt = then_src.read_text(encoding="utf-8")
                    try:
                        new_txt = apply_mutation(base_txt, paper_id, f"{cat_idea} @i{it}", mut)
                        out.write_text(new_txt, encoding="utf-8")
                        method = "mutator_on_thenbest"
                    except Exception:
                        shutil.copy2(row["saved_source"], out)
                        method = "saved_source_fallback"
                else:
                    shutil.copy2(row["saved_source"], out)
                    method = "saved_source_no_mutator"
            else:
                matched = find_mutator(family, row["idea"])
                if matched is None:
                    print(f"[warn] skip {family} i{it}: no mutator for {row['idea']!r}", flush=True)
                    continue
                paper_id, cat_idea, mut = matched
                base_txt = then_src.read_text(encoding="utf-8")
                try:
                    new_txt = apply_mutation(base_txt, paper_id, f"{cat_idea} @i{it}", mut)
                except Exception as exc:
                    print(f"[warn] skip {family} i{it}: mut failed {exc}", flush=True)
                    continue
                out.write_text(new_txt, encoding="utf-8")
                method = "mutator_on_thenbest"
            kb = then_best_keep_iter(family, it)
            entry = {
                "family": family,
                "iteration": it,
                "idea": row["idea"],
                "bpb": row["bpb"],
                "best": row["best"],
                "delta": row["delta"],
                "reject_source": str(out),
                "then_best_iter": kb,
                "then_best_source": str(then_src),
                "method": method,
            }
            manifest.append(entry)
            print(
                f"[reject] {family} i{it} then_best={kb} method={method} d={row['delta']}",
                flush=True,
            )
    (OUT / "v7_reject_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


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
    steps: int = STEPS_DEFAULT,
    keep_iter: int | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    if key in done_keys():
        print(f"[skip] {key}", flush=True)
        return
    if not source.exists():
        append_row(
            {
                "key": key,
                "status": "crash",
                "phase": phase,
                "family": family,
                "error": f"missing source {source}",
            }
        )
        print(f"[crash] {key}: missing source", flush=True)
        return
    shutil.copy2(source, ROOT / "model.py")
    scale = scale_by_name(scale_name)
    candidate = exp2_candidate(scale, seed=seed, beta2=beta2)
    run_id = key.replace("/", "_").replace("=", "")
    OUT.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    cand_path = OUT / f"{run_id}-candidate.json"
    cand_path.write_text(json.dumps(candidate, indent=2) + "\n", encoding="utf-8")
    timeout = max(float(steps) * 5.0, 600.0)
    print(
        f"[run] {key} steps={steps} src={source.name}",
        flush=True,
    )
    t0 = time.perf_counter()
    try:
        metrics = evaluate(
            cand_path,
            candidate,
            run_id,
            ART,
            timeout,
            "cuda",
            64,
            32,
            None,
            [],
            int(seed),
            max_steps=steps,
        )
        row: dict[str, Any] = {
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
            "steps_requested": steps,
            "bpb": metrics.get("bpb"),
            "score": metrics.get("score"),
            "mean_benchmark_acc": metrics.get("mean_benchmark_acc"),
            "parameter_count": metrics.get("parameter_count"),
            "training_steps": metrics.get("training_steps"),
            "training_seconds": metrics.get("training_seconds"),
            "wall_seconds": time.perf_counter() - t0,
            "run_id": run_id,
        }
        if extra:
            row.update(extra)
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
            "steps_requested": steps,
            "error": str(exc)[:500],
            "traceback": traceback.format_exc()[-1000:],
            "wall_seconds": time.perf_counter() - t0,
        }
        if extra:
            row.update(extra)
        print(f"[crash] {key}: {exc}", flush=True)
    append_row(row)


def jobs_width_multiseed(keep_paths: dict[tuple[str, int], Path]) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for family in ["transformer", "mamba", "lfm", "moe"]:
        champ = FAMILY_CHAMP[family]
        base = FAMILY_BASE[family]
        for scale_name in WIDTH_SCALES:
            for seed in WIDTH_SEEDS:
                jobs.append(
                    {
                        "key": f"width_ms/champ/{family}/{scale_name}/seed{seed}",
                        "family": family,
                        "scale_name": scale_name,
                        "phase": "width_multiseed_champ",
                        "seed": seed,
                        "beta2": 0.95,
                        "idea": f"champion i{CHAMP_ITER[family]} width multiseed",
                        "source": champ,
                        "keep_iter": CHAMP_ITER[family],
                        "steps": STEPS_DEFAULT,
                    }
                )
                # beta2 unmodified base (harness beta2=0.999)
                jobs.append(
                    {
                        "key": f"width_ms/beta2/{family}/{scale_name}/seed{seed}/b2=0.999",
                        "family": family,
                        "scale_name": scale_name,
                        "phase": "width_multiseed_beta2",
                        "seed": seed,
                        "beta2": 0.999,
                        "idea": "unmodified beta2=0.999 width multiseed",
                        "source": base,
                        "keep_iter": None,
                        "steps": STEPS_DEFAULT,
                    }
                )
    return jobs


def jobs_long_horizon() -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for family in ["transformer", "lfm", "moe", "mamba"]:  # faster families first
        jobs.append(
            {
                "key": f"long_horizon/champ/{family}/50m/seed1337/steps{STEPS_LONG}",
                "family": family,
                "scale_name": "50m",
                "phase": "long_horizon_champ",
                "seed": 1337,
                "beta2": 0.95,
                "idea": f"champion 10x tokens at 50M",
                "source": FAMILY_CHAMP[family],
                "keep_iter": CHAMP_ITER[family],
                "steps": STEPS_LONG,
            }
        )
        jobs.append(
            {
                "key": f"long_horizon/beta2/{family}/50m/seed1337/b2=0.999/steps{STEPS_LONG}",
                "family": family,
                "scale_name": "50m",
                "phase": "long_horizon_beta2",
                "seed": 1337,
                "beta2": 0.999,
                "idea": "unmodified beta2=0.999 10x tokens at 50M",
                "source": FAMILY_BASE[family],
                "keep_iter": None,
                "steps": STEPS_LONG,
            }
        )
    return jobs


def jobs_reject_promotes(manifest: list[dict[str, Any]]) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    # Unique then-best references first
    seen_tb: set[tuple[str, int | None, str, int]] = set()
    for row in manifest:
        family = row["family"]
        kb = row["then_best_iter"]
        then_src = Path(row["then_best_source"])
        for scale_name in REJECT_SCALES:
            for seed in REJECT_SEEDS:
                tb_key = (family, kb, scale_name, seed)
                if tb_key in seen_tb:
                    continue
                seen_tb.add(tb_key)
                kb_tag = "base" if kb is None else f"i{kb}"
                jobs.append(
                    {
                        "key": f"reject_thenbest/{family}/{kb_tag}/{scale_name}/seed{seed}",
                        "family": family,
                        "scale_name": scale_name,
                        "phase": "reject_thenbest_ref",
                        "seed": seed,
                        "beta2": 0.95,
                        "idea": f"then-best {kb_tag} reference",
                        "source": then_src,
                        "keep_iter": kb,
                        "steps": STEPS_DEFAULT,
                        "extra": {"then_best_iter": kb},
                    }
                )
    for row in manifest:
        family = row["family"]
        it = int(row["iteration"])
        src = Path(row["reject_source"])
        for scale_name in REJECT_SCALES:
            for seed in REJECT_SEEDS:
                jobs.append(
                    {
                        "key": f"reject_rand/{family}/i{it}/{scale_name}/seed{seed}",
                        "family": family,
                        "scale_name": scale_name,
                        "phase": "reject_random_promote",
                        "seed": seed,
                        "beta2": 0.95,
                        "idea": row["idea"],
                        "source": src,
                        "keep_iter": it,
                        "steps": STEPS_DEFAULT,
                        "extra": {
                            "then_best_iter": row["then_best_iter"],
                            "delta_10m_vs_best": row["delta"],
                            "reject_method": row["method"],
                        },
                    }
                )
    return jobs


def acquire_lock() -> bool:
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(LOCK), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(str(os.getpid()) + "\n")
        return True
    except FileExistsError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=["all", "width", "long", "rejects", "build-only"],
        default="all",
    )
    args = parser.parse_args()
    keep_paths = build_keep_sources()
    manifest: list[dict[str, Any]] = []
    if args.suite in {"all", "rejects", "build-only"}:
        manifest = materialize_reject_sources(keep_paths)
        print(f"[v7] reject manifest n={len(manifest)}", flush=True)
    if args.suite == "build-only":
        return
    if not acquire_lock():
        print(f"[v7] lock {LOCK} exists; exiting", flush=True)
        return
    jobs: list[dict[str, Any]] = []
    if args.suite in {"all", "width"}:
        jobs.extend(jobs_width_multiseed(keep_paths))
    if args.suite in {"all", "long"}:
        jobs.extend(jobs_long_horizon())
    if args.suite in {"all", "rejects"}:
        jobs.extend(jobs_reject_promotes(manifest))
    finished = done_keys()
    todo = [j for j in jobs if j["key"] not in finished]
    print(f"[v7] {len(jobs)} jobs ({len(todo)} remaining, {len(finished)} done keys)", flush=True)
    try:
        for job in jobs:
            extra = job.pop("extra", None)
            steps = int(job.pop("steps", STEPS_DEFAULT))
            run_one(**job, steps=steps, extra=extra)
        print("[v7] suite finished", flush=True)
    finally:
        try:
            LOCK.unlink(missing_ok=True)
        except OSError:
            pass


if __name__ == "__main__":
    main()
