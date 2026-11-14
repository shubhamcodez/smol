"""Summarize keep multi-seed + beta2 mid-width ablations."""
from __future__ import annotations

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
rows = [
    json.loads(l)
    for l in (ROOT / "results.jsonl").read_text(encoding="utf-8").splitlines()
    if l.strip()
]
keep = [r for r in rows if r.get("phase") == "keep_multiseed" and r.get("status") == "ok"]
mid = [r for r in rows if r.get("phase") == "beta2_midwidth" and r.get("status") == "ok"]
noise = [
    r
    for r in rows
    if r.get("phase") in {"seed_noise_default", "seed_noise_beta2"} and r.get("status") == "ok"
]

by: dict[tuple[str, int], list[float]] = defaultdict(list)
for r in keep:
    by[(r["family"], int(r["keep_iter"]))].append(float(r["bpb"]))

print("=== KEEP MULTI-SEED 10M ===")
for fam, it in sorted(by, key=lambda x: (x[0], x[1])):
    xs = by[(fam, it)]
    print(
        f"{fam:12} i{it:3}  mean={st.mean(xs):.4f}  std={st.stdev(xs):.4f}  "
        f"min={min(xs):.4f}  max={max(xs):.4f}  n={len(xs)}"
    )

bn: dict[tuple[str, float], list[float]] = defaultdict(list)
for r in noise:
    bn[(r["family"], float(r["beta2"]))].append(float(r["bpb"]))

print("\n=== UNMODIFIED SEED NOISE ===")
for fam, b2 in sorted(bn):
    xs = bn[(fam, b2)]
    print(f"{fam:12} b2={b2}  mean={st.mean(xs):.4f}  std={st.stdev(xs):.4f}")

print("\n=== CHAMPION vs BASE / vs BETA2 ===")
champs = {"mamba": 11, "lfm": 11, "moe": 34, "transformer": 58}
for fam, it in champs.items():
    c = by[(fam, it)]
    b95 = bn[(fam, 0.95)]
    b999 = bn[(fam, 0.999)]
    print(
        fam,
        "champ",
        round(st.mean(c), 4),
        "vs0.95",
        round(st.mean(c) - st.mean(b95), 4),
        "vs0.999",
        round(st.mean(c) - st.mean(b999), 4),
    )

unmod = {
    "transformer": {"50m": 2.157, "100m": 2.155, "200m": 2.146},
    "mamba": {"50m": 2.100, "100m": 2.095, "200m": 2.090},
    "lfm": {"50m": 2.126, "100m": 2.116, "200m": 2.111},
    "moe": {"50m": 2.161, "100m": 2.152, "200m": 2.145},
}
print("\n=== BETA2 MID-WIDTH ===")
for r in sorted(mid, key=lambda z: (z["family"], z["scale"])):
    u = unmod[r["family"]][r["scale"]]
    bpb = float(r["bpb"])
    print(f"{r['family']:12} {r['scale']:4} b2=0.999 {bpb:.4f}  unmod {u:.4f}  d={bpb-u:+.4f}")

print("\n=== CATALOG RESIDUAL ===")
for fam, beta_iter, champ_iter in [("mamba", 1, 11), ("lfm", 1, 11)]:
    bkeep = by[(fam, beta_iter)]
    champ = by[(fam, champ_iter)]
    bunmod = bn[(fam, 0.999)]
    print(
        fam,
        "i1",
        round(st.mean(bkeep), 4),
        "champ",
        round(st.mean(champ), 4),
        "unmod_b2",
        round(st.mean(bunmod), 4),
        "champ-unmod_b2",
        round(st.mean(champ) - st.mean(bunmod), 4),
        "champ-i1",
        round(st.mean(champ) - st.mean(bkeep), 4),
    )
print(
    "moe",
    "i6",
    round(st.mean(by[("moe", 6)]), 4),
    "i10",
    round(st.mean(by[("moe", 10)]), 4),
    "i34",
    round(st.mean(by[("moe", 34)]), 4),
    "unmod95",
    round(st.mean(bn[("moe", 0.95)]), 4),
    "unmod999",
    round(st.mean(bn[("moe", 0.999)]), 4),
)

# paired: for each keep, how many seeds beat epsilon vs base mean? better: vs same-seed base if we had it
# We have per-seed unmodified at b2=0.95 and 0.999 for seeds 1337-1341
base95 = {(r["family"], r["seed"]): float(r["bpb"]) for r in noise if float(r["beta2"]) == 0.95}
base999 = {(r["family"], r["seed"]): float(r["bpb"]) for r in noise if float(r["beta2"]) == 0.999}
print("\n=== PER-SEED KEEP vs SAME-SEED UNMOD (fraction improved) ===")
for fam, it in sorted(by):
    wins95 = wins999 = 0
    deltas95 = []
    deltas999 = []
    for r in keep:
        if r["family"] != fam or int(r["keep_iter"]) != it:
            continue
        seed = int(r["seed"])
        d95 = float(r["bpb"]) - base95[(fam, seed)]
        d999 = float(r["bpb"]) - base999[(fam, seed)]
        deltas95.append(d95)
        deltas999.append(d999)
        if d95 < -0.01:
            wins95 += 1
        if d999 < -0.01:
            wins999 += 1
    print(
        f"{fam:12} i{it:3}  mean_d95={st.mean(deltas95):+.4f}  "
        f"frac_d95<-0.01={wins95}/5  mean_d999={st.mean(deltas999):+.4f}  "
        f"frac_d999<-0.01={wins999}/5"
    )
