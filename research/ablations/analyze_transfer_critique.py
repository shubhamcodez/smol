"""Transfer corr with/without beta2; champion vs beta2 mid-width gaps."""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "figures" / "review_fix_data.json").read_text(encoding="utf-8"))

XFMR_LADDER = {
    "10m": 2.238,
    "50m": 2.157,
    "100m": 2.155,
    "150m": 2.125,
    "200m": 2.146,
}
SCALES = ["10m", "50m", "100m", "150m", "200m"]

# beta2-type keeps (optimizer second-moment)
BETA2_KEEPS = {
    ("transformer", 18),
    ("mamba", 1),
    ("lfm", 1),
    ("moe", 34),
}


def ladder(family: str) -> dict[str, float]:
    if family == "transformer":
        return XFMR_LADDER
    return {s: float(DATA[family]["baselines"][s]) for s in SCALES}


def then_best_gains(exclude_beta2: bool = False, only_small: bool = False):
    g10, gmean, meta = [], [], []
    for family in ["transformer", "mamba", "lfm", "moe"]:
        cur = [ladder(family)[s] for s in SCALES]
        for k in DATA[family]["keeps"]:
            it = int(k["iteration"])
            key = (family, it)
            promo = [float(k["promo"][s]) for s in SCALES]
            gain = [cur[i] - promo[i] for i in range(5)]
            is_beta2 = key in BETA2_KEEPS
            if exclude_beta2 and is_beta2:
                cur = promo
                continue
            # "small" = |g10| < 0.05 after excluding beta2 path, or absolute small edits
            if only_small and abs(gain[0]) >= 0.05:
                cur = promo
                continue
            g10.append(gain[0])
            gmean.append(float(np.mean(gain[1:])))
            meta.append((family, it, gain[0], float(np.mean(gain[1:])), is_beta2))
            cur = promo
    return np.asarray(g10), np.asarray(gmean), meta


def corr(a, b):
    if len(a) < 2:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


print("=== then-best transfer correlations ===")
for name, ex, sm in [
    ("all", False, False),
    ("no_beta2", True, False),
    ("small_only_|g|<0.05_no_beta2_path", True, True),
]:
    g10, gm, meta = then_best_gains(exclude_beta2=ex, only_small=sm)
    # for small_only we already skipped beta2 in ex=True then small filter
    if name.startswith("small"):
        g10, gm, meta = then_best_gains(exclude_beta2=True, only_small=False)
        # eight small edits among non-beta2
        pairs = [(a, b, m) for a, b, m in zip(g10, gm, meta)]
        # redefine small as |g10|<0.05
        g10 = np.array([p[0] for p in pairs if abs(p[0]) < 0.05])
        gm = np.array([p[1] for p in pairs if abs(p[0]) < 0.05])
        meta = [p[2] for p in pairs if abs(p[0]) < 0.05]
    print(name, "n", len(g10), "r", round(corr(g10, gm), 4))
    if name.startswith("small") or name == "no_beta2":
        for m in meta:
            holds = m[3] > 0  # positive mean mid gain = still better than then-best? wait gain is improvement so >0 means improved
            print(" ", m)

# clearer: non-beta2 all, and among them |g10|<0.05
g10, gm, meta = then_best_gains(exclude_beta2=True)
print("\nno_beta2 detail n", len(meta), "r", round(corr(g10, gm), 4))
for m in meta:
    print(" ", m[0], f"i{m[1]}", "g10", round(m[2], 4), "gmid", round(m[3], 4), "holds_mid", m[3] > 0)

small = [m for m in meta if abs(m[2]) < 0.05]
g10s = np.array([m[2] for m in small])
gms = np.array([m[3] for m in small])
print("small |g10|<0.05 n", len(small), "r", round(corr(g10s, gms), 4))
hold = sum(1 for m in small if m[3] > 0)
print("small holds at mid (gmid>0)", hold, "/", len(small))
# six smallest
six = sorted(small, key=lambda m: abs(m[2]))[:6]
print("six smallest:")
for m in six:
    print(" ", m[0], f"i{m[1]}", "g10", round(m[2], 4), "gmid", round(m[3], 4), "holds", m[3] > 0)

# champion vs beta2 mid from ablation results
rows = [
    json.loads(l)
    for l in (ROOT / "ablations" / "results.jsonl").read_text(encoding="utf-8").splitlines()
    if l.strip()
]
b2mid = {
    (r["family"], r["scale"]): float(r["bpb"])
    for r in rows
    if r.get("phase") == "beta2_midwidth" and r.get("status") == "ok"
}
print("\n=== champion vs beta2=0.999 mid-width (seed 1337) ===")
champs = {"transformer": 58, "mamba": 11, "lfm": 11, "moe": 34}
for fam, it in champs.items():
    k = next(x for x in DATA[fam]["keeps"] if int(x["iteration"]) == it)
    for scale in ["50m", "100m", "200m"]:
        c = float(k["promo"][scale])
        b = b2mid[(fam, scale)]
        print(f"{fam:12} {scale} champ={c:.4f} b2={b:.4f} d={c-b:+.4f}")

# same-seed repeatability from keep_seed seed1337 vs original metrics?
print("\n=== same-seed repeat vs original seed1337 keep ===")
orig = {}
for fam in ["mamba", "lfm", "moe"]:
    for line in (ROOT / f"experiment-{fam}" / "metrics.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("scale") == "10m-gate" and r.get("status") == "keep":
            orig[(fam, int(r["iteration"]))] = float(r["bpb"])
# transformer from data
for k in DATA["transformer"]["keeps"]:
    orig[("transformer", int(k["iteration"]))] = float(k["promo"]["10m"])

for r in rows:
    if r.get("phase") == "keep_multiseed" and r.get("status") == "ok" and int(r["seed"]) == 1337:
        key = (r["family"], int(r["keep_iter"]))
        if key in orig:
            d = float(r["bpb"]) - orig[key]
            print(key, "orig", round(orig[key], 4), "rerun", round(float(r["bpb"]), 4), "d", round(d, 4))
