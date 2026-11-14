"""v7 paper numbers: transfer table, CIs, near-misses, compute estimate."""
from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(r"E:\smol\research")
DATA = json.loads((ROOT / "figures" / "review_fix_data.json").read_text())


def fisher_ci(r: float, n: int, alpha: float = 0.05):
    if n < 4 or abs(r) >= 1:
        return None, None, None
    z = 0.5 * math.log((1 + r) / (1 - r))
    se = 1 / math.sqrt(n - 3)
    from statistics import NormalDist

    zcrit = NormalDist().inv_cdf(1 - alpha / 2)
    lo = math.tanh(z - zcrit * se)
    hi = math.tanh(z + zcrit * se)
    # two-sided p vs 0
    zstat = z / se
    p = 2 * (1 - NormalDist().cdf(abs(zstat)))
    return lo, hi, p


rows = []
for fam, blob in DATA.items():
    for k in blob["keeps"]:
        promo = k["promo"]
        g10 = -k["delta"]  # delta is keep-thenbest negative; gain positive?
        # In JSON delta is keep - thenbest (negative = improve). Paper g10 is improvement = -delta
        # Check: transfer uses gain from then-best
        # make_family_figures: need to see
        g10 = -float(k["delta"])
        widths = [promo[w] for w in ("50m", "100m", "150m", "200m")]
        # gain at width = thenbest_w - promo_w? Actually paper uses improvement over then-best file
        # The JSON only has promo BPB not then-best at width. For transfer corr they use
        # gain relative to then-best at each width from search logs.
        # Looking at make_family_figures more carefully...
        rows.append((fam, k["iteration"], k.get("idea", "")[:40], float(k["delta"]), promo))

print("=== keeps from review_fix_data (delta = keep-thenbest at 10M) ===")
g10s, gmeans, labels, is_b2 = [], [], [], []
for fam, it, idea, delta, promo in rows:
    g10 = -delta  # improvement
    # For mean gW we need then-best promotes - approximate from stacked keep chain?
    # Better recompute from make_family_figures logic
    print(f"{fam} i{it}: delta10={delta:+.4f} g10={g10:.4f} promo10={promo['10m']:.4f} idea={idea}")

# Replicate fig_transfer_corr
import numpy as np

# Read make_family_figures for exact gain definition
src = (ROOT / "make_family_figures.py").read_text(encoding="utf-8")
print("--- fig_transfer snippet ---")
for i, line in enumerate(src.splitlines()):
    if "def fig_transfer_corr" in line or "gain" in line.lower() or "then" in line.lower():
        if i < 230:
            print(f"{i+1}: {line}")
