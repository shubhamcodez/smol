import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

DATA = json.loads(Path(r"E:\smol\research\figures\review_fix_data.json").read_text())
ORDER = ["transformer", "mamba", "lfm", "moe"]
SCALES = ["10m", "50m", "100m", "150m", "200m"]
XFMR_LADDER = {
    "10m": 2.2377429128057367,
    "50m": 2.157,
    "100m": 2.155,
    "150m": 2.125,
    "200m": 2.146,
}
KNOWN_B2 = {("transformer", 18), ("mamba", 1), ("lfm", 1), ("moe", 34)}

g10, gmean, meta, is_b2 = [], [], [], []
for key in ORDER:
    base = DATA[key].get("baselines", {})
    cur = [base.get(s, XFMR_LADDER[s]) for s in SCALES]
    for k in DATA[key]["keeps"]:
        promo = [k["promo"][s] for s in SCALES]
        gain = [cur[i] - promo[i] for i in range(5)]
        flag = (key, k["iteration"]) in KNOWN_B2
        g10.append(gain[0])
        gmean.append(float(np.mean(gain[1:])))
        is_b2.append(flag)
        meta.append((key, k["iteration"], gain[0], float(np.mean(gain[1:])), flag, k.get("idea", "")[:50]))
        cur = promo

g10 = np.asarray(g10)
gmean = np.asarray(gmean)


def r_ci(x, y):
    r = float(np.corrcoef(x, y)[0, 1])
    n = len(x)
    z = 0.5 * math.log((1 + r) / (1 - r))
    se = 1 / math.sqrt(n - 3)
    zc = NormalDist().inv_cdf(0.975)
    lo, hi = math.tanh(z - zc * se), math.tanh(z + zc * se)
    p = 2 * (1 - NormalDist().cdf(abs(z / se)))
    return r, lo, hi, p, n


print("all", r_ci(g10, gmean))
mask = ~np.array(is_b2)
print("no b2", r_ci(g10[mask], gmean[mask]))
idx = np.argsort(np.abs(g10[mask]))[:8]
print("small8", r_ci(g10[mask][idx], gmean[mask][idx]))
print("TABLE:")
for m in meta:
    print(f"{m[0]} i{m[1]} g10={m[2]:+.4f} gW={m[3]:+.4f} b2={m[4]} {m[5]}")
print("LFM i1 promo 200", DATA["lfm"]["keeps"][0]["promo"]["200m"])

# LRs from candidate jsons
lrs = {}
for scale in SCALES:
    p = Path(rf"E:\smol\research\ablations\reject_promo_lfm_i32_{scale}_seed1337-candidate.json")
    if p.exists():
        lrs[scale] = json.loads(p.read_text())["learning_rate"]
print("LRs", lrs)

# false-keep rates
for s in [0.007, 0.010, 0.018, 0.026, 0.029]:
    # P(N(0,s) < -0.01) = Phi(-0.01/s)
    z = 0.01 / s
    p = NormalDist().cdf(-z)
    print(f"s={s:.3f} false_keep≈{p:.3f}")
