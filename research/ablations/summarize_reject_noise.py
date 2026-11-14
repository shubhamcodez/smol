"""Summarize fresh-seed noise + reject promotes."""
from __future__ import annotations

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rows = [
    json.loads(l)
    for l in (ROOT / "ablations" / "results.jsonl").read_text(encoding="utf-8").splitlines()
    if l.strip()
]

print("=== SAME-SEED REPEATABILITY (fresh seeds, identical base twice) ===")
reps = defaultdict(dict)
for r in rows:
    if r.get("phase") != "fresh_same_seed_noise" or r.get("status") != "ok":
        continue
    # key .../rep1 or rep2
    parts = r["key"].split("/")
    rep = parts[-1]
    basekey = "/".join(parts[:-1])
    reps[basekey][rep] = float(r["bpb"])

deltas = []
for k, d in sorted(reps.items()):
    if "rep1" in d and "rep2" in d:
        delta = d["rep2"] - d["rep1"]
        deltas.append(delta)
        print(f"{k}: rep1={d['rep1']:.6f} rep2={d['rep2']:.6f} d={delta:+.6f}")
print(
    "n",
    len(deltas),
    "mean|d|",
    round(st.mean(abs(x) for x in deltas), 6),
    "max|d|",
    round(max(abs(x) for x in deltas), 6),
)

print("\n=== FRESH-SEED CHAMP vs SAME-SEED BASE (mean over seeds 1342-1344) ===")
bases = defaultdict(list)
champs = defaultdict(list)
for r in rows:
    if r.get("status") != "ok":
        continue
    if r.get("phase") == "fresh_same_seed_noise" and "rep1" in r["key"]:
        bases[r["family"]].append(float(r["bpb"]))
    if r.get("phase") == "fresh_champ_seed":
        champs[r["family"]].append(float(r["bpb"]))
for fam in sorted(champs):
    b = bases[fam]
    c = champs[fam]
    # pair by seed order if same length
    print(
        fam,
        "base_mean",
        round(st.mean(b), 4),
        "champ_mean",
        round(st.mean(c), 4),
        "d",
        round(st.mean(c) - st.mean(b), 4),
        "n_base",
        len(b),
        "n_champ",
        len(c),
    )

print("\n=== REJECT PROMOTES vs CHAMPION / UNMODIFIED ===")
# champion and unmodified from review_fix_data / known tables
DATA = json.loads((ROOT / "figures" / "review_fix_data.json").read_text(encoding="utf-8"))
unmod = {
    "lfm": DATA["lfm"]["baselines"],
    "moe": DATA["moe"]["baselines"],
}
champ = {
    "lfm": next(k for k in DATA["lfm"]["keeps"] if k["iteration"] == 11)["promo"],
    "moe": next(k for k in DATA["moe"]["keeps"] if k["iteration"] == 34)["promo"],
}

rej = defaultdict(dict)
for r in rows:
    if r.get("phase") != "reject_promote" or r.get("status") != "ok":
        continue
    rej[(r["family"], int(r["keep_iter"]))][r["scale"]] = float(r["bpb"])

for (fam, it), scales in sorted(rej.items()):
    print(f"\n{fam} i{it}")
    for s in ["10m", "50m", "100m", "200m"]:
        if s not in scales:
            continue
        bpb = scales[s]
        u = float(unmod[fam][s])
        c = float(champ[fam][s])
        print(
            f"  {s}: reject={bpb:.4f}  unmod={u:.4f} (d={bpb-u:+.4f})  "
            f"champ={c:.4f} (d={bpb-c:+.4f})  beats_unmod={bpb<u}  beats_champ={bpb<c}"
        )
