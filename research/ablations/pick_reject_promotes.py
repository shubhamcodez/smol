"""Pick near-miss rejected edits that have saved sources."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

for fam, sub in [("mamba", "experiment-mamba"), ("lfm", "experiment-lfm"), ("moe", "experiment-moe")]:
    rows = []
    metrics = ROOT / sub / "metrics.jsonl"
    for line in metrics.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("scale") != "10m-gate" or r.get("status") != "discard":
            continue
        d = float(r.get("delta_bpb", 99))
        it = int(r["iteration"])
        art = ROOT / sub / "artifacts" / f"{fam}-i{it:03d}-10m" / "source.py"
        rows.append(
            {
                "d": d,
                "it": it,
                "idea": r.get("idea", "")[:60],
                "bpb": float(r["bpb"]),
                "best": float(r["best_bpb_10m"]),
                "src": art.exists(),
                "path": str(art),
            }
        )
    near = [x for x in rows if -0.01 <= x["d"] < -0.001 and x["src"]]
    near.sort(key=lambda x: x["d"])
    print("===", fam, "near-miss with src", len(near))
    for x in near[:6]:
        print(f"  d={x['d']:+.4f} i{x['it']} {x['idea']} bpb={x['bpb']:.4f}")
    # also biggest absolute misses that looked worse at 10M but maybe transfer?
    worse = [x for x in rows if 0.01 < x["d"] < 0.05 and x["src"]]
    worse.sort(key=lambda x: x["d"])
    print("  mild-worse with src", len(worse))
    for x in worse[:3]:
        print(f"  d={x['d']:+.4f} i{x['it']} {x['idea']}")
