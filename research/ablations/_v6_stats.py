import json, statistics
from collections import defaultdict

rows = [json.loads(l) for l in open(r"E:\smol\research\ablations\results.jsonl") if l.strip()]
ok = [r for r in rows if r.get("status") == "ok"]
print("jobs", len(rows), "ok", len(ok))
print("total wall hours", sum(r.get("wall_seconds", 0) for r in ok) / 3600)
print("total train hours", sum(r.get("training_seconds", 0) for r in ok) / 3600)
by_phase = defaultdict(lambda: [0, 0.0])
for r in ok:
    by_phase[r["phase"]][0] += 1
    by_phase[r["phase"]][1] += r.get("wall_seconds", 0)
for p, (n, w) in sorted(by_phase.items()):
    print(f"  {p}: n={n} wall_h={w/3600:.2f}")

print("\nmean wall min by family@10m 2048-step:")
for fam in ["transformer", "mamba", "lfm", "moe"]:
    xs = [
        r["wall_seconds"]
        for r in ok
        if r.get("family") == fam and r.get("scale") == "10m" and r.get("training_steps") == 2048
    ]
    if xs:
        print(fam, "n", len(xs), "mean_min", round(statistics.mean(xs) / 60, 2))

five_seed_champ = {"transformer": 1.968, "mamba": 1.968, "lfm": 1.999, "moe": 1.995}
seed1337_champ = {"transformer": 1.966, "mamba": 1.973, "lfm": 2.002, "moe": 1.999}
held_champ = {f: (5 * five_seed_champ[f] - seed1337_champ[f]) / 4 for f in five_seed_champ}
five_b2 = {"transformer": 2.179, "mamba": 2.042, "lfm": 2.084, "moe": 2.185}
s1337_b2 = {"transformer": 2.217, "mamba": 2.052, "lfm": 2.075, "moe": 2.209}
held_b2 = {f: (5 * five_b2[f] - s1337_b2[f]) / 4 for f in five_b2}
held_res = {f: held_champ[f] - held_b2[f] for f in held_champ}
s1337_res = {f: seed1337_champ[f] - s1337_b2[f] for f in seed1337_champ}
print("held champ", {k: round(v, 4) for k, v in held_champ.items()})
print("held b2", {k: round(v, 4) for k, v in held_b2.items()})
print("held residual", {k: round(v, 4) for k, v in held_res.items()})
print("1337 residual", {k: round(v, 4) for k, v in s1337_res.items()})

# per-seed keep vs beta2 from jsonl
keep_bpb = defaultdict(dict)  # (fam, keep_iter) -> seed -> bpb
base_bpb = defaultdict(dict)  # (fam, beta2) -> seed -> bpb
for r in ok:
    if r.get("scale") != "10m":
        continue
    if r["phase"] in ("seed_noise_beta2", "seed_noise"):
        base_bpb[(r["family"], r["beta2"])][r["seed"]] = r["bpb"]
    if "keep" in r["phase"] and "multi" in r["phase"]:
        keep_bpb[(r["family"], r.get("keep_iter"))][r["seed"]] = r["bpb"]

print("keep phases", sorted({r["phase"] for r in ok if "keep" in r["phase"]}))
print("base phases sample", sorted({r["phase"] for r in ok if "seed" in r["phase"]})[:20])

fresh = defaultdict(dict)
for r in ok:
    if r["phase"] == "fresh_champ_seed":
        fresh[r["family"]][("champ", r["seed"])] = r["bpb"]
    if r["phase"] == "fresh_same_seed_noise" and "rep1" in r["key"]:
        fresh[r["family"]][("base", r["seed"])] = r["bpb"]
for fam, d in sorted(fresh.items()):
    print("\nFRESH", fam)
    for seed in [1342, 1343, 1344]:
        c = d.get(("champ", seed))
        b = d.get(("base", seed))
        delta = None if c is None or b is None else c - b
        print(seed, "champ", None if c is None else round(c, 4), "base", None if b is None else round(b, 4), "delta", None if delta is None else round(delta, 4))
    cs = [d[("champ", s)] for s in [1342, 1343, 1344] if ("champ", s) in d]
    bs = [d[("base", s)] for s in [1342, 1343, 1344] if ("base", s) in d]
    print("means", round(statistics.mean(cs), 4), round(statistics.mean(bs), 4), round(statistics.mean(cs) - statistics.mean(bs), 4))

# paired SD keep - beta2.999 over seeds for champions
print("\n=== keep_multiseed rows ===")
for r in ok:
    if "keep" in r["phase"] and r.get("scale") == "10m":
        print(r["phase"], r["family"], r.get("keep_iter"), r["seed"], round(r["bpb"], 4), r.get("idea", "")[:50])
        break
print("count keep-like", sum(1 for r in ok if "keep" in r["phase"]))
