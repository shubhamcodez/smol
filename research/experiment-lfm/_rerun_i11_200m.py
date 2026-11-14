import json, sys
from pathlib import Path

ROOT = Path(r"E:\smol")
EXP = ROOT / "research" / "experiment-lfm"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(ROOT / "research"))

from hparams import exp2_candidate
from rsi_family import FamilyExperiment

exp = FamilyExperiment(
    exp_dir=EXP,
    family="lfm",
    run_prefix="lfm",
    candidate_fn=exp2_candidate,
    editor="experiment-lfm",
)
steps = int(json.loads((EXP / "steps.json").read_text(encoding="utf-8"))["steps"])
exp.restore_kept_model()
print(f"[lfm] re-run i11 200m only steps={steps}", flush=True)
row = exp.train_one(
    iteration=11,
    phase="paper",
    paper_id="2502.02732",
    idea="Peri-LN: RMSNorm after embeddings (200m retry)",
    scale_name="200m",
    steps=steps,
    status_hint="keep",
)
print("[lfm] 200m result:", json.dumps({k: row.get(k) for k in ("status","bpb","wall_seconds")}, indent=2), flush=True)
if row.get("status") == "crash" or row.get("bpb") is None:
    raise SystemExit(2)

prior = [
    r for r in exp.read_metrics()
    if int(r.get("iteration", -1)) == 11
    and r.get("scale") in {"10m", "50m", "100m", "150m", "200m"}
    and r.get("bpb") is not None
    and r.get("status") != "crash"
]
by = {}
for r in prior:
    by[r["scale"]] = r
rows = [by[k] for k in ("10m", "50m", "100m", "150m", "200m") if k in by]
stats = exp.analyze_widths(rows)
exp.append_metric({
    "iteration": 11,
    "phase": "paper",
    "status": "keep",
    "paper_id": "2502.02732",
    "idea": "Peri-LN: RMSNorm after embeddings",
    "scale": "summary",
    "steps": steps,
    "bpb": stats.get("mean_bpb"),
    "mean_bpb": stats.get("mean_bpb"),
    "spearman": stats.get("spearman"),
    "slope": stats.get("slope"),
    "adjacent_ordered": stats.get("adjacent_ordered"),
    "bpb_by_scale": stats.get("bpb_by_scale"),
    "editor": "experiment-lfm",
    "note": "summary rebuilt after 200m retry",
})
exp.journal(
    f"i11 200m retry bpb={row.get('bpb')} mean_bpb={stats.get('mean_bpb')} "
    f"rho={stats.get('spearman')} slope={stats.get('slope')}"
)
print("[lfm] updated summary", json.dumps(stats, indent=2), flush=True)
