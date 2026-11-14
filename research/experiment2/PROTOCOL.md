# Experiment 2 — Agent-applied paper edits (10M-first gate)

**Question.** When a Cursor/human agent (not an xAI proposer) applies one paper idea per iteration, does 10M BPB improve, and do those keeps transfer under matched steps to 50M–200M?

## Design

| | Experiment 1 | Experiment 2 |
|---|---|---|
| Editor | xAI `propose_architecture` | **Agent edits `model.py` by hand** |
| Code | Separate `architecture.py` per width | **One** shared `model.py` |
| Gate | Composite score, 60s wall-clock | **10M BPB first**; promote only on keep |
| Scale tests | Optional / confounded by wall-clock | **Matched steps** \(S=2048\) after each keep |
| Iterations | 100 × 5 widths | **100** paper iterations on one stack |
| Decision metric | Composite (BPB + quiz + params) | **10M BPB** (ε = 0.01) |

### Loop

1. Seed `model.py` from `base.py`. Baseline: train **10M** for \(S\) steps; record BPB as best.
2. For iteration \(t = 1..100\):
   - Pick a new 2017–2026 arXiv paper (ledger; no repeats). Prefer ideas that change code, not comments.
   - Read the paper (notes under `research/papers/` if useful).
   - Apply **one** core idea to `research/experiment2/model.py` (must change code fingerprint). Last keep is snapshotted in `model.kept.py` (discard restores from it).
   - Train **10M** for \(S\) steps.
   - **Keep** if `bpb_10m ≤ best_10m − 0.01` (updates `model.kept.py`); else restore from `model.kept.py`.
   - On keep: train 50M, 100M, 150M, 200M with the same file; log BPB vs size; update best.
3. Report: keeps vs discards, 10M trajectory, and cross-scale slopes on kept edits only.

\(S\) and width-scaled LRs come from the pre-registered calibration in `steps.json` (smallest \(S\) with Spearman \(\rho(\log N,\mathrm{BPB})\le -0.9\) on the baseline).

### Commands (agent uses these; no xAI)

```powershell
# Baseline 10M
E:\smol\.venv\Scripts\python.exe E:\smol\research\experiment2\experiment2.py --baseline

# After editing model.py for iteration t:
E:\smol\.venv\Scripts\python.exe E:\smol\research\experiment2\experiment2.py `
  --train-10m --iteration t --paper-id YYYY.NNNNN --idea "one sentence"

# If printed KEEP:
E:\smol\.venv\Scripts\python.exe E:\smol\research\experiment2\experiment2.py `
  --promote --iteration t --paper-id YYYY.NNNNN --idea "one sentence"

# Report
E:\smol\.venv\Scripts\python.exe E:\smol\research\experiment2\experiment2.py --report-only
```

## Outputs

- `model.py` — current kept architecture
- `model.kept.py` — last keep snapshot
- `papers.tsv` — ledger
- `metrics.jsonl` — per (iteration, scale)
- `best.json` — best 10M BPB so far
- `applied_edits.json` — coarse tags for already-applied ideas
- `steps.json` — calibrated \(S\) + LR table
- `report.md` — summary
- `JOURNAL.md` — agent notes per iteration
