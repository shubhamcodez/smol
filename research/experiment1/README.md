# Experiment 1 — Independent per-width RSI search

**Title.** Cross-Scale Transfer of Recursive Pretraining Search from 10M to 200M Parameters.

**Question.** If each width runs its own paper→edit→train→keep loop for 100 iterations, do keeps transfer across scale?

## Protocol (as run)

- Shared start: `base.py` (sequential sandwich decoder).
- Widths: 10M, 50M, 100M, 150M, 200M — **separate** `architecture.py` and paper ledgers.
- Budget: **60 s wall-clock** per trial (not fixed steps).
- Score: `bpb + 2(1 - quiz_acc) + 1e-9 * params`; keep if drop ≥ 0.01.
- After search: one full pass over the 50M-token shard + full quizzes.

## Where things live

| Item | Path |
|---|---|
| This archive (logs, keeps, figures, results copy) | `research/experiment1/` |
| Heavy checkpoints / artifacts (~200GB) | `scales/<width>/` at repo root |
| Paper (ICLR-style writeup) | `research/main.tex`, `research/*.md`, `research/papers/` |

## Main findings (see also paper Discussion)

1. Quiz term dominates keep flips; composite ≠ BPB.
2. No arXiv id kept at two widths; edits collapse to parallel residuals / LayerScale.
3. Five final files are pairwise distinct on disk, two families of inductive bias.
4. Search ranking ≠ full-shard ranking; wall-clock step noise is real.

Analysis copies: `logs/`, `keeps/`, `figures/`, `results.md`, `manifest.json`.
