# Experiment-mamba — pretraining RSI on a Mamba-style SSM stack

**Sibling of Experiment 2** (transformer). Same 10M BPB gate, matched steps \(S=2048\), promote on keep, agent-applied paper edits. Only the backbone family changes.

## Backbone

Pure-PyTorch selective SSM (Mamba-style) + SwiGLU. No `mamba_ssm` CUDA dependency.

## Loop

1. `--baseline` — train 10M for \(S\) steps; seed `best.json` / `model.kept.py`.
2. `--ladder` — train **all** widths 10M→200M once (max-size path check). Skip the short 20-iter smoke; if ladder passes, go straight to 100 RSI iters.
3. For iteration \(t=1..100\): edit `model.py` from a new paper → `--train-10m` → on KEEP → `--promote`.

## Commands

```powershell
E:\smol\.venv\Scripts\python.exe E:\smol\research\experiment-mamba\run.py --baseline
E:\smol\.venv\Scripts\python.exe E:\smol\research\experiment-mamba\run.py --ladder
E:\smol\.venv\Scripts\python.exe E:\smol\research\experiment-mamba\run.py --train-10m --iteration t --paper-id YYYY.NNNNN --idea "..."
E:\smol\.venv\Scripts\python.exe E:\smol\research\experiment-mamba\run.py --promote --iteration t --paper-id YYYY.NNNNN --idea "..."
```

## Logs

- `metrics.jsonl` — per (iteration, scale): BPB, train losses, params, wall time
- `events.jsonl` — train_start / train_end / crash
- `logs/<run_id>-train_loss.jsonl` — **per-step** train loss
- `artifacts/<run_id>/train_loss.jsonl` — same, next to checkpoint
- `JOURNAL.md`, `papers.tsv`, `report.md`, `best.json`
