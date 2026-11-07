# Experiment-lfm — pretraining RSI on a liquid / LFM-hybrid stack

**Sibling of Experiment 2** (transformer). Same gate / steps / promote protocol.

## Backbone

LFM2-inspired gated short depthwise conv + CfC-style input-dependent blend + SwiGLU.
**Not** classical LTC ODE liquid nets (too slow / unstable for LM RSI).

## Commands

```powershell
E:\smol\.venv\Scripts\python.exe E:\smol\research\experiment-lfm\run.py --baseline
E:\smol\.venv\Scripts\python.exe E:\smol\research\experiment-lfm\run.py --ladder
E:\smol\.venv\Scripts\python.exe E:\smol\research\experiment-lfm\run.py --train-10m --iteration t --paper-id YYYY.NNNNN --idea "..."
E:\smol\.venv\Scripts\python.exe E:\smol\research\experiment-lfm\run.py --promote --iteration t --paper-id YYYY.NNNNN --idea "..."
```

## Logs

Same as experiment-mamba: `metrics.jsonl`, `events.jsonl`, per-step `train_loss.jsonl`, `JOURNAL.md`.
