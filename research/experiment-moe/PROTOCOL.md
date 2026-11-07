# Experiment-moe — pretraining RSI on a Mixture-of-Experts stack

**Sibling of Experiment 2** (transformer). Same gate / steps / promote protocol.

## Backbone

GQA + RoPE attention with sparse SwiGLU MoE (8 experts, top-2). Expert width =
`intermediate_size // top_k` so **active** FFN FLOPs ≈ dense. Metrics log both
`parameter_count` (total) and `active_parameter_count`.

## Commands

```powershell
E:\smol\.venv\Scripts\python.exe E:\smol\research\experiment-moe\run.py --baseline
E:\smol\.venv\Scripts\python.exe E:\smol\research\experiment-moe\run.py --ladder
E:\smol\.venv\Scripts\python.exe E:\smol\research\experiment-moe\run.py --train-10m --iteration t --paper-id YYYY.NNNNN --idea "..."
E:\smol\.venv\Scripts\python.exe E:\smol\research\experiment-moe\run.py --promote --iteration t --paper-id YYYY.NNNNN --idea "..."
```

## Logs

Same as experiment-mamba: `metrics.jsonl`, `events.jsonl`, per-step `train_loss.jsonl`, `JOURNAL.md`.
