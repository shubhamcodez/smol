# Family RSI experiments

Same protocol as Experiment 2 (transformer). One directory per backbone:

| Dir | Family | Status |
|---|---|---|
| `experiment2/` | Transformer (GQA + SwiGLU) | 100 iters done |
| `experiment-mamba/` | Selective SSM (Mamba-style, pure PyTorch) | smoke → ladder → 100 |
| `experiment-lfm/` | Liquid / LFM hybrid (gated short conv + CfC) | smoke → ladder → 100 |
| `experiment-moe/` | MoE (8 experts, top-2, active-FLOP matched) | smoke → ladder → 100 |

Shared runner: `research/rsi_family.py`. Per-family CLI: `run.py`.

Practical order: `--baseline` (10M) → `--ladder` (all widths once) → 100 RSI iters. No short 20-iter warm-up.
