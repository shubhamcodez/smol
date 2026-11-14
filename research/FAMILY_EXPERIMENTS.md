# Family RSI experiments

Same protocol as Experiment 2 (transformer). One directory per backbone:

| Dir | Family | Status |
|---|---|---|
| `experiment2/` | Transformer (GQA + SwiGLU) | 100 iters done (best 10M BPB 1.966) |
| `experiment-mamba/` | Selective SSM (Mamba-style, pure PyTorch) | 100 iters done (best 1.973) |
| `experiment-lfm/` | Liquid / LFM hybrid (gated short conv + CfC) | 100 iters done (best 2.002) |
| `experiment-moe/` | MoE (8 experts, top-2, active-FLOP matched) | 100 iters done (best 1.999) |

Shared runner: `research/rsi_family.py`. Per-family CLI: `run.py`.

Practical order: `--baseline` (10M) → `--ladder` (all widths once) → 100 RSI iters. No short 20-iter warm-up.
