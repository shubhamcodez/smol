# Experiment 2 journal

Agent-applied edits. No xAI. Gate at 10M; promote on keep.

## Status

- Scaffolded `research/experiment2/` (renamed from experiment_cursor).
- Reused calibrated \(S=2048\) and scaled LRs from Experiment 2.
- Budget: **100** paper iterations (10M gate → promote on keep).
- Baseline 10M BPB = **2.2377**; best after i029 (bias+WD0.01) = **1.9769**.

## Iterations

### i000 baseline
- model: `base.py`
- 10M BPB: 2.2377

### i001 — 2410.05258 Differential Transformer
- Idea: differential attention (dual softmax difference + λ + head RMSNorm).
- 10M BPB: **2.3145** (Δ +0.077) → **DISCARD**. Restored baseline. Fixed keep/discard to use `model.kept.py`.

### i002 — 2204.02311 PaLM parallel residuals
- Idea: attn+MLP parallel residual add.
- 10M BPB **2.1602** (Δ −0.0775) → **KEEP**. Promote mean BPB 2.1106, ρ≈−0.90.

### i003 — 2601.02031 Output embedding μ-centering
- 10M BPB 2.1521 (Δ −0.0081) → **DISCARD** (under ε=0.01).

### i004 — 2412.13795 Mix-LN
- 10M BPB **2.1191** (Δ −0.0412) → **KEEP**. Promote mean BPB 2.0902.

### i005 — 2408.00118 Gemma-2 logit soft-capping
- 10M BPB 2.1163 (Δ −0.0027) → **DISCARD** (under ε).

### i006 — 2103.17239 LayerScale
- 10M BPB **2.1008** → **KEEP**. Promote mean BPB 2.0779 (ρ≈−0.20).

### i007 — 2502.02732 Peri-LN embed norm
- 10M BPB 2.1062 (Δ +0.005) → **DISCARD**.

### i008 — 2002.05202 GeGLU
- 10M BPB 2.0954 (Δ −0.0054) → **DISCARD** (under ε).

### i009 — 2003.04887 ReZero
- 10M BPB 2.0963 (Δ −0.0045) → **DISCARD**.

### i010 — 2410.17897 Value Residual Learning
- 10M BPB 2.0985 (Δ −0.002) → **DISCARD**.

### i011 — 2203.00555 DeepNorm
- 10M BPB **2.0905** → **KEEP**. Promote mean BPB 2.0730.

### i012 — 2110.12661 ZerO init
- 10M BPB 2.0902 (Δ −0.0003) → **DISCARD**.

### i013 — 2601.09719 BHyT
- 10M BPB 2.1267 (Δ +0.036) → **DISCARD**.

### i014 — 1706.03762 Transformer dropout p=0.1
- 10M BPB 2.1000 (Δ +0.010) → **DISCARD**.

### i015 — 2002.04745 Pre-LN without sandwich post-norms
- 10M BPB 2.1169 (Δ +0.026) → **DISCARD**.

### i016 — 2309.00071 YaRN / high RoPE base
- 10M BPB 2.0959 (Δ +0.005) → **DISCARD**.

### i017 — 2410.01131 nGPT hypersphere
- 10M BPB 2.1024 (Δ +0.012) → **DISCARD**.

### i018 — 1711.05101 AdamW β2=0.999
- 10M BPB **1.9891** → **KEEP**. Promote mean BPB 1.9796.

### i019 — 2302.06675 Lion optimizer
- 10M BPB 2.0258 (Δ +0.037) → **DISCARD**.

### i020 — 2402.00838 z-loss
- DISCARD (see metrics).

### i021 — 2411.07501 LAuReL
- 10M BPB 2.1168 → **DISCARD**.

### i022 — 2109.08668 Primer squared-ReLU
- DISCARD (Δ +0.005).

### i023 — ungated attention
- DISCARD (Δ +0.016).

### i024–i027
- critical scale / NormFormer / bias / small-init — all discard (several near-misses under ε).

### i028 — 2302.13971 LLaMA WD 0.01 alone
- DISCARD (near miss).

### i029 — bias=True + WD 0.01
- 10M BPB **1.9769** → **KEEP**. Promote mean BPB 1.9776.

### i030–i041
- Mostly discards; several near-misses under ε=0.01. Best still **1.9769** (i029).

### i042–i048
- More discards; 1.5× LR again near-miss (Δ≈−0.008). Best still **1.9769**.

### i049 — 2204.06745 RoPE theta 100k
- Training…

### i049–i057
- Discards; LR sweeps near miss under ε (best still 1.9769 until i058).

### i058 — GEGLU + 1.8× LR
- 10M BPB **1.9655** → **KEEP**. Promote mean BPB **1.9529** (ρ≈−0.1).

### i059–i100
- No further keeps. Strongest near-miss: i090 Mix-LN 0.3 + DeepNorm (2L)^{1/3} + SiLU gate at 10M BPB **1.9593** (Δ −0.0062). Final best remains i058 **1.9655**.
- Ledger: 100 iterations, 7 keeps / 93 discards. Artifacts under `research/experiment2/` only (old xAI experiment2 removed).
