# Score measurement

The search minimizes `score = bpb + 2.0 * (1 - mean_benchmark_acc) + 1e-9 * parameter_count`. A trial is kept when that score falls by at least 0.01. The tables replay that same threshold on the logged score, on bits per byte alone, on bits per byte plus the parameter term (quiz removed), and on bits per byte plus the quiz term (parameter term removed). A flip is a trial where two of those rules disagree. In the second table, vs BPB, No quiz, and No param are those flip counts. Spearman correlation is between the composite and bits per byte across scored trials, including the baseline. Numbers are whatever `scales/*/metrics.jsonl` contains when this file is generated. A scale whose log has not reached iteration 100 is still running.

| Scale | Scored | Crashes | Start BPB | Best BPB | Start score | Best score | Spearman |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10m | 101 | 0 | 2.352 | 2.274 | 3.696 | 3.592 | 0.725 |
| 50m | 101 | 0 | 2.263 | 2.198 | 3.640 | 3.571 | 0.583 |
| 100m | 99 | 2 | 2.374 | 2.277 | 3.812 | 3.680 | 0.192 |
| 150m | 99 | 2 | 2.365 | 2.287 | 3.860 | 3.764 | 0.825 |
| 200m | 78 | 1 | 2.415 | 2.344 | 3.930 | 3.872 | 0.947 |

| Scale | Logged | Composite | BPB only | vs BPB | No quiz | No param |
|---|---:|---:|---:|---:|---:|---:|
| 10m | 4 | 4 | 2 | 4 | 4 | 0 |
| 50m | 3 | 3 | 4 | 3 | 3 | 0 |
| 100m | 2 | 2 | 1 | 1 | 1 | 0 |
| 150m | 4 | 4 | 2 | 2 | 2 | 0 |
| 200m | 3 | 3 | 3 | 2 | 2 | 0 |

Across the scored trials in this file, the quiz term ranges from 1.288 to 1.375 and the parameter term ranges from 0.010 to 0.203. The quiz term is the same order of magnitude as bits per byte. The parameter term moves a keep only when an edit changes the parameter count by about ten million or more.

## Trials where the composite and bits per byte disagree

| Scale | Iteration | Phase | Paper | Composite | Bits per byte | BPB | Score |
|---|---:|---|---|---|---|---:|---:|
| 10m | 12 | paper | 2605.27075 | discard | keep | 2.282 | 3.645 |
| 10m | 15 | paper | 2607.16669 | keep | discard | 2.282 | 3.617 |
| 10m | 17 | hpo | - | keep | discard | 2.280 | 3.606 |
| 10m | 33 | paper | 2603.14315 | keep | discard | 2.279 | 3.595 |
| 50m | 1 | paper | 2608.13545 | discard | keep | 2.246 | 3.648 |
| 50m | 4 | hpo | - | keep | discard | 2.227 | 3.595 |
| 50m | 12 | hpo | - | discard | keep | 2.198 | 3.595 |
| 100m | 5 | paper | 2610.32492 | keep | discard | 2.292 | 3.680 |
| 150m | 2 | hpo | - | keep | discard | 2.324 | 3.797 |
| 150m | 28 | hpo | - | keep | discard | 2.300 | 3.764 |
| 200m | 25 | paper | 2604.23475 | discard | keep | 2.348 | 3.886 |
| 200m | 42 | paper | 2506.05447 | keep | discard | 2.354 | 3.873 |

## Kept files

The file on disk is the last composite keep. Its bits per byte can be worse than the best bits per byte in the table above, because a discarded trial can improve bits per byte without clearing the 0.01 composite threshold.

10m (finished). Last composite keep: iteration 33 (paper 2603.14315), learning rate 0.0006, weight decay 0.1, 562 steps, bits per byte 2.279, score 3.595. Logged change: Keep the shared ~204M pre-norm decoder (Gemma-2 sandwich RMSNorm, RoPE, GQA, QK-norm, SwiGLU, gated attention, tied 50304 vocab) and replace sequential resid.... Architecture edit vs the sequential sandwich baseline: PaLM/GPT-J parallel residuals (attention and MLP from the same residual, summed in one skip).

50m (finished). Last composite keep: iteration 10 (paper 2605.25263), learning rate 0.00015, weight decay 0.1, 546 steps, bits per byte 2.210, score 3.571. Logged change: Add LayerScale (learnable per-channel residual multipliers) on the parallel attention and MLP branches so deep residual mixing is initialized near identity a.... Paper edit (this file): LayerScale on parallel attn+MLP residuals (Touvron et al. 2021, arXiv:2103.17239).

100m (finished). Last composite keep: iteration 5 (paper 2610.32492), learning rate 0.0003, weight decay 0.1, 237 steps, bits per byte 2.292, score 3.680. Logged change: Keep the shared recursive-pretraining decoder (Gemma-2 sandwich RMSNorm, RoPE, GQA, QK-norm, SwiGLU, gated attention, tied embeddings) and add CaiT LayerScal.... Paper edit (one change): CaiT LayerScale on residual branches (Touvron et al., arXiv:2103.17239).

150m (finished). Last composite keep: iteration 28 (hpo), learning rate 0.0003, weight decay 0.1, 263 steps, bits per byte 2.300, score 3.764. Logged change: double learning rate. Architecture edit vs the sequential sandwich block: PaLM/GPT-J parallel attention and MLP (arXiv:2204.02311). Attention and SwiGLU share one pre-norm hidden state; sandwich post-norms are summed onto the residual.

200m (still running). Last composite keep: iteration 42 (paper 2506.05447), learning rate 0.0003, weight decay 0.1, 169 steps, bits per byte 2.354, score 3.873. Logged change: Keep the Gemma-2 sandwich RMSNorm decoder, GQA, RoPE, QK-norm, SwiGLU, gated attention, and tied embeddings, but replace sequential residuals with PaLM paral....

## Unchanged trials

The seed is fixed, and the budget is one minute of wall clock rather than a fixed step count. A scored trial is a repeat when its score, bits per byte, step count, and parameter count match an earlier scored trial at the same width. The same code can still produce a different score when that minute fits a different number of steps. Crashes are not included.

| Scale | Scored | Distinct outcomes | Repeats |
|---|---:|---:|---:|
| 10m | 101 | 56 | 45 |
| 50m | 101 | 40 | 61 |
| 100m | 99 | 24 | 75 |
| 150m | 99 | 62 | 37 |
| 200m | 78 | 40 | 38 |

Where a trial saved its source, that file can be compared with the kept architecture. Same steps, different score counts kept-architecture copies that share a learning rate, weight decay, and step count but not a score. Scales from before the source copy was added have no saved files.

| Scale | Saved sources | Distinct files | Identical to kept | Step span | Same steps, different score |
|---|---:|---:|---:|---|---:|
| 10m | 0 | 0 | 0 |  | 0 |
| 50m | 0 | 0 | 0 |  | 0 |
| 100m | 0 | 0 | 0 |  | 0 |
| 150m | 67 | 6 | 62 | 136-259 | 0 |
| 200m | 78 | 6 | 73 | 77-183 | 0 |

## Cross-scale outcomes

Each scale has its own ledger. A paper is a keep at a width when that ledger marks it applied, and a discard when the ledger marks it rejected. The table lists every paper kept at least once and the outcome at every width where it was also tried.

| Paper | Title | 10m | 50m | 100m | 150m | 200m |
|---|---|---|---|---|---|---|
| 2603.14315 | Enhancing LLM Training via Sp... | keep | - | - | - | - |
| 2607.16669 | OpenLanguageModel: Readable a... | keep | discard | discard | discard | discard |
| 2610.15124 | ShellElastic: Scalable Elasti... | keep | - | discard | - | - |
| 2605.25263 | Mimir: Large-scale Multilingu... | - | keep | - | discard | - |
| 2610.35130 | TUON: A Tensor-Aware Optimize... | - | keep | - | - | discard |
| 2608.30320 | On the Design of Qwen3.8-Next... | discard | discard | keep | discard | discard |
| 2610.32492 | Accordion: Elastic-Depth Infe... | - | discard | keep | discard | discard |
| 2402.08971 | Structured Language Generatio... | discard | discard | discard | keep | discard |
| 2410.20022 | Dynamic layer selection in de... | discard | discard | discard | keep | discard |
| 2506.05447 | Training Dynamics Underlying... | discard | discard | discard | discard | keep |
| 2603.05369 | Progressive Residual Warmup f... | discard | discard | discard | discard | keep |
| 2606.00605 | Looped Transformers with Laye... | - | - | discard | discard | keep |

12 papers were kept at least once. 0 were kept at two widths. 11 were kept at one width and discarded at another. 1 were kept at one width and have not been tried at another width in these logs.

The logged idea is the edit that was written into the model. It is not a check that the edit implements the named paper. At each finished width, most paper turns repeat the change already kept there.

| Scale | Paper trials | Mention parallel | Mention LayerScale |
|---|---:|---:|---:|
| 10m | 91 | 86 | 0 |
| 50m | 94 | 91 | 85 |
| 100m | 94 | 0 | 91 |
| 150m | 94 | 87 | 0 |
| 200m | 69 | 65 | 0 |

Notes under `research/papers` cover 205 of 205 ledger ids.
