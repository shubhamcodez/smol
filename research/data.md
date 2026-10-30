# Data and model scales

Training and validation tokens are the FineWeb shards already prepared for this repository (`data/shards/train.bin` and `data/shards/val.bin`), encoded with the tied 50,304-token vocabulary. The evaluator holds out bits per byte on the validation shard and also scores a shared 64-question sample from each of ten tasks: MMLU, ARC-Challenge, OpenBookQA, ARC-Easy, HellaSwag, PIQA, WinoGrande, BoolQ, CommonsenseQA, and SocialIQA. The keep rule uses the repository score

```
score = bpb + 2.0 * (1 - mean_benchmark_acc) + 1e-9 * parameter_count
```

Bits per byte, validation loss, per-task accuracy, parameter count, training steps, and tokens seen are stored separately in `scales/<size>/metrics.jsonl`, so the benchmark term can be removed in analysis.

The five models share `base.py`. Only depth, width, head count, and feed-forward width change. Head dimension is 64. The feed-forward width is three times the model width. Grouped-query attention uses the largest divisor of the head count that keeps a 3:1 or 2:1 query-to-KV ratio.

| Scale | Target | Actual parameters | Layers | Width | Heads | KV heads | Feed-forward |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10M | 10,000,000 | 10,070,784 | 17 | 128 | 2 | 1 | 384 |
| 50M | 50,000,000 | 49,228,160 | 16 | 384 | 6 | 2 | 1,152 |
| 100M | 100,000,000 | 100,777,216 | 22 | 512 | 8 | 4 | 1,536 |
| 150M | 150,000,000 | 150,748,800 | 15 | 768 | 12 | 4 | 2,304 |
| 200M | 200,000,000 | 203,068,928 | 22 | 768 | 12 | 4 | 2,304 |

The 10M model is the special case. At width 128 the embedding table is already 6.4M parameters, so most of the remaining budget is depth. A wider 10M model is not available with this vocabulary. That fact is part of the result the study is built to measure: a 10M search is partly a search over a model whose parameters are the vocabulary.

Sequence length is 512 and the micro-batch is 1, matching the existing candidate. Training uses the project virtualenv, whose PyTorch is `2.11.0+cu128`, on the local NVIDIA GeForce RTX 3050 6GB. The system Python is a CPU-only build and is not used. The training budget is 60 seconds of wall clock per trial. Smaller models take more steps in that minute. Tokens seen are logged on every row for that reason. The evaluator also runs at least five optimizer steps.
