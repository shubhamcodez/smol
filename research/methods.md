# Methods

## Base architecture

`base.py` is the starting point at every width. It is a decoder-only transformer: sandwich RMSNorm (a pre-norm and a post-norm on each residual branch), rotary positions, grouped-query attention, QK-norm, SwiGLU, a sigmoid gate on the attention output, and a tied input and output embedding. Residual projections are scaled by depth. There is no dropout and no bias. The five widths differ only by the configuration table in `data.md`. Each experiment copies `base.py` into its own `scales/<size>/architecture.py` and trains that file from scratch. A kept edit replaces that file. A discarded edit restores it.

## Search

Each iteration is one trial.

- On a paper turn, the loop asks for a pretraining query, searches arXiv and the venue indexes, and takes the newest hit from 2017 through 2026 that this scale has not already logged. Newer papers are preferred by sorting on year. The paper's abstract is given to the editing model (`grok-4.6`), which must apply one pretraining change in the forward computation, the loss, or the optimizer. Papers already logged for this scale are excluded. The same arXiv id may be used at another width.
- The trial trains for 60 seconds. It is kept when the fixed score drops by at least 0.01 relative to the best score at that width.
- After a kept paper edit, the next three iterations are hyperparameter turns. They halve the learning rate, double the learning rate, and halve weight decay, in that order, each clamped to the evaluator's legal range. A kept hyperparameter setting becomes the new baseline. These turns do not open a new paper. Three turns is a retune of the edit that just landed, not a second search.

Crashes are logged and consume an iteration. The paper that crashed is marked rejected for that scale so the loop cannot select it again there.

The runner copies each proposal to `scales/<size>/iterations/` before training, and the evaluator copies `model.py` to `source.py` next to that trial's checkpoint. The process that wrote the 10M, 50M, and 100M logs, and the early 150M trials, started before those copies, so those scales have no saved proposals. Results counts the files that exist. The search itself uses a 60-second budget. Saved sources can be replayed with `replay_budget.py` for 600 seconds into `scales/<size>/replay-600/metrics.jsonl` without changing the search ledger; that replay was not required for the results below. After search, each kept `architecture.py` is trained on the full shard as described next.

## Score

The search minimizes

```
score = bpb + 2.0 * (1 - mean_benchmark_acc) + 1e-9 * parameter_count
```

`bpb` is held-out FineWeb bits per byte. `mean_benchmark_acc` is the accuracy of one shared 64-question draw from each of ten tasks: MMLU, ARC-Challenge, OpenBookQA, ARC-Easy, HellaSwag, PIQA, WinoGrande, BoolQ, CommonsenseQA, and SocialIQA. Each item is scored by the length-normalized log-likelihood of its choices. The factor 2.0 puts a perfect quiz at zero extra cost and a chance-level quiz near 1.5, the same order as bits per byte. The last term adds 0.01 per 10 million parameters, so an edit that grows the model has to pay for those parameters inside the same 0.01 keep threshold. The logs store the three inputs separately. The paper reports each term, the rank correlation of the composite with bits per byte alone, and how often a keep would flip if the quiz term or the parameter term were removed. During search, BoolQ passages and other long items are clipped to the 512-token context. Models above about 180 million parameters score that same quiz in batches of 8 rather than 32, and one answer at a time if a batch of 8 does not fit. Their training loss is the same mean token loss, computed in 128-token pieces so the output layer fits in 6GB. The accuracy does not depend on the batch size.

## Same change at every width

`--scale-test` trains the model from the width you are searching at every other width. A 10M run then trains that same file at 50M, 100M, 150M, and 200M. Only the depth, width, heads, and feed-forward size change. Learning rate, weight decay, sequence length, batch, and seed stay with the trial. The extra runs use a fixed step count, not the one-minute budget, so a slower wide model is not cut off early. `--scale-test` alone reuses the step count of the trial just finished. `--scale-test --steps 200` trains each other width for 200 steps. This happens after every successful trial, including the baseline, and before a discarded edit is restored. Results go to `scales/<home>/scale-test/metrics.jsonl` and do not enter the other widths' ledgers. Pass `--scales 10m --scale-test --steps 200` to search at 10M and train each other width for 200 steps.

## Final pretraining

After the search, each scale's kept `architecture.py` is trained once on the full training shard: 50 million tokens, in order, one token per position. The peak learning rate and weight decay are the values in that scale's `best.json`, which is the last keep, not the last discarded trial. The learning rate warms up over the first 5 percent of steps and then follows a cosine down to 10 percent of the peak. Gradients are clipped at 1.0. The 60-second trials stay on a constant learning rate; this pass is the pretraining run. Validation bits per byte are measured on the full 1 million-token validation shard. The same ten tasks are then scored on every labeled example, not the 64-question sample. Models above about 180 million parameters use quiz batches of 8 there too, and one answer at a time if that does not fit. The paper compares that full-data score, and each of its three terms, with the 60-second score that the search optimized.

## What is recorded

`scales/<size>/metrics.jsonl` has one row per iteration: phase (baseline, paper, or hyperparameter), status, paper id, idea, score, bits per byte, validation loss, benchmark accuracy, parameter count, steps, tokens, learning rate, and weight decay. `scales/<size>/papers.tsv` is that scale's ledger. `research/papers/<arxiv id>.md` is the citation, the BibTeX, and the outcome at every scale that used the paper. `research/citations.md` collects the BibTeX entries.

Figures are written from those logs: best bits per byte against iteration, best composite score against iteration, the quiz term against iteration, and a scatter of bits per byte against parameter count with kept papers annotated by a short title.

## What this design does not claim

A keep at one width is not, by itself, evidence about a 10B or 10T model. The widths here sit inside one decade. The training budget is one minute on an RTX 3050, and the smaller models see more tokens. The score mixes bits per byte with a 640-question quiz. Those are properties of the measurement, and the logs keep the raw bits per byte so the quiz term can be set aside. Runs are launched with `.venv\Scripts\python.exe` so training lands on the RTX 3050. A CPU-only interpreter is rejected because `scale_experiment.py` requests the CUDA backend.
