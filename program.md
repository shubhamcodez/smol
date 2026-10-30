# Autoresearch operating contract

The objective is to lower the fixed `score` reported by `fixed_benchmark.py`.

```
score = bpb + 2.0 * (1 - mean_benchmark_acc) + 1e-9 * parameter_count
```

`bpb` is held-out FineWeb bits-per-byte. `mean_benchmark_acc` averages a random
64 questions from each of ten tasks, scored by log-likelihood: MMLU,
ARC-Challenge, OpenBookQA, ARC-Easy, HellaSwag, PIQA, WinoGrande, BoolQ,
CommonsenseQA, and SocialIQA. One loop run shares that draw across the
baseline and trials.
Lower is better.

## Literature-driven methodology

Research ideas come from top-venue papers (ICLR, NeurIPS, EMNLP, AAAI, ACL,
ICML, …), not from unlogged intuition.

1. The loop asks for a method search, then takes the arXiv id from the search
   hit. Do not pass an arXiv id on the command line.
2. If that id is already in `papers.tsv`, skip it and search again.
3. Log the hit before the trial.
4. Extract one intelligible mutation. That can be a hyperparameter, or a real
   architecture or method change in `model.py` (attention, feed-forward, norms,
   positions, initialization) drawn from a logged paper — Kimi, Qwen, Mistral,
   and the rest of the literature are in scope.
5. Run the loop from the current best checkpoint when the weights still match.
   Architecture edits train from scratch for that trial.
6. Mark the paper `applied`, `skipped`, or `rejected` with the run id and idea.

`papers.tsv` is append-only. Latest row per `arxiv_id` is the current status.

## Checkpoints

- Each evaluator run writes weights under `artifacts/<run_id>/`.
- Accepted improvements are promoted to `checkpoints/best/` (`model.pt`,
  `candidate.json`, `metrics.json`, `meta.json`).
- Resume later with:

```powershell
python .\loop.py --resume --iterations 4 --budget-seconds 30 --training-backend cuda
```

Architecture-changing mutations skip weight load and train from scratch; optimizer
or schedule mutations warm-start from `checkpoints/best`.

## Files and boundaries

- `model.py` is the research surface. Each trial rewrites it from one searched
  paper, then the loop keeps or restores the file.
- `candidate.json` holds the training setup the evaluator applies (width, depth,
  learning rate, batch). It is not a search grid.
- `fixed_benchmark.py`, `pretrain_eval.py`, shard preparation, scoring formula,
  time budget, and benchmark truncation stay fixed during an experiment.
- `data/shards/{train,val}.bin` are the immutable tokenized surfaces for a run.
- `results.tsv` is the experiment ledger. Append to it; `--reset` is the only way to clear it.
- `papers.tsv` is the literature ledger. Never silently delete or rewrite it.
- `scores.tsv` is the model scoreboard (our runs + published references).
- `best.json` / `checkpoints/best/` are the last accepted candidate and weights.

## Loop

1. Optionally resume from `checkpoints/best`.
2. Run a baseline before changing anything.
3. Search for one method and rewrite `model.py` from that paper.
4. Train for the same wall-clock budget on FineWeb shards.
5. Measure held-out BPB and one random 64-question sample of each of the ten tasks in the score. That sample is shared by the baseline and every trial in the session.
6. Keep the mutation only when its score improves by at least 0.01.
7. Log every completed experiment and update paper status when applicable.
