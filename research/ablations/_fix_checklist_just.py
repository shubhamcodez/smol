from pathlib import Path
import re

p = Path(r"E:\smol\research\neurips_checklist_body.tex")
text = p.read_text(encoding="utf-8")
justs = [
    r"The abstract and introduction state matched-step keep transfer, family-dependent $\beta_2$ effects, held-out beyond-$\beta_2$ residuals, and that winner-only promotion does not establish 10M-optimal selection for 200M; those match Sections~\ref{sec:exp2}--\ref{sec:ablations} and Limitations.",
    r"A dedicated Limitations subsection covers the $\approx$1M-token batch-1 regime, width/depth/LR confound, winner-only path dependence, single-seed gate decisions and partial paired SD, selection-seed contamination of $\beta_2$ contrasts, unequal/incomplete transformer arm, Study~1 noise, paper-tag/catalog-skip caveats, and MoE residual impurity.",
    r"The paper is empirical and contains no theorems or formal proofs.",
    r"Catalog-arm protocol, seeds, and ablation logs are specified, but the transformer arm used an unreleased interactive LLM prompt log, family-specific MoE $\beta_2$-cycle details are only partially specified, and the width LR table is given as endpoints rather than a full schedule.",
    r"Training code and ablation scripts live in the project tree, but this draft does not yet ship a public anonymized release URL or packaging instructions.",
    r"Data and Methods specify FineWeb shards, $S=2048$, batch/sequence, AdamW betas, width LR endpoints, keep/promote rules, and catalog prefix; remaining gaps are noted under reproducibility.",
    r"Multi-seed tables report mean and sample std over seeds ($n=5$); we note $r=0.52$ is not distinguishable from zero (approx.\ CI and $p$ in text) and that mid-width ladders remain single-seed. Std vs SE is stated as sample std in table captions where applicable.",
    r"Section~3 reports a single RTX 3050 6GB, approximate per-run wall times by family/width, Study~1 $\gtrsim$8 GPU-hours, and $\approx$43 GPU-hours for the 196 logged ablation jobs; family search and full-shard trains are additional and not fully timed.",
    r"The work is small-scale language-model training research on public pretraining text with no human-subjects component; we reviewed the NeurIPS Code of Ethics.",
    r"This draft focuses on measurement of small-scale search transfer and does not yet include a broader-impact discussion; we will add one noting misuse risks of automated training-stack editing.",
    r"We do not release frontier generative models; reported models are tiny pretraining stacks.",
    r"FineWeb is cited with ODC-By 1.0 (Section~3); the ten benchmarks are cited with their original academic terms; Karpathy autoresearch and other papers are credited in Related work and the bibliography.",
    r"Experiment logs and keep sources are in-repo but not yet packaged as a documented public asset release.",
    r"The paper does not involve crowdsourcing or human subjects.",
    r"The paper does not involve human subjects.",
    r"Study~1 uses grok-4.6 as the paper-edit LLM (Methods/Appendix); Exp.~2's transformer arm used an interactive Cursor-agent LLM editor (prompt log not released). Catalog arms did not use an LLM mutator.",
]

i = 0

def repl(_m):
    global i
    out = "Justification: " + justs[i]
    i += 1
    return out

text2, n = re.subn(r"Justification: .*", repl, text)
assert n == 16 and i == 16, (n, i)
p.write_text(text2, encoding="utf-8")
print("ok")
