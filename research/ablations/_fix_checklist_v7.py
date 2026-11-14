from pathlib import Path
import re

p = Path(r"E:\smol\research\neurips_checklist_body.tex")
text = p.read_text(encoding="utf-8")

# Replace answer+justification blocks by matching question order via Justification lines
justs = [
    r"The abstract and introduction state matched-step keep transfer, family-dependent $\beta_2$ effects, held-out beyond-$\beta_2$ residuals, and that winner-only promotion does not establish 10M-optimal selection for 200M; those match Sections~\ref{sec:exp2}--\ref{sec:ablations} and Limitations.",
    r"A dedicated Limitations subsection covers the $\approx$1M-token batch-1 regime, width/depth/LR confound, winner-only path dependence, single-seed gate decisions, sample SD of champion$-\beta_2{=}0.999$ and of keep$-$then-best, selection-seed contamination, unequal/incomplete transformer arm, Study~1 noise, paper-tag/catalog-skip caveats, and MoE residual impurity.",
    r"The paper is empirical and contains no theorems or formal proofs.",
    r"Catalog-arm protocol, seeds, width LRs (Appendix Table~\ref{tab:width-lr}), and the MoE $\beta_2$-cycle meaning are specified, but the transformer arm used an unreleased interactive Cursor-agent prompt log whose underlying LLM version was not recorded.",
    r"Training code and ablation scripts live in the project tree, but this draft does not yet ship a public anonymized release URL or packaging instructions.",
    r"Data and Methods specify FineWeb shards, $S=2048$, batch/sequence, AdamW betas, the full width LR table, keep/promote rules, catalog prefix/skips, and the MoE $\beta_2$-cycle semantics.",
    r"Multi-seed tables report mean and sample std over seeds ($n=5$), including SD(keep$-$then-best); approximate 95\% CIs are given for the headline transfer $r$ values. Mid-width ladders remain single-seed.",
    r"Section~3 reports a single RTX 3050 6GB, approximate per-run wall times by family/width, Study~1 $\gtrsim$8 GPU-hours, $\approx$43 GPU-hours for 196 logged ablations, $\sim$65 GPU-hours for family 10M searches, and a rough project total of $150$--$200$ GPU-hours including promotes, final trains, and unlogged preliminaries.",
    r"The work is small-scale language-model training research on public pretraining text with no human-subjects component; we reviewed the NeurIPS Code of Ethics.",
    r"A Broader impacts paragraph notes cheaper transfer measurement as a benefit and automated stacking of opaque training edits / misuse of editing agents as risks; models here are tiny.",
    r"We do not release frontier generative models; reported models are tiny pretraining stacks.",
    r"FineWeb is cited (correct title) with ODC-By 1.0; MMLU/HellaSwag (MIT), ARC/BoolQ (CC BY-SA), and WinoGrande (CC BY) are named; remaining benchmarks are used under original academic terms without redistributing labels.",
    r"Experiment logs and keep sources are in-repo but not yet packaged as a documented public asset release.",
    r"The paper does not involve crowdsourcing or human subjects.",
    r"The paper does not involve human subjects.",
    r"Study~1 uses grok-4.6 as the paper-edit LLM; Exp.~2's transformer arm used an interactive Cursor agent (underlying LLM version not recorded; prompt log not released). Catalog arms did not use an LLM mutator.",
]

answers = [
    r"\answerYes{}",
    r"\answerYes{}",
    r"\answerNA{}",
    r"\answerNo{}",
    r"\answerNo{}",
    r"\answerYes{}",
    r"\answerYes{}",
    r"\answerYes{}",
    r"\answerYes{}",
    r"\answerYes{}",  # broader impacts now Yes
    r"\answerNA{}",
    r"\answerYes{}",
    r"\answerNo{}",
    r"\answerNA{}",
    r"\answerNA{}",
    r"\answerYes{}",
]

# Replace Answer lines in order
ans_i = [0]

def repl_ans(m):
    i = ans_i[0]
    ans_i[0] += 1
    return f"Answer: {answers[i]}"

text2, n_ans = re.subn(r"Answer: \\answer(?:Yes|No|NA|TODO)\{\}", repl_ans, text)
assert n_ans == 16, n_ans

just_i = [0]

def repl_just(m):
    i = just_i[0]
    just_i[0] += 1
    return "Justification: " + justs[i]

text3, n_just = re.subn(r"Justification: .*", repl_just, text2)
assert n_just == 16 and just_i[0] == 16, (n_just, just_i[0])

# curly quotes cleanup
text3 = (
    text3.replace("\u201c", "``")
    .replace("\u201d", "''")
    .replace("\u2014", "---")
    .replace("\u2019", "'")
)
p.write_text(text3, encoding="utf-8")
print("checklist updated")
