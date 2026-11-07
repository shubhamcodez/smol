"""CLI for experiment-mamba (selective SSM / Mamba-style RSI)."""

from __future__ import annotations

import sys
from pathlib import Path

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(ROOT / "research"))

from hparams import exp2_candidate  # noqa: E402
from rsi_family import FamilyExperiment, run_main  # noqa: E402


def main() -> None:
    exp = FamilyExperiment(
        exp_dir=EXP,
        family="mamba",
        run_prefix="mamba",
        candidate_fn=exp2_candidate,
        editor="experiment-mamba",
    )
    run_main(exp, __doc__)


if __name__ == "__main__":
    main()
