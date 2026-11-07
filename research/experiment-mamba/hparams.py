"""Scale-aware hyperparameters for Experiment 2.

Adam-style width/depth scaling relative to a 768-wide, 24-layer reference:
  lr = 3e-4 * sqrt(768 / n_embd) * sqrt(24 / n_layer)

Same WD for all widths. This replaces the failed v1 setup that used one LR
(3e-4) at every scale and never produced a monotone BPB-vs-size curve.
"""

from __future__ import annotations

import math
from typing import Any

from scale_experiment import SCALES, candidate_for

REF_EMBD = 768
REF_LAYER = 24
BASE_LR = 3e-4
WEIGHT_DECAY = 0.1


def scaled_lr(n_embd: int, n_layer: int) -> float:
    width_factor = math.sqrt(REF_EMBD / max(int(n_embd), 1))
    depth_factor = math.sqrt(REF_LAYER / max(int(n_layer), 1))
    lr = BASE_LR * width_factor * depth_factor
    return min(3e-3, max(1e-5, float(lr)))


def exp2_candidate(scale: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    lr = scaled_lr(int(scale["n_embd"]), int(scale["n_layer"]))
    candidate = candidate_for(
        scale,
        learning_rate=lr,
        weight_decay=WEIGHT_DECAY,
        **overrides,
    )
    return candidate


def lr_table() -> list[dict[str, Any]]:
    rows = []
    for scale in SCALES:
        rows.append(
            {
                "scale": scale["name"],
                "n_embd": scale["n_embd"],
                "n_layer": scale["n_layer"],
                "learning_rate": scaled_lr(scale["n_embd"], scale["n_layer"]),
                "weight_decay": WEIGHT_DECAY,
            }
        )
    return rows
