"""Use Delta's rollout with visual corrections trained on paired perturbations."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

if __package__ == "experiments.paarbench.fiber_slope":
    from ..charts import key
    from ..fiber_delta.adapter import FiberDelta
else:
    from fiber_chart_core import key
    from fiber_delta_runtime import FiberDelta


class FiberSlope(FiberDelta):
    def __init__(self, wm, preprocessor, training_rule="slope", **params):
        if training_rule not in ("slope", "continued"):
            raise ValueError("Unknown training rule")
        signature = key(wm)
        folder = Path(__file__).parent
        stem = signature[:16] + ".pt"
        file = folder / (training_rule + "_" + stem)
        updates = torch.load(file, map_location="cpu", weights_only=True)
        if updates["preview"] or updates["tag"] != training_rule or updates["encoder"] != signature:
            raise ValueError("Invalid correction")
        if (
            hashlib.sha256((folder / ("delta_" + stem)).read_bytes()).hexdigest()
            != updates["initial"]
        ):
            raise ValueError("Wrong initial field")
        super().__init__(wm, preprocessor, **params)
        # All trainable online tensors and the planner remain in the parent.
        # Both variants use the same input channels and blend.
        self.delta.load_state_dict(updates["model"], strict=True)
