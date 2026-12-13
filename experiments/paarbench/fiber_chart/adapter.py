"""Correct only the part of a forecast associated with measured actuator motion."""

from __future__ import annotations

from pathlib import Path

import torch

# PAARBench imports method modules under its own package name and includes
# the installed method directory on sys.path just for the duration of import.
if __package__ == "experiments.paarbench.fiber_chart":
    from ..charts import Chart, key
    from ..fiber_bridge.adapter import FiberBridge, lift
else:
    from fiber_bridge_core import FiberBridge, lift
    from fiber_chart_core import Chart, key


class FiberChart(FiberBridge):
    """A learned two-dimensional correction in the frozen encoder's coordinates."""

    def __init__(self, wm, preprocessor, **params):
        signature = key(wm)
        path = Path(__file__).with_name(f"chart_{signature[:16]}.pt")
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["encoder"] != signature:
            raise ValueError("Chart weights do not match this visual encoder")
        # Loading the two auxiliary networks must not perturb action generation.
        with torch.random.fork_rng(devices=[]):
            self.chart = Chart()
        self.chart.load_state_dict(data["model"], strict=True)
        self.chart.eval().requires_grad_(False)
        super().__init__(wm, preprocessor, **params)
        self.chart.to(self.device)

    def rollout(self, obs_0, act):
        obs, z = super().rollout(obs_0, act)
        if self.coef is None:
            return obs, z
        start = obs_0["proprio"] * self.pscale + self.pmean
        measured = lift(self.coef, start, self._physical(act))[..., :2]
        # Leave the initial frame, other channels, and the autoregressive
        # inputs unchanged. No ground-truth endpoint or goal is read here.
        corrected = self.chart(obs["visual"][:, 1:, 0], measured)
        visual = torch.cat([obs["visual"][:, :1], corrected.unsqueeze(2)], 1)
        z = torch.cat([visual, z[..., visual.shape[-1] :]], -1)
        return {**obs, "visual": visual}, z
