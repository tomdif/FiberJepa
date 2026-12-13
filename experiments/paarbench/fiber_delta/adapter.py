"""Apply a causal correction to a pretrained visual prediction."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

if __package__ == "experiments.paarbench.fiber_delta":
    from ..charts import Chart, key
    from ..delta import Delta, history
    from ..fiber_bridge.adapter import FiberBridge, lift
else:
    from fiber_bridge_core import FiberBridge, lift
    from fiber_chart_core import Chart, key
    from fiber_delta_core import Delta, history


class FiberDelta(FiberBridge):
    def __init__(self, wm, preprocessor, **params):
        signature = key(wm)
        chart = Path(__file__).with_name(f"chart_{signature[:16]}.pt")
        delta = Path(__file__).with_name(f"delta_{signature[:16]}.pt")
        field = torch.load(chart, map_location="cpu", weights_only=True)
        update = torch.load(delta, map_location="cpu", weights_only=True)
        if field["encoder"] != signature or update["encoder"] != signature:
            raise ValueError("Unmatched visual encoder")
        if hashlib.sha256(chart.read_bytes()).hexdigest() != update["chart"]:
            raise ValueError("Different position correction")
        with torch.random.fork_rng(devices=[]):
            self.chart, self.delta = Chart(), Delta()
        self.chart.load_state_dict(field["model"], strict=True)
        self.delta.load_state_dict(update["model"], strict=True)
        super().__init__(wm, preprocessor, **params)
        self.chart.eval().requires_grad_(False).to(self.device)
        self.delta.eval().requires_grad_(False).to(self.device)

    def rollout(self, obs_0, act):
        obs, z = super().rollout(obs_0, act)
        if self.coef is None:
            return obs, z
        start = obs_0["proprio"] * self.pscale + self.pmean
        command = self._physical(act)
        predicted = lift(self.coef, start, command)
        v = obs["visual"]
        anchor, base = v[:, :1, 0], v[:, 1:, 0]
        chart = self.chart(base, predicted[..., :2])
        future = self.delta(anchor, base, chart, history(start, predicted, command))
        future = (chart + future) * 0.5
        visual = torch.cat((v[:, :1], future.unsqueeze(2)), 1)
        z = torch.cat((visual, z[..., visual.shape[-1] :]), -1)
        return {**obs, "visual": visual}, z
