"""Approve or decline timing changes once, on the first proposed intervention."""

from unittest.mock import patch

import torch

from . import omni_v12_speed_agreement as rules
from . import omni_v12_speed_bank as speed

base = speed.base
EXTRA = 8
KINDS = ["open", "tempo", "paired"]


class Planner(speed.Planner):
    def __init__(self, net, ssl, kind):
        assert kind in KINDS
        super().__init__(net, ssl, kind)
        self.mode = kind
        self.allow = None

    @torch.inference_mode()
    def plan(self, x, g, axes):
        if self.mode != "paired":
            return super().plan(x, g, axes)
        self.kind = "open" if self.allow is False else "tempo"
        original = base.predict
        primary = []

        def forecast(*args):
            command, observation = original(*args)
            primary.append(command)
            return command, observation

        with patch.object(base, "predict", forecast):
            action = super().plan(x, g, axes)
        assert len(primary) == 1
        event = self.events[-1]
        decide = self.allow is None and event["use"] and not event["same"]
        if decide:
            self.allow = rules.approve(event["cost"][1], event["offer"])["paired"]
            if not self.allow:
                self.last = primary[0][None].float()
                action = self.last[:, :, :axes].contiguous().cpu().numpy()
        event.update(decide=bool(decide), allow=self.allow)
        return action
