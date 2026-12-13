"""Optional single-stream CUDA inference for combined image feedback."""

from __future__ import annotations

import math

import torch

from .accelerated import Captured
from .interval import Ten
from .response import Calibrated
from .spans import OPTIONS

PHASES = OPTIONS["long25"].stages
PERIOD = math.lcm(len(PHASES) * 10, 25)


class TenGraph(Captured):
    """Capture the inner planner while preserving the ten-action bridge and response."""

    @torch.inference_mode()
    def __init__(self, ten):
        self.agent = ten.actor
        self.device = torch.device(self.agent.device)
        if self.device.type != "cuda" or ten.spec != OPTIONS["long25"]:
            raise ValueError("Use a long25 controller on CUDA")
        self.guided = True
        self.field = self.agent.field
        self.net = self.agent.net
        self.limit = None
        self.allocate()

    @staticmethod
    def clock(t):
        if t < 0 or t % 10:
            raise ValueError("Expected a ten-command boundary")
        return t if t < 50 else 50 + (t - 50) % PERIOD

    @staticmethod
    def length(t):
        return 5 * PHASES[(t // 10) % len(PHASES)]

    @classmethod
    def carry_count(cls, t):
        return max(0, cls.length(t - 10) - 10) if t else 0


def capture(controller):
    """Leave image-based calibration outside the graph. Keep retries in eager mode."""
    calibrated = isinstance(controller, Calibrated)
    agent = controller.policy if calibrated else controller
    if isinstance(agent, Ten):
        agent.actor = TenGraph(agent)
        agent.meta = dict(agent.meta, cuda_graph=True)
    else:
        agent = Captured(agent)
    if calibrated:
        controller.policy = agent
        controller.meta = dict(controller.meta, cuda_graph=True)
        return controller
    return agent
