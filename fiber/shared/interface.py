"""The environment boundary. Only RGB inputs and the last five controls cross it.

The network always receives two images and a 5 by 5 command history. It always
returns five actions per time index. Unused actuators are dropped here, after
the model returns. The same code serves every environment.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

ACTUATORS = 5
SIZE = 112
HISTORY = 5


def sha256(path):
    with Path(path).open("rb") as fd:
        return hashlib.file_digest(fd, "sha256").hexdigest()


def images(rgb):
    import cv2

    if rgb.ndim != 4 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected batch of RGB uint8 frames")
    return np.stack([cv2.resize(t, (SIZE, SIZE), interpolation=cv2.INTER_AREA) for t in rgb])


def history(x):
    if (
        x.ndim != 3
        or x.shape[1] != HISTORY
        or not 0 < x.shape[-1] <= ACTUATORS
        or not np.isfinite(x).all()
    ):
        raise ValueError("Supply five previous actions for one to five actuators")
    out = np.zeros((*x.shape[:2], ACTUATORS), np.float32)
    out[..., : x.shape[-1]] = x
    return out


def controls(plan, width, n):
    if not (
        1 <= width <= ACTUATORS
        and plan.ndim == 3
        and plan.shape[0] == n
        and plan.shape[-1] == ACTUATORS
    ):
        raise ValueError("Invalid common plan")
    host = plan.detach().cpu().numpy()
    if not np.isfinite(host).all() or np.max(np.abs(host)) > 1.00001:
        raise ValueError("Invalid command")
    return np.ascontiguousarray(host[..., :width], np.float32)


class Adapter:
    """Use a single fixed block schedule for every image pair."""

    def __init__(self, planner, device, step):
        self.device = device
        self.planner = planner
        self.step = step
        self.meta = {**planner.meta, "commit": step, "device": str(device)}

    @torch.inference_mode()
    def recurrent(self, obs, memory):
        n = len(obs.current)
        if len(obs.goal) != n or len(obs.history) != n or len(memory) != n:
            raise ValueError("Batch alignment")
        times = {0 if m is None else m for m in memory}
        if len(times) != 1:
            raise ValueError("Batch only synchronous decisions")
        time = times.pop()
        if bool(time) != bool(obs.replan):
            raise ValueError("Inconsistent reset")
        x, g, h = [
            torch.as_tensor(a, device=self.device)
            for a in (images(obs.current), images(obs.goal), history(obs.history))
        ]
        plan = self.planner(x, g, h, time)
        if plan.shape[1] < self.step:
            raise ValueError("Incomplete plan")
        return controls(plan, obs.history.shape[-1], n), [time + self.step] * n
