"""One image-goal policy for every actuator layout.

No dataset name, measurement calibration, solver switch, privileged position
or success information enters the policy. Candidate perturbations are shared
by every batch. The only actuator information is the number of output axes.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

from fiber.multimodal import Signal, basis

from .robot_data import ensure

HORIZON = 8
CANDIDATES = 64
DELAYS = (1, 4, 8)
METHODS = ("hold", "inverse", "forward", "cycle", "fixed_mean", "constant")


def unpack(means):
    """Three prefix averages specify the piecewise constant inverse estimate."""
    first, half, full = means.float().unbind(1)
    second = (4 * half - first) / 3
    last = 2 * full - half
    raw = torch.cat(
        (first[:, None], second[:, None].expand(-1, 3, -1), last[:, None].expand(-1, 4, -1)), 1
    )
    return raw.clamp(-1, 1)


@lru_cache(maxsize=16)
def noise(axes):
    """A fixed set of mirrored low-frequency paths in normalized command units."""
    g = torch.Generator().manual_seed(630945)
    count = CANDIDATES // 2
    offsets = torch.randn(count // 2, 1, axes, generator=g)
    offsets[0] = 0
    scale = torch.linspace(0.12, 0.85, len(offsets))[:, None, None]
    shifts = torch.cat([offsets, -offsets]) * scale.repeat(2, 1, 1)
    coeff = torch.randn(count, 3, axes, generator=g)
    coeff[:, 1:] *= torch.tensor([0.5, 0.25])[None, :, None]
    coeff[0] = 0
    curve = HORIZON * (basis(HORIZON, 3)[1:].T @ coeff)
    curve = torch.cat([curve, -curve]) * 0.28
    return shifts, curve - curve.mean(1, keepdim=True)


def project(center, curve):
    """Shrink each actuator's zero-sum deviation to the largest feasible amplitude up to one."""
    extent = torch.where(curve > 0, 1 - center, 1 + center)
    scale = (
        torch.where(curve != 0, extent / curve.abs().clamp_min(1e-12), 1.0)
        .amin(-2, keepdim=True)
        .clamp(0, 1)
    )
    return (center + scale * curve).clamp(-1, 1)


def proposals(start, fixed_mean):
    b, t, axes = start.shape
    ensure(t == HORIZON and axes >= 1, "Control horizon")
    shift, curve = noise(axes)
    center = start.mean(1, keepdim=True)[:, None]
    dev = start[:, None] - center
    if not fixed_mean:
        shift = torch.cat((torch.zeros_like(shift), shift)).to(start.device)
        center = (center + shift).clamp(-1, 1)
    paths = project(center, dev + curve.to(start.device))
    paths[:, 0] = start
    paths[:, CANDIDATES // 2] = start.mean(1, keepdim=True)
    ensure(paths.shape == (b, CANDIDATES, t, axes), "Plan dimensions")
    return paths


def standard(x):
    return (x - x.mean(-1, keepdim=True)) / x.std(-1, correction=0, keepdim=True).clamp_min(1e-4)


def choose(model, scene, target, axis_count, method):
    """Use the shared inverse query and optionally rank candidates with the same network."""
    ensure(method in METHODS, "Unknown ranking rule")
    if method == "hold":
        return target.new_zeros((len(target), HORIZON, axis_count))
    inv = model.predict(scene, [("action", h) for h in DELAYS], cue=target)
    start = unpack(inv.values[:, :, :axis_count])
    if method == "inverse":
        return start
    if method == "constant":
        return start.mean(1, keepdim=True).expand_as(start)
    plans = proposals(start, method == "fixed_mean")
    predicted = model.candidates(scene, [("rgb", HORIZON)], plans)
    rgb = (predicted.latent[:, :, 0] * target[:, None]).sum(-1)
    if method == "cycle":
        command = model.target({"action": Signal(plans.flatten(0, 1))}).unflatten(0, rgb.shape)
        reverse = (command * inv.latent[:, -1, None]).sum(-1)
        prior = -(plans - start[:, None]).square().mean((-2, -1))
        score = standard(rgb) + standard(reverse) + standard(prior)
    else:
        score = rgb
    ensure(torch.isfinite(score).all(), "Invalid action score")
    return plans[torch.arange(len(plans), device=target.device), score.argmax(-1)]


def frame(x):
    """Match the 112 then 64 pixel preprocessing of the joint training packs."""
    import cv2

    for n in (112, 64):
        if x.shape[1:3] != (n, n):
            x = np.stack([cv2.resize(item, (n, n), interpolation=cv2.INTER_AREA) for item in x])
    return x


class ImageGoal:
    def __init__(self, model, method):
        self.model = model
        self.device = next(model.parameters()).device
        self.method = method

    @torch.inference_mode()
    def plan(self, current, goal, axes):
        data = torch.from_numpy(np.concatenate([frame(current), frame(goal)])).to(self.device)
        x, y = data.chunk(2)
        scene = self.model.observe({"rgb": Signal.now(x)})
        target = self.model.target({"rgb": Signal.now(y)})
        return choose(self.model, scene, target, axes, self.method).cpu().numpy()

    def __call__(self, obs):
        return self.plan(obs.current, obs.goal, obs.history.shape[-1])
