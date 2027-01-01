"""Compare object effect prediction with a quasi-static frictional control.
Use RGB only to estimate the common movable shape in the replay. No true
mass, radius, simulator geometry, exact dynamics or action outcome labels.
"""

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .omni_v12_cache import file_digest
from .omni_v12_cycle import read
from .omni_v12_impulse import Impulse, plane, transform
from .omni_v12_invariant import CACHE, DATA
from .omni_v12_polar import POLAR, STATES


def template():
    assert read(POLAR / "moments.json")["sha256"] == file_digest(STATES)
    spec = read(DATA / "motor_color.json")
    z = np.load(STATES)["z"]
    images = np.load(CACHE / "rgb.npy", "r")
    idx = np.flatnonzero(
        (np.linalg.norm(z[:, 2:4] - z[:, :2], axis=1) > 30) & (z[:, 6] > 300) & (z[:, 6] < 365)
    )
    js = np.random.default_rng(77618).choice(idx, 512, replace=False)
    m = np.arange(-48, 49, dtype=np.float32) / 2
    xs, ys = np.meshgrid(m, m, indexing="xy")
    votes = []
    motor = []
    for i in js:
        angle = z[i, 4:6]
        px = z[i, 2] + angle[0] * xs - angle[1] * ys
        py = z[i, 3] + angle[1] * xs + angle[0] * ys
        score = images[i].astype(np.float32) @ np.array(spec["w"], dtype=np.float32)
        mask = ((score > 9) & (score < spec["threshold"] * 1.32)).astype(np.float32)
        votes.append(cv2.remap(mask, px, py, cv2.INTER_LINEAR))
        motor.append(np.sum(score > 1.5 * spec["threshold"]))
    hard = (np.mean(votes, axis=0) > 0.50).astype(np.uint8)
    radius = float(np.sqrt(np.median(motor) / np.pi))
    moment = float(np.average(xs**2 + ys**2, weights=hard))
    assert 2 < radius < 5 and 35 < moment < 190 and 240 < hard.sum() / 4 < 450

    def field(im):
        return cv2.distanceTransform(im, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) / 2.0

    signed = cv2.GaussianBlur(field(1 - hard) - field(hard), (0, 0), 1.3) - radius
    dy, dx = np.gradient(signed, 0.5)
    print("template", int(hard.sum() / 4), radius, moment, flush=True)
    return torch.from_numpy(np.stack([signed, dx, dy]))[None], moment


class Surface(Impulse):
    def __init__(self, coeff, friction=0.35):
        torch.nn.Module.__init__(self)
        self.coeff = coeff
        self.field, self.rg2 = template()
        self.friction = friction

    def response(self, p, u):
        v = (u * self.coeff[None, :, None]).sum(1) / 3
        body = torch.zeros_like(p)
        yaw = torch.zeros(len(p))
        tip = p
        for _ in range(3):
            r = plane(torch.stack([yaw.cos(), yaw.sin()], 1))
            ref = tip - body
            xy = transform(ref, r)
            f = F.grid_sample(
                self.field, xy.view(1, 1, -1, 2) / 24, align_corners=True, padding_mode="border"
            )[0, :, 0].T
            n = F.normalize(transform(f[:, 1:], r.transpose(1, 2)), dim=1, eps=0.01)
            dist = f[:, 0]
            approaching = (-(v * n).sum(1)).clamp_min(0)
            depth = (approaching - dist.relu()).relu()
            tangent = v + approaching[:, None] * n
            tangent = (
                F.normalize(tangent, dim=1, eps=0.1)
                * torch.minimum(tangent.norm(dim=1), self.friction * depth)[:, None]
            )
            push = -n * depth[:, None] + tangent
            lever = ref - n * 3.0
            torque = lever[:, 0] * push[:, 1] - lever[:, 1] * push[:, 0]
            arm2 = torque.square() / push.square().sum(1).clamp_min(0.02)
            # Distribute a non-penetration displacement into translation and
            # spin using the moment of inertia. Tip slows at impact.
            response = 0.82 / (1 + arm2 / self.rg2)
            body = body + push * response[:, None]
            yaw = yaw + torque * response / self.rg2
            tip = tip + v - 0.18 * push
        return torch.cat([tip - p, body, yaw[:, None] * 12], 1)
