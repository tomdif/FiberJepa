"""Estimate static camera registration from the background, and wrist latency from motion.

These are diagnostics for a fixed workstation. Registration presumes an
offline reference image and visible static details outside the work area.
No current block state, shift direction or delay settings are supplied.
"""

import cv2
import numpy as np
import torch

from ..evaluate import sha
from .bench import Frame

FILENAME = "models/table_reference.npz"


def build(images="data/multi/rgb4/rgb.npy", file=FILENAME):
    data = np.load(images, mmap_mode="r")
    frames = np.array(data[:: max(1, len(data) // 144)][:144])
    ref = np.median(frames, 0).astype(np.uint8)
    # Ignore the dynamic part of the picture and learn a robust sample
    # of stable edges and surfaces in the remaining region.
    stable = np.percentile(np.abs(frames.astype(np.float32) - ref).mean(-1), 85, axis=0) < 2
    y, x = np.indices(stable.shape)
    use = stable & (x > 6) & (x < 217) & (y > 6) & (y < 151) & ((x < 55) | (x > 169))
    gray = ref.mean(-1)
    edges = np.hypot(*np.gradient(gray)) > 3
    pts = use & (edges | (gray > 38) | ((x + 2 * y) % 17 == 1))
    y, x = np.nonzero(pts)
    assert len(y) > 175
    np.savez(file, x=x, y=y, ref=ref[y, x])
    print("calibration points", len(y), "sha", sha(file))


class Reference:
    def __init__(self, file=FILENAME):
        with np.load(file) as f:
            self.x, self.y, self.ref = f["x"], f["y"], f["ref"].astype(np.float32)
        self.sha = sha(file)

    def fit(self, im):
        best = None
        ref = self.ref
        den = np.square(ref).sum(0)
        shifts = np.arange(-5, 6)
        for dx in shifts:
            a = im[self.y[None, :] + shifts[:, None], self.x[None, :] + dx].astype(np.float32)
            gain = np.clip((a * ref).sum(1) / den, 0.6, 1.55)
            # Suppress moving arm and saturated pixels using a robust fit.
            for _ in range(2):
                d = a - ref * gain[:, None]
                w = 1 / (1 + (d / 3.0) ** 2)
                gain = ((w * a * ref).sum(1) / (w * ref * ref).sum(1).clip(1.0)).clip(0.6, 1.55)
            score = np.minimum(np.abs(a - ref * gain[:, None]), 14.0).mean((1, 2))
            k = score.argmin()
            if best is None or score[k] < best[0]:
                best = float(score[k]), int(dx), int(shifts[k]), gain[k]
        return best

    @staticmethod
    def restore(frame, fit):
        score, dx, dy, gain = fit
        if dx or dy:
            frame = cv2.warpAffine(
                frame,
                np.float32([[1, 0, -dx], [0, 1, -dy]]),
                (224, 224),
                borderMode=cv2.BORDER_REPLICATE,
            )
        if np.max(np.abs(gain - 1)) > 0.005:
            frame = np.clip(np.rint(frame / gain), 0, 255).astype(np.uint8)
        return frame


class Adapted:
    def __init__(self, policy, alignment=True, delay=True):
        self.p = policy
        self.ref = Reference()
        self.align = alignment
        self.compensate = delay
        self.kernel = policy.net.kernel.numpy().copy()
        self.meta = {
            **policy.meta,
            "registration": self.ref.sha if alignment else None,
            "lag_compensation": delay,
        }
        self.reset()

    def __getattr__(self, k):
        return getattr(self.p, k)

    def reset(self):
        self.p.reset()
        self.last = None
        self.attempt = np.zeros(5, np.float32)
        self.earlier = np.zeros(5, np.float32)
        self.evidence = 0.0
        self.fit = None
        self.delayed = False

    def state(self, x):
        if self.last is not None:
            u = self.attempt[:4] @ self.kernel
            v = self.earlier[:4] @ self.kernel
            actual = x[12:15] - self.last[12:15]
            err0 = np.linalg.norm(u[:3] - actual)
            err1 = np.linalg.norm(v[:3] - actual)
            self.evidence = np.clip(self.evidence + err0 - err1, -2.0, 2.0)
            if self.evidence > 0.065:
                self.delayed = True
            if self.evidence < -0.065:
                self.delayed = False
        self.last = x.copy()
        if not (self.compensate and self.delayed):
            return x
        if self.p.mode == "fiber":
            p = self.p
            angle = p.yaw[p.block] * 4
            delta = 10 * (p.approx_object(x) - np.array([0.425, 0, 0]))
            state = torch.from_numpy(
                np.r_[x, delta, np.cos(angle), np.sin(angle)].astype(np.float32)
            )
            y, _ = p.net.step(state, torch.from_numpy(self.attempt))
            adjusted = y[:19].numpy().copy()
            adjusted[17:] = x[17:]
        else:
            adjusted = x.copy()
            adjusted[12:15] += u[:3]
            theta = np.arctan2(x[16], x[15]) + u[3]
            adjusted[15:17] = np.cos(theta), np.sin(theta)
        return adjusted

    @torch.inference_mode()
    def __call__(self, frame):
        im = frame.image
        if self.align and self.p.stage == "observe":
            if self.fit is None:
                self.fit = self.ref.fit(im)
            im = self.ref.restore(im, self.fit)
        x = self.state(frame.arm)
        action = self.p(Frame(im, frame.goal, x, frame.targets))
        self.earlier, self.attempt = self.attempt, action.copy()
        return action


if __name__ == "__main__":
    build()
