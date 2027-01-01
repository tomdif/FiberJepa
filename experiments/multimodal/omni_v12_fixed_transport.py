"""Test carry vs push and observed vs commanded displacement on fixed Cube.

Uses frozen RGB-only approach and self-motion readouts, plus a programmed
controller. Treat slip as uncertainty in how much wrist motion is transmitted.
A closing grasp can replace unilateral pushing with a two-sided constraint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import omni_v12_fixed as base
from .omni_v12_cache import file_digest, save_json


def saturate(v, limit):
    return v * min(1.0, limit / max(1e-8, np.linalg.norm(v)))


class Transport(base.ClosingPoint):
    @torch.inference_mode()
    def reset(self, im, goal):
        super().reset(im, goal)
        self.sent = np.zeros(2)
        self.origin = None
        self.contact_time = None
        self.stop_at = None

    @torch.inference_mode()
    def decide(self, rgb):
        if self.i < 8:
            return super().decide(rgb)
        t = self.i
        self.i += 1
        z, r = self.encode(rgb)
        if t == 8:
            self.basis.append(((z - self.zref) @ self.motion).numpy()[:2])
            self.rot = base.estimate_rotation(self.test[::2], np.stack(self.basis))
            self.meta.update(map=self.rot.tolist(), response=np.stack(self.basis).tolist())
            self.mode = "approach"
        carry = self.variant in ("drag", "lift", "carry")
        behind = 0.0 if carry else self.offset
        direction = self.direction
        rel = r[:2] - behind * direction
        gap = None
        moved = None
        progress = self.progress(rgb)
        if self.mode == "approach" and ((np.linalg.norm(rel) < 0.60 and r[2] > -4.5) or t >= 19):
            self.mode = "lower"
        if self.mode == "lower" and ((r[2] > -0.35 and t >= 20) or t >= 26):
            self.mode = "grip"
            self.contact_time = t
        if self.mode == "approach":
            xy = saturate(0.64 * rel, 1.05)
            dz = np.clip(0.45 * (r[2] + 3.0), -0.94, 0.15)
            grip = -0.16 if carry else 0.55
        elif self.mode == "lower":
            xy = saturate(0.38 * rel, 0.65)
            dz = np.clip(0.50 * r[2] - 0.13, -0.92, 0.0)
            grip = -0.16 if carry else 0.55
        else:
            age = t - self.contact_time
            dwell = 4 if carry else 1
            if age < dwell:
                xy = saturate(0.18 * rel, 0.20) if carry else np.zeros(2)
                dz = -0.12 if age <= 1 else 0.0
                grip = 0.55
            else:
                if self.origin is None:
                    self.origin = z
                self.mode = "slide"
                step = age - dwell
                moved = ((z - self.origin) @ self.motion).numpy()[:2]
                observed = 0.10 if self.variant in ("drag", "inertial") else 0.75
                displacement = moved * observed + self.sent * (1 - observed)
                desired = self.length + behind + self.extension
                gap = desired * direction - displacement
                xy = saturate(0.53 * gap, 0.74 if carry else 0.64)
                dz = -0.12 if not carry else 0.0
                if self.variant == "lift":
                    dz = 0.52 if step < 3 else (-0.53 if step >= 10 else 0.0)
                    if step < 2:
                        xy *= 0.25
                grip = 0.55
                if self.stop_at is None and (
                    (np.linalg.norm(gap) < 0.28 and step >= 4)
                    or (carry and t >= 43)
                    or (self.variant == "soft" and progress > 0.49 and np.dot(gap, direction) < 1.8)
                ):
                    self.stop_at = t
                if self.stop_at is not None:
                    self.mode = "release"
                    xy = np.zeros(2)
                    pause = t - self.stop_at
                    if carry:
                        grip = -0.45 if pause >= 1 else 0.5
                        dz = -0.25 if self.variant == "lift" and pause < 2 else (0.54 if pause >= 3 else 0.0)
                    else:
                        dz = 0.54 if pause < 4 else 0.0
                self.sent += xy
        u = np.clip(np.r_[xy @ self.rot.T, dz, 0.0, grip], -1, 1).astype(np.float32)
        if not np.isfinite(u).all():
            raise ValueError("bad command")
        self.trace.append(
            dict(
                phase=self.mode,
                u=u.tolist(),
                r=r.tolist(),
                progress=progress,
                estimated=None if moved is None else moved.tolist(),
                gap=None if gap is None else gap.tolist(),
            )
        )
        return u


def run(a):
    # Reuse the sealed evaluator, swapping only the policy constructor in
    # this process. Keep the new policy's provenance separate from the scorer.
    a.out.mkdir(exist_ok=True, parents=True)
    receipt = dict(
        script=file_digest(Path(__file__)),
        evaluator=file_digest(Path(base.__file__)),
        policy=a.variant,
        extension=a.extension,
        split=a.split,
    )
    p = a.out / "controller.json"
    if p.exists() and json.loads(p.read_text()) != receipt:
        raise ValueError("changed controller")
    save_json(p, receipt)
    with patch.object(base, "ClosingPoint", Transport):
        base.run(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    r = Path("results/multimodal/omni_v12")
    p.add_argument("--model", type=Path, default=r / "cube/coherence_s0/model_5000.pt")
    p.add_argument("--approach", type=Path, default=r / "cube/closure_s0/approach.pt")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--snapshots", type=Path, default=r / "fixed_paired/resets")
    p.add_argument("--variant", choices=["drag", "carry", "lift", "soft", "inertial"], required=True)
    p.add_argument("--extension", type=float, default=0.0)
    p.add_argument("--offset", type=float, default=2.7)
    p.add_argument("--count", type=int, default=30)
    p.add_argument("--split", choices=["dev"], default="dev")
    run(p.parse_args())
