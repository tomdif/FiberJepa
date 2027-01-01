"""Slow the visual inverse as it consumes the initial goal discrepancy.

The same policy is used at both speeds. The time control ignores visual
progress, and the paired self-goal variant removes part of the residual
command when the agent is already close. No query receives a goal pose.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .omni_v12_cache import file_digest, save_json
from .omni_v12_evaluate import VisualAgent, evaluate, parser


def soft_gain(remaining):
    q = np.clip((remaining - 0.2) / 0.6, 0.0, 1.0)
    return 0.85 + 0.33 * q * q * (3 - 2 * q)


def cancel_bias(plan, stay, remaining):
    weight = np.clip(1 - remaining, 0.0, 1.0) * 0.50
    cap = 0.5 * np.linalg.norm(plan, axis=-1, keepdims=True)
    correction = weight * stay
    return plan - correction * np.minimum(
        1, cap / np.maximum(1e-6, np.linalg.norm(correction, axis=-1, keepdims=True))
    )


class Compliant(VisualAgent):
    clock = False
    cancel = False

    def reset(self, goal):
        super().reset(goal)
        self.scale = None
        self.n = 0

    @torch.inference_mode()
    def decide(self, rgb):
        z = self.encode(rgb)
        h = torch.from_numpy(self.prev)[None].to(self.device)
        plan = self.model.commands(z, self.goal, h)[0].cpu().numpy()
        gap = float(torch.linalg.vector_norm(z - self.goal))
        if self.scale is None:
            self.scale = max(gap, 1e-6)
        remaining = 1 - self.n / 25 if self.clock else gap / self.scale
        if self.cancel:
            bias = self.model.commands(z, z, h)[0].cpu().numpy()
            plan = cancel_bias(plan, bias, remaining)
        actions = np.clip(plan[: self.commit] * soft_gain(remaining), -1, 1).astype(np.float32)
        if not np.isfinite(actions).all():
            raise ValueError("Nonfinite proposal")
        self.prev = np.concatenate([self.prev, actions])[-self.model.history :]
        self.n += len(actions)
        return actions


class TimeControl(Compliant):
    clock = True


class BiasRemoval(Compliant):
    cancel = True


if __name__ == "__main__":
    p = parser()
    choices = {"visual": Compliant, "clock": TimeControl, "bias": BiasRemoval}
    p.add_argument("--variant", choices=choices, required=True)
    args = p.parse_args()
    if args.split != "dev" or args.gain != 1 or args.blend != 0:
        p.error("Development only with default gain and blend")
    args.out.mkdir(exist_ok=True, parents=True)
    stamp = args.out / "controller.json"
    meta = dict(source=file_digest(Path(__file__)), variant=args.variant)
    if stamp.exists():
        import json

        if json.loads(stamp.read_text()) != meta:
            raise ValueError("Changed controller")
    save_json(stamp, meta)
    evaluate(args, agent_factory=choices[args.variant])
