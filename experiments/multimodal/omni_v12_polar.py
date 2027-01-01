"""A rotation-equivariant visual code from spatial harmonics of action-linked color.

For a rigid body seen from above, central complex moment k rotates by k times
the angle. The third and second harmonics together break the rotational
ambiguity. We choose a branch using their quotient, then use the stronger
third harmonic locally. This is an engineered visual prior for PushT.
"""

from pathlib import Path

import numpy as np
import torch

from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import ROOT, read
from .omni_v12_invariant import CACHE, DATA

POLAR = ROOT / "polar"
STATES = POLAR / "moments.npz"


class Harmonics:
    def __init__(self, spec, device="cpu"):
        self.axis = torch.tensor(spec["w"], dtype=torch.float32, device=device)
        self.threshold = float(spec["threshold"])
        self.bg = torch.tensor(spec["background"], dtype=torch.float32, device=device)
        self.xy = (
            torch.stack(torch.meshgrid(torch.arange(112), torch.arange(112), indexing="xy"), -1)
            .reshape(-1, 2)
            .to(device=device, dtype=torch.float32)
        )

    def __call__(self, rgb):
        x = rgb.reshape(-1, 112 * 112, 3).float()
        score = x @ self.axis
        # Strong response gives a stable center even in contact with weaker colors.
        motor = (score - self.threshold * 1.5).clamp(0, 60)
        agent = (motor @ self.xy) / motor.sum(1, keepdim=True).clamp_min(1)
        dist = ((self.xy[None] - agent[:, None]) ** 2).sum(2)
        # Look for the next strongest moving surface with similar chroma,
        # below the actuator threshold. Reject white borders and the actuator.
        mask = ((score - 5.0) / 12.0).clamp(0.0, 1.0) * ((self.threshold * 1.32 - score) / 10.0).clamp(0, 1)
        mask *= ((self.bg - x).amax(-1) > 34) & (dist > 11.0)
        center = mask @ self.xy / mask.sum(1, keepdim=True).clamp_min(1.0)
        mask *= ((self.xy[None] - center[:, None]) ** 2).sum(2) < 19**2
        area = mask.sum(1, keepdim=True).clamp_min(1.0)
        center = mask @ self.xy / area
        dx, dy = ((self.xy[None] - center[:, None]) / 12.0).unbind(-1)
        r, i = dx.square() - dy.square(), 2 * dx * dy

        def angle(a, b):
            return torch.atan2((mask * b).sum(-1), (mask * a).sum(-1))

        a2 = angle(r, i)
        a3 = angle(r * dx - i * dy, i * dx + r * dy)
        anchor = a3 - a2
        phase = a3 / 3
        period = 2 * np.pi / 3
        angle = phase + period * ((anchor - phase) / period).round()
        return torch.cat(
            [agent, center, angle.cos()[:, None], angle.sin()[:, None], area, motor.sum(1, keepdim=True)], 1
        )


def build():
    POLAR.mkdir(exist_ok=True, parents=True)
    info = read(DATA / "index.json")
    spec = read(DATA / "motor_color.json")
    assert spec["split"] == file_digest(DATA / "index.json")
    assert read(CACHE / "progress.json") == dict(processed=len(info["splits"]["train"]), split=spec["split"])
    encoder = Harmonics(spec, "cuda")
    images = np.load(CACHE / "rgb.npy", "r")
    actions = np.load(CACHE / "actions.npy", "r")
    n = sum(info["lengths"])
    assert n == len(images) == len(actions)
    source = dict(
        encoder=file_digest(Path(__file__)),
        split=spec["split"],
        motor=file_digest(DATA / "motor_color.json"),
        frames=n,
    )
    cfg = POLAR / "moments.json"
    if cfg.exists():
        old = read(cfg)
        assert source == old["spec"] and file_digest(STATES) == old["sha256"]
        return
    output = []
    for j in range(0, n, 512):
        x = torch.from_numpy(images[j : j + 512].copy()).cuda()
        output.append(encoder(x).cpu().numpy())
        if j % 65536 == 0:
            print("moments", j, flush=True)
    z = np.concatenate(output)
    ok = np.ones(len(z) - 1, bool)
    ok[np.cumsum(info["lengths"])[:-1] - 1] = False
    dot = (z[1:, 4:6] * z[:-1, 4:6]).sum(1)
    q = np.array([0, 0.005, 0.05, 0.5, 0.95, 0.995, 1])
    print(
        "step quantiles",
        np.round(
            np.quantile(
                np.stack(
                    [
                        np.linalg.norm(np.diff(z[:, :2], axis=0), axis=1),
                        np.linalg.norm(np.diff(z[:, 2:4], axis=0), axis=1),
                        np.arccos(np.clip(dot, -1.0, 1.0)),
                    ],
                    1,
                )[ok],
                q,
                axis=0,
            ),
            3,
        ),
    )
    print("mask mass", np.round(np.quantile(z[:, 6:], q, axis=0), 2))
    np.savez(STATES, z=z, actions=actions, lengths=np.array(info["lengths"]))
    save_json(cfg, dict(spec=source, sha256=file_digest(STATES)))


if __name__ == "__main__":
    build()
