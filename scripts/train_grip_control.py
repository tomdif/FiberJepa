"""Matched training control for GripJEPA. Keep all state labels and samplers fixed."""

import argparse
from unittest.mock import patch

import torch
from torch.nn import functional as F

from fiber.multi import grip


class StateOnly(grip.GripJEPA):
    def loss(self, x, a):
        # Original routine with only the coefficient of the last term set to zero.
        z = x[:, 0]
        losses = []
        for i in range(a.shape[1]):
            z, r = self.step(z, a[:, i])
            y = x[:, i + 1]
            dist = F.smooth_l1_loss(
                (z - y) / self.step_scale, torch.zeros_like(y), beta=0.3, reduction="none"
            )
            code = F.smooth_l1_loss(r, self.code(y), beta=0.12)
            pose = dist[:, 12:17].mean()
            cube = dist[:, 19:22].mean()
            finger = dist[:, 17:19].mean()
            other = dist.mean()
            losses.append(torch.stack([pose, cube, finger, other, code]))
        comp = torch.stack(losses).mean(0)
        return comp @ x.new_tensor([0.9, 0.45, 0.25, 0.60, 0.0]), comp.detach()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    seed = parser.parse_args().seed
    dest = f"models/state_grip_{seed}.pt"
    print("same state supervision without latent matching", seed, flush=True)
    with patch.object(grip, "GripJEPA", StateOnly):
        grip.train(seed=seed, save=dest)
    reference = grip.load(f"models/grip_{seed}.pt")
    replica = grip.load(dest)
    for key in ("kernel", "mean", "scale", "step_scale"):
        err = (getattr(reference, key) - getattr(replica, key)).abs().max()
        print(key, err.item(), flush=True)
        assert float(err) < 1.0e-5
