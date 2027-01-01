"""Test whether a future RGB goal can orient a new command.

The only action reference is the most recent observed command. Differentiate
a shared two-block prediction, keeping the command constant inside each block.
Subtract the gradient for holding the current image fixed to separate the
contribution of the visual request from a common bias toward low motion.
"""

import torch

STEP = 0.05


def normalize(delta, mask):
    delta = delta * mask
    rms = (delta.square().sum(-1) / mask.sum(-1).clamp_min(1.0)).sqrt()
    return delta / rms.clamp_min(1.0e-8)[..., None]


def aim(net, z, vel, desired, other, last, mask):
    assert z.shape == vel.shape == desired.shape == other.shape
    assert last.shape == mask.shape == (len(z), 8)
    # Both commands correspond to the same proposed value. Replicate the
    # current observation only to separate the three objective gradients.
    n = len(z)
    now = z.repeat(3, 1, 1)
    velocity = vel.repeat(3, 1, 1)
    goal = torch.cat([desired, other, z], 0)
    active = mask.repeat(3, 1)
    with torch.enable_grad():
        a = last.repeat(3, 1).detach().clone().requires_grad_(True)
        command = a[:, None].expand(-1, 4, -1)
        y = net(now, velocity, command, active)
        q = net(y, y - now, command, active)
        loss = (goal - q).square().mean((-2, -1)) + 0.25 * (goal - y).square().mean((-2, -1))
        slope = -torch.autograd.grad(loss.sum(), a)[0].reshape(3, n, 8)
    delta = torch.stack([slope[0] - slope[2], slope[1] - slope[2], slope[0], slope[2]], 1)
    return normalize(delta, mask[:, None])
