"""Retain curved point targets after actuator saturation."""

import numpy as np
import torch

from fiber.anchor import operators


def prepare(search):
    op = operators(search.m.kernel[:3].cpu().numpy(), search.h)[0]
    op = torch.as_tensor(op, dtype=torch.float32, device=search.device)
    search.ctrl = op[4:]
    search.carry = op[[2, 3, 0, 1]]
    # Each entry maps an error at one waypoint back to a minimum-norm
    # correction to the entire action prefix that could have caused it.
    forward = search.ctrl.reshape(-1, search.h, 2).permute(1, 0, 2)
    search.links = forward
    search.back = torch.as_tensor(
        np.linalg.pinv(forward.double().cpu().numpy()), device=op.device, dtype=op.dtype
    )


def align(search, x, points):
    h = x[:, None, 6:10].expand(-1, points.shape[1], -1)
    desired = (points - x[:, None, None, :2]).flatten(-2)
    a = torch.cat([desired, h], -1) @ search.affine
    origin = h @ search.carry
    if "bind" in search.arm:
        # Hold the last available free-space endpoint fixed as far as
        # the command limits permit. Project the bound and plane in turn.
        chosen = (search.times == search.left.clamp(1.0, search.h)).float()
        link = (chosen[:, None, None] * search.links).sum(0)
        right = (chosen[:, None, None] * search.back).sum(0)
        aim = ((desired - origin).unflatten(-1, (search.h, 2)) * chosen[:, None]).sum(-2)
        a = a.clamp(-1.0, 1.0)
        for _ in range(4):
            a = (a + (aim - a @ link) @ right).clamp(-1.0, 1.0)
        return a.unflatten(-1, (search.h, 2))
    if "pathfit" in search.arm:
        # Use the projection for each waypoint. Average the corrections
        # over overlapping prefixes. Favor corrections early in the path.
        ctrl = search.ctrl
        back = search.back.reshape(-1, search.h * 2)
        a = a.clamp(-1.0, 1.0)
        for _ in range(6):
            a = (a + 0.16 * (desired - origin - a @ ctrl) @ back).clamp(-1.0, 1.0)
        return a.unflatten(-1, (search.h, 2))
    raise ValueError(search.arm)
