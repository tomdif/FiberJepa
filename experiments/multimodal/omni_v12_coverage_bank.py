"""Select diverse command sequences before running any world-model forecasts.

The frozen action encoder is the same one used by the shared dynamics model.
No observation labels or simulator responses are used to select proposals.
"""

from unittest.mock import patch

import torch

from . import omni_v12_speed_bank as speed

base = speed.base
EXTRA = 8
KINDS = ["open", "integral", "raw", "latent"]
PROTECT = (0, 1, 18)


def coordinates(paths, kind, encoder=None, mask=None):
    # Every axis outside the mask has already been zeroed.
    assert paths.shape == (40, 4, 4, 8)
    with torch.autocast(device_type=paths.device.type, enabled=False):
        u = paths.float().flatten(1, 2)
        if kind == "latent":
            assert mask is not None and encoder is not None
            code = encoder(paths.float().flatten(0, 1), mask.float().view(1, 8).expand(len(paths) * 4, -1))
            return code.flatten(1).reshape(len(paths), -1)
        if kind == "integral":
            u = u.cumsum(1)
        else:
            assert kind == "raw"
        return u.flatten(1)


def thin(features):
    # Eliminate a member of the closest feasible pair, preferring to keep
    # earlier samples on ties. Always keep the two anchors and brake.
    n = len(features)
    assert n == 40 and features.ndim == 2
    idx = torch.arange(n, device=features.device)
    fixed = (idx[:, None] == idx.new_tensor(PROTECT)).any(1)
    allowed = (idx[:, None] < idx) & ~(fixed[:, None] & fixed)
    with torch.autocast(device_type=features.device.type, enabled=False):
        d = torch.cdist(features.float(), features.float(), compute_mode="donot_use_mm_for_euclid_dist")
        d = d.masked_fill(~allowed, torch.inf)
        gone = torch.zeros_like(fixed)
        for _ in range(EXTRA):
            # Opposite perturbations can have the same distance up to summation order.
            near = d <= d.min() * (1 + 1.0e-5)
            k = near.flatten().long().argmax()
            i = k // n
            j = k % n
            drop = torch.where((fixed & (idx == j)).any(), i, j)
            v = idx == drop
            gone = gone | v
            d = d.masked_fill(v[:, None] | v, torch.inf)
        return (idx + n * gone.long()).argsort()[: base.WIDTH]


def select(pool, samples, last, mask, noise, kind, encoder=None):
    u, tails = pool(samples, last, mask, noise)
    initial = torch.cat((u[:, None], tails), 1)
    if kind == "open":
        return initial, torch.arange(base.WIDTH, device=u.device)
    paths = torch.cat([initial, speed.bank("tempo", initial)], 0)
    selected = thin(coordinates(paths, kind, encoder, mask))
    return paths.index_select(0, selected), selected


class Planner(base.Planner):
    @torch.inference_mode()
    def plan(self, x, g, axes):
        assert self.kind in KINDS
        pool = base.pool
        chosen = []
        kind = self.kind
        try:
            self.kind = "open"

            def produce(*args):
                paths, selected = select(pool, *args, kind, self.net.world.encode_action_block)
                chosen.append(selected)
                return paths[:, 0].contiguous(), paths[:, 1:].contiguous()

            with patch.object(base, "pool", produce):
                action = super().plan(x, g, axes)
        finally:
            self.kind = kind
        assert len(chosen) == 1
        self.events[-1]["kept"] = chosen[0].tolist()
        return action
