"""Read the commanded path directly using the inverse cosine expansion.

The profile estimate covers the first four commands of a 24-command
trajectory. The fixed scale follows the most frequent training horizon.
Neither the archive trajectory length nor the simulator enters inference.
"""

import torch

from . import omni_v12_chord_direct as source

reference = source.reference
covariance = source.covariance
policy = source.policy
base = source.base
FITS = source.FITS
SEED = source.SEED
PREFIX = source.PREFIX
WIDTH = source.WIDTH
LENGTH = source.LENGTH
KINDS = ["direct", "chord", "profile", "mean", "boost"]


def load():
    fits, digests = source.load()
    return {"chord": fits["chord"]}, {"chord": digests["chord"]}


def command(coeff, mask, kind):
    assert coeff.shape == (len(mask), 4, 8) and mask.shape[1] == 8
    with torch.amp.autocast("cuda", enabled=False):
        if kind == "mean":
            u = coeff[:, :1].float().expand(-1, 4, -1)
        else:
            assert kind in ("profile", "boost")
            i = torch.arange(4, device=coeff.device, dtype=torch.float)
            weights = torch.cos(torch.pi * (i + 0.5)[:, None] * i[None] / 24) * (1.0 + (i > 0).float())
            u = weights @ coeff.float()
            if kind == "boost":
                rms = ((u.square() * mask[:, None]).mean(1).sum(-1) / mask.sum(-1).clamp_min(1.0)).sqrt()
                # Diagnostic for an underestimated action magnitude.
                gain = (0.35 / rms.clamp_min(0.001)).clamp(1.0, 4.0)
                u = u * gain[:, None, None]
        return u.clamp(-1.0, 1.0) * mask[:, None]


class Planner(source.Planner):
    def __init__(self, net, ssl, kind, heads):
        super().__init__(net, ssl, kind if kind in ("direct", "chord") else "chord", heads)
        assert kind in KINDS
        self.kind = kind

    @torch.inference_mode()
    def plan(self, x, g, axes):
        if self.kind in ("direct", "chord"):
            return super().plan(x, g, axes)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z = self.image(x)
            if not self.steps:
                self.g = self.image(g)
            mask = z.new_zeros(1, 8)
            mask[:, :axes] = 1.0
            coeff = self.head.path(z, self.g, mask)
            u = command(coeff, mask, self.kind)
        self.events.append(dict(t=self.steps, history=False, moments=coeff[0].tolist()))
        self.steps += 4
        return u[:, :, :axes].contiguous().cpu().numpy()
