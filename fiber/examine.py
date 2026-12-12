"""Score a diverse subset of proposed push paths using an independent contact model."""

import torch

from .contact import load_contact
from .evaluate import sha
from .population import PopulationPolicy
from .push import frame_loss


class VerifiedPush(PopulationPolicy):
    def __init__(self, path, contact, blend=0.65, noise=0.5, direct=False, **kw):
        super().__init__(path, **kw)
        self.verifier = load_contact(contact, self.device)
        self.blend = blend
        self.noise = noise
        self.direct = direct
        self.meta.update(
            model="VerifiedPush", contact=sha(contact), blend=blend, noise=noise, direct=direct
        )
        self.meta["parameters"] += sum(t.numel() for t in self.verifier.parameters())

    def cost(self, z, g, hist, a, h):
        if not self.direct:
            return super().cost(z, g, hist, a, h)
        return self.review(z, g, hist, a)

    def review(self, z, g, hist, plans):
        b, n = plans.shape[:2]
        y = self.verifier.rollout(
            z[:, None].expand(-1, n, -1), hist[:, None].expand(-1, n, -1, -1), plans
        )
        pos, ang = frame_loss(y, g[:, None])
        return pos + 650 * ang + (y[..., :2] - g[:, None, :2]).square().sum(-1)

    def rerank(self, z, g, hist, h, plans, cost, step):
        b, n = cost.shape
        m = min(self.rank, n)
        # Very good plans recur in the elite list. Prefer distinct paths on equal costs.
        values, index = cost.sort(1)
        copy = torch.zeros_like(values)
        copy[:, 1:] = ((values[:, 1:] - values[:, :-1]).abs() < 0.0001).to(values.dtype)
        idx = index.gather(1, (values + copy * 10000.0).topk(m, largest=False).indices)
        u = plans.gather(1, idx[:, :, None, None].expand(-1, -1, h, 2))
        original = cost.gather(1, idx)
        movement = self.review(z, g, hist, u)
        # Keep the same degree of motion regularization for both models.
        effort = u.square().sum((-1, -2)) + 6 * torch.relu(u.abs() - 0.56).square().sum((-1, -2))
        score = (1.0 - self.blend) * original + self.blend * (movement + self.rate * effort)
        if self.noise:
            spread = torch.tensor(
                [
                    [1, 0],
                    [-1, 0],
                    [0, 1],
                    [0, -1],
                    [0.7, 0.7],
                    [-0.7, -0.7],
                    [0.7, -0.7],
                    [-0.7, 0.7],
                ],
                device=z.device,
            )
            count = len(spread)
            no_hist = (hist[:, -1].abs().sum(1) == 0).float()
            perturb = 0.4 + 1.1 * no_hist
            zp = z[:, None].repeat(1, count, 1)
            zp[:, :, :2] += perturb[:, None, None] * spread
            # Subpixel camera uncertainty in block center and orientation.
            zp[:, :, 2:4] -= 0.13 * spread.flip(1)
            theta = torch.atan2(z[:, 5], z[:, 4])[:, None] + 0.007 * (
                spread[:, 0] - 0.45 * spread[:, 1]
            )
            zp[:, :, 4] = theta.cos()
            zp[:, :, 5] = theta.sin()

            def expand(x):
                return x[:, None].expand(-1, count, *x.shape[1:]).flatten(0, 1)

            risk = self.review(zp.flatten(0, 1), expand(g), expand(hist), expand(u)).view(
                b, count, m
            )
            score = score + self.noise * risk.clamp(max=360.0).mean(1)
        best = score.argmin(1)
        return u[torch.arange(len(z), device=z.device), best]
