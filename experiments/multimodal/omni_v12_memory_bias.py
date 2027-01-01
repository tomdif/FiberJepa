"""Local correction for previously overconfident moves.

A location can be worth revisiting. Penalize repeating a similar attempted
command from a similar observation when actual progress fell short. Compare
with an adaptation of Episodic Kernel Repulsion (arXiv 2611.22470, equations
4-12) in this fixed-width, single-episode planner on the same late suffix.
"""

import torch

from . import omni_v12_recourse as baseline

MODES = ["plain", "errors", "permuted", "repel"]
PREFIX = 28


def distance(x, y):
    # Pairwise root mean squared distance. Avoid the large U x V x D tensor.
    x = x.flatten(1).float()
    y = y.flatten(1).float()
    with torch.amp.autocast("cuda", enabled=False):
        return torch.cdist(x, y, p=2, compute_mode="use_mm_for_euclid_dist") / x.shape[1] ** 0.5


class History:
    def __init__(self):
        self.visited = []
        self.spacing = []
        self.starts = []
        self.controls = []
        self.forecasts = []
        self.excess = []
        self.goals = []

    def observe(self, z, g):
        z = z[0]
        g = g[0]
        if self.visited:
            near = distance(z[None], torch.stack(self.visited)).min()
            self.spacing.append(near)
            scale = torch.stack(self.spacing[-8:]).median().clamp_min(0.0001)
            if near > 0.5 * scale:
                self.visited.append(z)
        else:
            self.visited.append(z)
        self.goals.append((z - g).square().mean())
        if self.starts:
            # Score an executed block in the metric defined before taking it.
            initial = self.starts[-1]
            prior = (initial - g).square().mean(-1)
            w = 0.2 + 0.8 * prior / prior.mean().clamp_min(1e-5)

            def err(x):
                return ((x - g).square().mean(-1) * w).mean()

            cost = err(initial).clamp_min(1e-5)
            actual = err(z)
            predicted = err(self.forecasts[-1])
            surprise = ((actual - predicted) / cost).clamp(0, 1)
            failed = ((actual / cost - 0.9) * 10.0).clamp(0, 1)
            self.excess.append(surprise * failed)

    def record(self, z, cmd, pred):
        self.starts.append(z[0].clone())
        self.controls.append(cmd.clone())
        self.forecasts.append(pred.clone())

    def adjust(self, z, candidates, pred, cost, mode):
        if mode == "plain" or not self.excess:
            return cost
        if mode == "repel":
            # Single trajectory spacing window 8, gate half median, top 3,
            # endpoint bandwidth multiplier 1, strength 1.5. Late only.
            r = distance(pred[:, -1], torch.stack(self.visited))
            h = r.amin(1).median().clamp_min(0.0001)
            near = r.topk(min(3, len(self.visited)), largest=False).values
            score = torch.exp(-0.5 * (near / h).square()).mean(1)
            return cost + 1.5 * cost.mean() * score
        assert mode in ("errors", "permuted")
        # Local visual and command agreement. Control breaks the association
        # between the remembered command and its actual overprediction.
        if not bool(self.goals[-1] >= 0.95 * torch.stack(self.goals[-4:-1]).min()):
            return cost
        dist = distance(z, torch.stack(self.starts)).flatten()
        sim = distance(candidates, torch.stack(self.controls))
        scale = dist.median().clamp_min(0.0001)
        weights = torch.exp(-0.5 * (dist / scale).square() - 0.5 * (sim / 0.13).square())
        err = torch.stack(self.excess)
        if mode == "permuted":
            err = err.roll(len(err) // 2)
        bias = (weights * err).amax(1).clamp_max(0.12)
        amended = cost + cost.mean() * bias
        return amended.masked_fill(cost > 1.08 * cost.min(), torch.inf)


def decide(net, z, g, vel, mask, last, at, hist, mode):
    h = max(2, min(6, (50 - at + 3) // 4))
    n = baseline.WIDTH
    hist.observe(z, g)
    ctx = net.flow.encode_context(z, g, vel, mask, z.new_full((1,), h / 8), last)
    samples = net.flow.sample(ctx, mask, k=16, steps=8)[0].float()
    u, tails = baseline.pool(samples, last[0], mask[0], torch.randn(4, 2, 8, device=z.device) * 0.85)
    cmds = torch.cat([u[:, None], tails], 1)

    def expand(x):
        return x.expand(n, *x.shape[1:])

    pred, a, b = net.world.rollout_twin(expand(z), expand(vel), cmds, expand(mask))
    unc = (a - b).float().square().mean((1, 2, 3))
    cost = baseline.score(z, g, pred.float(), unc, cmds)
    old = int(cost.argmin())
    new = hist.adjust(z, u, pred, cost, mode) if at >= PREFIX else cost
    pick = int(new.argmin())
    hist.record(z, u[pick], pred[pick, 0])
    event = dict(
        step=at,
        plain=old,
        pick=pick,
        cost=cost[[old, pick]].tolist(),
        amended=new[[old, pick]].tolist(),
        memory=len(hist.visited),
        positive=sum(v > 0 for v in [float(r) for r in hist.excess]),
    )
    return u[pick], event


class Planner(baseline.Planner):
    def __init__(self, net, ssl, mode):
        assert mode in MODES
        super().__init__(net, ssl, mode)
        self.history = History()

    @torch.inference_mode()
    def plan(self, x, g, axes):
        assert len(x) == len(g) == 1
        z = self.encode(x)
        if self.steps == 0:
            self.g = self.encode(g)
            self.last = z.new_zeros(1, 4, 8)
            self.previous = z
        mask = z.new_zeros(1, 8)
        mask[:, :axes] = 1
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
            cmd, evt = decide(
                self.net, z, self.g, z - self.previous, mask, self.last, self.steps, self.history, self.kind
            )
        self.previous = z
        self.last = cmd[None].float()
        self.steps += 4
        self.events.append(evt)
        return self.last[:, :, :axes].contiguous().cpu().numpy()
