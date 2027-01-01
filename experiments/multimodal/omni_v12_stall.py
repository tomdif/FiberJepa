"""Consider learned shorter moves only after a lack of visual progress.

The same condition and margin apply to every image, goal and control basis.
Both heads of the original world must support changing the move under both
continuing the original plan and stopping after the current block.
"""

import torch

from . import omni_v12_shortcut_direct as study

policy = study.policy
training = study.training
parent = study.parent
base = study.base
SEED = study.SEED
load = study.load
KINDS = ["direct", "short", "polished"]
PREFIX = 28
WIDTH = 4
LENGTH = 2


def stalled(history):
    if len(history) < 3:
        return False
    return min(history[-2:]) >= 0.98 * min(history[:-2])


def scores(q, z, goal):
    diff = (z - goal).square().mean(-1)
    w = 0.2 + 0.8 * diff / diff.mean().clamp_min(1.0e-5)
    err = ((q - goal[:, None]).square().mean(-1) * w).mean(-1)
    return err.reshape(2, 2, 2)


def choose(cost):
    # [head, continuation, command, time]
    assert cost.shape == (2, 2, 2, 2)
    avg = cost.mean(-1)
    return bool(
        (avg[:, :, 1] < 0.98 * avg[:, :, 0]).all() and (cost[:, :, 1, 0] <= 1.02 * cost[:, :, 0, 0]).all()
    )


class Planner(base.Planner):
    def __init__(self, net, ssl, kind, heads):
        super().__init__(net, ssl, kind)
        self.heads = heads
        self.history = []

    @torch.inference_mode()
    def plan(self, x, g, axes):
        assert len(x) == len(g) == 1 and self.kind in KINDS
        z = self.encode(x)
        if self.steps == 0:
            self.previous = z
            self.g = self.encode(g)
            self.last = z.new_zeros(1, 4, 8)
        mask = z.new_zeros(1, 8)
        mask[:, :axes] = 1
        v = z - self.previous
        h = max(2, min(6, (53 - self.steps) // 4))
        flow = self.net.flow
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            context = flow.encode_context(z, self.g, v, mask, z.new_full((1,), h / 8), self.last)
            plan = flow.sample(context, mask, k=2, steps=8)[:, 0].float()
        cmd = plan[:, 0]
        current = float((z - self.g).square().mean())
        self.history.append(current)
        evt = dict(distance=current, base=cmd[0, :, :axes].tolist(), use=False)
        if self.kind != "direct" and self.steps >= PREFIX and stalled(self.history):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                bank = policy.prior.library(flow, z, self.g, v, self.last, mask)
            features = policy.prior.summary(z, self.g, v, bank, self.last)
            x, options = policy.assemble(
                features, bank, policy.describe(self.previous, z, self.g), "transport"
            )
            candidate, _, _ = self.heads[self.kind](x, options, mask)
            roots = torch.cat([cmd, candidate]).repeat(2, 1, 1)
            tails = torch.cat([plan[:, 1].expand(2, -1, -1), torch.zeros_like(roots[:2])])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, a, b = self.net.world.rollout_twin(
                    z.expand(4, -1, -1),
                    v.expand(4, -1, -1),
                    torch.stack([roots, tails], 1),
                    mask.expand(4, -1),
                )
            cost = torch.stack([scores(p, z, self.g) for p in (a, b)])
            accepted = choose(cost)
            evt.update(cost=cost.tolist(), candidate=candidate[0, :, :axes].tolist(), use=accepted)
            if accepted:
                cmd = candidate
        self.previous = z
        self.last = cmd
        self.steps += 4
        self.events.append(evt)
        return cmd[:, :, :axes].contiguous().cpu().numpy()
