"""Test speed changes either immediately or after an unchanged short episode."""

from unittest.mock import patch

import torch

from . import omni_v12_inverse_span as bridge

base = bridge.base
KINDS = ["open", "tempo", "reserve", "dominant"]
EXTRA = 8


def choose(kind, steps, original, candidates, viable):
    assert kind in KINDS[1:] and candidates.shape == viable.shape == (8,) and steps % 4 == 0
    allowed = viable if kind == "dominant" else torch.ones_like(viable)
    filtered = torch.where(allowed, candidates, torch.inf)
    index = int(filtered.argmin())
    enabled = kind == "tempo" or steps >= 28
    return index, bool(enabled and filtered[index] < original)


def dominance(z, g, base, extra):
    w = (z - g).square().mean(-1)
    w = 0.20 + 0.80 * w / w.mean().clamp_min(1.0e-5)

    def cost(p):
        return ((p - g).square().mean(-1) * w).mean(-1)

    return (cost(extra) <= cost(base)).all(-1)


class Planner(base.Planner):
    @torch.inference_mode()
    def plan(self, x, g, axes):
        assert self.kind in KINDS and len(x) == len(g) == 1
        z = self.encode(x)
        if not self.steps:
            self.g = self.encode(g)
            self.previous = z
            self.last = z.new_zeros(1, 4, 8)
        vel = z - self.previous
        mask = z.new_zeros(1, 8)
        mask[:, :axes] = 1
        record = {}
        original = base.score

        def capture(z, goal, pred, unc, cmds):
            item = original(z, goal, pred, unc, cmds)
            record.update(pred=pred, cost=item, commands=cmds)
            return item

        with (
            torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda),
            patch.object(base, "score", capture),
        ):
            cmd, event = base.predict(self.net, z, self.g, vel, mask, self.last, 50 - self.steps, "open")
        if self.kind != "open":
            bank = bridge.timing(record["commands"])
            value, paths, _ = bridge.evaluate(self.net, z, self.g, vel, mask, bank)
            pick = event["pick"]
            viable = dominance(z, self.g, record["pred"][pick], paths)
            alternate, take = choose(self.kind, self.steps, record["cost"][pick], value, viable)
            same = bool(torch.equal(cmd, bank[alternate, 0]))
            event.update(offer=value.tolist(), use=take, same=same, index=alternate, viable=viable.tolist())
            if take:
                cmd = bank[alternate, 0]
        self.previous = z
        self.last = cmd[None].float()
        self.steps += 4
        self.events.append(event)
        return self.last[:, :, :axes].contiguous().cpu().numpy()
