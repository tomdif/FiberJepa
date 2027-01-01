"""Separate timing and proposal count, keeping all other costs fixed."""

from unittest.mock import patch

import torch

from . import omni_v12_inverse_span as bridge

base = bridge.base
EXTRA = 8
KINDS = ["open", "replace", "tempo", "shuffled", "amplitude"]


def bank(kind, commands):
    assert kind in KINDS[1:] and commands[0].shape == (4, 4, 8)
    paths = bridge.timing(commands)
    if kind == "shuffled":
        # Reverse playback, preserving distributions, energy and total variation.
        return paths.flip((1, 2))
    if kind == "amplitude":
        scale = commands.new_tensor([0.25, 0.5, 0.75, 1.25, 1.5, 1.75, 2.0, 2.5])
        return (scale[:, None, None, None] * commands[:1]).clamp(-1, 1)
    return paths


def replace(pool, samples, last, mask, noise):
    u, tails = pool(samples, last, mask, noise)
    paths = bank("replace", samples[:1, :4] * mask)
    return (torch.cat([u[:16], paths[:, 0], u[24:]], 0), torch.cat([tails[:16], paths[:, 1:], tails[24:]], 0))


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
        pool = base.pool

        def select(*args):
            return replace(pool, *args) if self.kind == "replace" else pool(*args)

        def capture(z, goal, pred, unc, cmds):
            item = original(z, goal, pred, unc, cmds)
            record.update(pred=pred, cost=item, commands=cmds)
            return item

        with (
            torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda),
            patch.object(base, "score", capture),
            patch.object(base, "pool", select),
        ):
            cmd, event = base.predict(self.net, z, self.g, vel, mask, self.last, 50 - self.steps, "open")
        event["values"] = record["cost"].tolist()
        if self.kind in KINDS[2:]:
            paths = bank(self.kind, record["commands"])
            value = bridge.evaluate(self.net, z, self.g, vel, mask, paths)[0]
            alternate = int(value.argmin())
            take = bool(value[alternate] < record["cost"][event["pick"]])
            same = bool(torch.equal(cmd, paths[alternate, 0]))
            event.update(offer=value.tolist(), use=take, same=same, index=alternate)
            if take:
                cmd = paths[alternate, 0]
        self.previous = z
        self.last = cmd[None].float()
        self.steps += 4
        self.events.append(event)
        return self.last[:, :, :axes].contiguous().cpu().numpy()
