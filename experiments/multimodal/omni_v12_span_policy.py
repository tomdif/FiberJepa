"""Replan with eight extra trajectories from a fixed visual Jacobian estimate."""

from unittest.mock import patch

import torch

from . import omni_v12_inverse_span as bridge

base = bridge.base
KINDS = ["open", *bridge.KINDS]
EXTRA = 8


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
            choices, v, k = bridge.expand(z, self.g, record["pred"], record["commands"], record["cost"])
            bank = choices[self.kind]
            value = bridge.evaluate(self.net, z, self.g, vel, mask, bank)[0]
            alternate = int(value.argmin())
            take = bool(value[alternate] < record["cost"][event["pick"]])
            same = bool(torch.equal(cmd, bank[alternate, 0]))
            event.update(
                offer=value.tolist(),
                use=take,
                same=same,
                index=alternate,
                norm=v.norm(dim=1).tolist(),
                roots=k.tolist(),
            )
            if take:
                cmd = bank[alternate, 0]
        self.previous = z
        self.last = cmd[None].float()
        self.steps += 4
        self.events.append(event)
        return self.last[:, :, :axes].contiguous().cpu().numpy()
