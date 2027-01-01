"""Reserve a late proposal change for a reproducible stall in observed progress.

The decision reads no outcomes. It compares actual progress to the last
three forecasts made for the executed commands in the frozen latent space.
"""

from unittest.mock import patch

import torch

from . import omni_v12_coverage_bank as bank

base = bank.base
PREFIX = 28
WINDOW = 3
KINDS = ["open", "delayed", "guarded"]
EXTRA = bank.EXTRA
speed = bank.speed


def select(distances, forecasts):
    assert len(distances) == PREFIX // 4 + 1 and len(forecasts) == PREFIX // 4
    # A new best observation in the last three decisions vetoes recovery.
    plateau = min(distances[-WINDOW:]) >= min(distances[:-WINDOW])
    misses = [a - b for a, b in zip(distances[-WINDOW:], forecasts[-WINDOW:])]
    optimistic = sum(x > 0 for x in misses) > WINDOW // 2
    return bool(plateau and optimistic)


def mse(z, g):
    return float((z.float() - g.float()).square().mean())


class Planner(bank.Planner):
    def __init__(self, net, ssl, kind):
        assert kind in KINDS
        super().__init__(net, ssl, "open")
        self.policy = kind
        self.distances = []
        self.forecasts = []
        self.switch = None

    @torch.inference_mode()
    def plan(self, x, g, axes):
        encode = self.encode
        score = base.score
        predictions = []
        encoded = []

        def read(image):
            z = encode(image)
            encoded.append(z)
            if self.steps == PREFIX and len(encoded) == 1:
                self.switch = select(self.distances + [mse(z, self.g)], self.forecasts)
            return z

        def observe(z, target, pred, unc, cmds):
            values = score(z, target, pred, unc, cmds)
            winner = values.argmin()
            predictions.append((mse(z, target), mse(pred[winner, 0], target)))
            return values

        if self.steps >= PREFIX:
            assert self.switch is not None or self.steps == PREFIX
            if self.steps == PREFIX:
                # Use the encoded frame exactly once.
                read(x)

                def reuse(_):
                    return encoded[0]

                read = reuse
            if self.policy == "delayed" or (self.policy == "guarded" and self.switch):
                self.kind = "integral"
        with patch.object(self, "encode", read), patch.object(base, "score", observe):
            result = super().plan(x, g, axes)
        assert len(predictions) == 1 and len(encoded) == 1 + int(self.steps == 4)
        actual, forecast = predictions[0]
        self.distances.append(actual)
        self.forecasts.append(forecast)
        self.events[-1].update(
            actual=actual, forecast=forecast, guard=self.switch, changed=self.kind == "integral"
        )
        return result
