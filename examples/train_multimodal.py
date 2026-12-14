"""Train from scratch on pixels, tones and opposed pulses. No downloads or external data."""

from __future__ import annotations

import argparse
import math

import torch

from fiber.multimodal import Config, FiberJEPA, Signal, SpeechFeatures, encode_text
from fiber.multimodal.training.mixed import Example, Target, backward_mixed, mixed_loss

WORDS = ("left", "right")


def batch(n, g, mel):
    """Two unrelated synthetic rules share one network, with no problem ID."""
    if n < 2 or n % 2:
        raise ValueError("Supply a positive even number of examples per input")
    side = torch.arange(n) % 2
    sign = side.float() * 2 - 1
    labels = encode_text(WORDS)
    # A bright patch on one side of a camera. Its height and brightness vary.
    images = torch.randint(0, 30, (n, 64, 64, 3), generator=g, dtype=torch.uint8)
    for i in range(n):
        y = int(torch.randint(0, 48, (), generator=g))
        x = int(torch.randint(1, 15, (), generator=g)) + 32 * int(side[i])
        images[i, y : y + 16, x : x + 16] = int(torch.randint(170, 256, (), generator=g))
    # Two acoustic bands encode the same two words. These are tones, not speech.
    t = torch.arange(16000) / 16000
    frequency = 270 + side * 1100 + 35 * torch.rand(n, generator=g)
    sound = mel(0.45 * torch.sin(2 * math.pi * frequency[:, None] * t))
    rows = []
    for k, values in [("rgb", images), ("audio", sound)]:
        for i, j in enumerate(side.tolist()):
            target = Target("text", 0, Signal.now(labels[j : j + 1]), WORDS[j])
            rows.append(Example({k: Signal.now(values[i : i + 1])}, [target]))
    # A latch remembers the direction of the first pulse. Both plans sum to zero.
    for s in sign.tolist():
        plan = torch.tensor([[[s], [-s]]])
        value = Target("state", 2, Signal.now(torch.tensor([[s]])), int(s))
        rows.append(Example({"state": Signal.now(torch.zeros(1, 1))}, [value], plan))
    return rows


@torch.no_grad()
def evaluate(model, rows):
    n = len(rows) // 3
    keys = model.target({"text": Signal.now(encode_text(WORDS))})
    labels = torch.arange(n) % 2
    scores = {}
    for offset, sensor in enumerate(("rgb", "audio")):
        data = rows[offset * n : (offset + 1) * n]
        inputs = torch.cat([row.history[sensor].values for row in data])
        result = model({sensor: Signal(inputs)}, [("text", 0)])
        pred = (result.latent[:, 0] @ keys.T).argmax(-1)
        scores[sensor + "_word_accuracy"] = float((pred == labels).float().mean())
    plan = torch.cat([row.plan for row in rows[-n:]])
    for omit, key in [(False, "latch_mae"), (True, "mean_only_mae")]:
        result = model(
            {"state": Signal.now(torch.zeros(n, 1))}, [("state", 2)], plan, aggregate_only=omit
        )
        scores[key] = float((result.values[:, 0, 0] - plan[:, 0, 0]).abs().mean())
    return {k: round(v, 4) for k, v in scores.items()}


def main(steps, microbatch):
    torch.manual_seed(153)
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(855)
    net = FiberJEPA(Config(width=48, heads=3, depth=1, slots=4, latent=32, decoder_depth=1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    mel = SpeechFeatures()
    fixed = batch(64, torch.Generator().manual_seed(9405), mel)
    print("Synthetic examples before training", evaluate(net.eval(), fixed), flush=True)
    net.train()
    for step in range(steps):
        rows = batch(6, g, mel)
        opt.zero_grad(set_to_none=True)
        if microbatch:
            record = backward_mixed(net, rows, microbatch=microbatch, tile=4)
        else:
            record = mixed_loss(net, rows)
            record.loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if (step + 1) % 20 == 0 or step + 1 == steps:
            print("step", step + 1, "train loss", round(record.loss.detach().item(), 5), flush=True)
    print("Synthetic examples after training", evaluate(net.eval(), fixed))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--microbatch", type=int, default=0)
    a = p.parse_args()
    if a.steps < 1 or a.microbatch < 0:
        p.error("Positive step count and nonnegative microbatch required")
    main(a.steps, a.microbatch)
