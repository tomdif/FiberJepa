"""Learn to predict the scene while keeping the recordings distinguishable.

A single encoder and predictor process every modality and every forecast.
Attenuation only changes backpropagation from a photo query to its input
memory. At inference there are no gates. All ordinary outputs are retained.
"""

from __future__ import annotations

import torch

from . import objective, spoken, spoken_objective
from .robot_data import ensure

# memory gradient from scene prediction, scene weight, mixed-context weight
RULES = {
    "full": (1.0, 1.0, 0.25),
    "quiet": (0.1, 1.0, 0.25),
    "fixed": (0.0, 1.0, 0.25),
    "light": (0.1, 0.4, 0.1),
}


def scaled(memory, factor):
    """Identity on the forward path, a constant multiplier in reverse."""
    ensure(0 <= factor <= 1, "Invalid factor")
    if factor == 1:
        return memory

    def multiply(x):
        if not x.requires_grad:
            return x
        base = x.detach()
        return base + (x - base) * factor

    return type(memory)(*(multiply(x) for x in memory))


def caption(model, signals, omit, rule):
    ensure(
        rule in RULES and set(signals) == set(spoken.MODALITIES) and omit in signals,
        "Unexpected view",
    )
    factor, weight, context = RULES[rule]
    seen = {k: model.observe({k: s}, check=False) for k, s in signals.items()}
    keys = {k: model.encoder.embed(m) for k, m in seen.items()}
    stats = {}
    exact = []
    for a, b in (("text", "audio"), ("audio", "text")):
        q = model.predict(seen[a], [(b, 0)], check=False).latent[:, 0]
        loss, acc, _ = objective.match(q, keys[b])
        exact.append(loss)
        stats[f"{a}_to_{b}"] = acc
    lexical = 0.5 * sum(exact) + 0.25 * objective.match(keys["text"], keys["audio"])[0]
    # The gallery key for each scene is its prediction of the opposite
    # sensor. It is computed from that observation alone.
    scenes = []
    x = model.predict(seen["rgb"], [("text", 0), ("audio", 0)], check=False).latent
    for i, name in enumerate(("text", "audio")):
        y = model.predict(scaled(seen[name], factor), [("rgb", 0)], check=False).latent[:, 0]
        loss, acc, _ = objective.match(y, x[:, i])
        stats[f"{name}_to_rgb"] = acc
        logits = y.detach().float() @ x[:, i].detach().float().T
        stats[f"rgb_to_{name}"] = (
            (logits.argmax(0) == torch.arange(len(y), device=y.device)).float().mean()
        )
        scenes.append(loss)
    # A second observation can help identify the missing channel. Do
    # not let a photo target blur transcription keys via this path.
    z = spoken_objective.joint(model, {k: s for k, s in signals.items() if k != omit}, omit)
    mixed, acc, _ = objective.match(z, keys[omit] if omit == "rgb" else keys[omit].detach())
    scene = 0.5 * sum(scenes)
    loss = lexical + weight * scene + context * mixed
    return loss, dict(
        stats, loss=loss, exact=lexical, scene=scene, mixed=mixed, **{"joint_to_" + omit: acc}
    )
