"""Robot language and prefix prediction with the existing shared model."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from fiber.multimodal import Signal

from . import bridge, bridge_mix, objective
from .robot_data import ensure

MODES = ("none", "plain", "grouped", "future", *bridge_mix.FOLLOWUP)


def future_loss(model, clips, text):
    """Given only a prefix, predict how the demonstration ends.

    The instruction is an optional goal. The passive branch has no text.
    The same independent target representations score both predictions.
    """
    memory = model.observe(bridge.prefix(clips), check=False)
    target = {}
    for k in ("rgb", "state"):
        final = clips[k]
        last = Signal.now(final.values[:, -1], final.present[:, -1])
        target[k] = model.target({k: last}, check=False)
    values = clips["state"].values[:, -1]
    query = [(k, bridge.HORIZON) for k in target]
    metrics = {}
    losses = []
    for name, cue in (("passive", None), ("guided", text)):
        predicted = model.predict(memory, query, cue=cue, check=False)
        alignment = []
        for j, k in enumerate(target):
            cost, hit, _ = objective.match(predicted.latent[:, j], target[k])
            alignment.append(cost)
            metrics[name + "_" + k] = hit
        forecast = predicted.values[:, 1, : values.shape[-1]]
        regression = F.smooth_l1_loss(forecast, values, beta=0.25)
        metrics[name + "_error"] = regression
        losses.append(torch.stack(alignment).mean() + regression)
    return torch.stack(losses).mean(), metrics


def hear(model, mixed, picture, language, text, words):
    """The description and the scene never enter the audio input."""
    signal, use_voice = words
    sound = model.observe({"audio": signal}, check=False)
    key = model.encoder.embed(sound)
    estimates = model.predict(sound, [("text", 0), ("rgb", 0)], check=False).latent
    losses = []
    metrics = {}
    for name, predicted, target in (
        ("heard_text", estimates[:, 0], text),
        ("heard_scene", estimates[:, 1], picture),
        ("word_audio", model.predict(language, [("audio", 0)], check=False).latent[:, 0], key),
        ("motion_audio", model.predict(mixed, [("audio", 0)], check=False).latent[:, 0], key),
    ):
        value, hit, _ = objective.match(predicted, target)
        metrics[name] = hit
        losses.append(value)
    extra = torch.stack(losses).mean() + 0.25 * objective.match(key, text)[0]
    metrics["heard"] = extra
    metrics["voiced"] = use_voice.float().mean()
    return extra, torch.where(use_voice[:, None], key, text), metrics


def loss(model, observations, complete, words, mode, *, audio=None):
    """Never observe the instruction when predicting the instruction."""
    ensure(
        mode in MODES[1:] and set(observations) == set(complete) == {"rgb", "wrist", "state"},
        "Unexpected pairing or label leakage",
    )
    mixed = model.observe(observations, check=False)
    picture = model.observe({"rgb": complete["rgb"]}, check=False)
    language = model.observe({"text": words}, check=False)
    text = model.encoder.embed(language)
    image = model.encoder.embed(picture)
    costs = []
    metrics = {}
    for name, context, target, key in (
        ("motion_text", mixed, "text", text),
        ("image_text", picture, "text", text),
        ("text_image", language, "rgb", image),
    ):
        forecast = model.predict(context, [(target, 0)], check=False)
        term, hit, _ = objective.match(forecast.latent[:, 0], key)
        costs.append(term)
        metrics[name] = hit
    direct = objective.match(image, text)[0] + objective.match(model.encoder.embed(mixed), text)[0]
    language_loss = torch.stack(costs).mean() + 0.125 * direct
    metrics["instruction"] = language_loss
    total = language_loss
    ensure((audio is not None) == (mode in bridge_mix.NARRATED), "Speech setting")
    cue = text
    if audio is not None:
        value, cue, stats = hear(model, mixed, image, language, text, audio)
        total = total + 0.5 * value
        metrics.update(stats)
    if mode == "future" or mode in bridge_mix.FOLLOWUP:
        temporal, stats = future_loss(model, complete, cue)
        total = total + 0.5 * temporal
        metrics.update(stats, anticipation=temporal)
    return total, dict(metrics, demonstration=total)
