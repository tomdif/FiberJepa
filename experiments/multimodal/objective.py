"""Training tasks share one observation path, one predictor and one target space.

A future sensor enters the target encoder on its own. The only place a
future embedding is used as context is the separate inverse problem, where
the goal is explicitly given and the commands must be inferred.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from fiber.multimodal import Signal

from . import intent
from .streams import HORIZONS

TEMPERATURE = 0.07
# One batch per entry in a permuted cycle. Within a robot batch, cameras,
# sensors, labels and planned actions belong to the very same episode.
MIX = (
    "explore",
    "explore",
    "explore",
    "explore",
    "soundact",
    "soundact",
    "cria",
    "cria",
    "pusht",
    "tworoom",
    "reacher",
    "cube",
    "cube",
    "libero",
    "libero",
    "libero",
    "droid",
    "droid",
    "shear",
    "shear",
    "speech",
    "speech",
    "speech",
    "speech",
    "wisdm",
    "wisdm",
)


def penalty(x):
    """Soft lower bound on per-axis spread for unit length embeddings."""
    std = (x.float().var(dim=0, correction=0) + 1e-6).sqrt()
    return F.relu(0.65 - math.sqrt(x.size(-1)) * std).mean()


def match(x, y, labels=None):
    """Paired contrast, with full candidate sets for repeated text positives."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        scores = x.float() @ y.float().T / TEMPERATURE
        if labels is None:
            labels = torch.arange(len(x), device=x.device)
            loss = (F.cross_entropy(scores, labels) + F.cross_entropy(scores.T, labels)) * 0.5
            target = y
        else:
            loss = F.cross_entropy(scores, labels)
            target = y.index_select(0, labels)
        similarity = (x * target).sum(-1).mean()
        spread = penalty(x) + penalty(y)
        top1 = (scores.argmax(-1) == labels).float().mean()
        return loss + 0.25 * (1 - similarity) + 0.1 * spread, top1, spread


def masks(history, random, cold=False):
    """Hide entire streams per row. Never remove every physical observation."""
    selected = {}
    has_image = "rgb" in history
    for name, s in history.items():
        if name == "audio":
            keep = random[:, 2] > 0.18
        elif name in ("rgb", "wrist"):
            keep = random[:, 0] >= 0.22
            if "wrist" in history:
                keep = keep & (random[:, 1] > 0.12 if name == "rgb" else random[:, 1] < 0.81)
        else:
            keep = (
                (random[:, 0] < 0.78)
                if has_image
                else torch.ones_like(random[:, 0], dtype=torch.bool)
            )
            if name == "touch":
                keep = keep & (random[:, 2] > 0.28)
            elif name == "action":
                keep = keep & (random[:, 3] > 0.1)
        valid = keep[:, None].expand(*s.values.shape[:2])
        if cold:
            retain = random[:, 5] > 0.20
            if name == "action":
                valid = valid & retain[:, None]
            else:
                valid = valid & (
                    retain[:, None]
                    | (torch.arange(valid.size(1), device=valid.device)[None] == valid.size(1) - 1)
                )
        if s.present is not None:
            valid = valid & s.present
        selected[name] = Signal(s.values, valid, s.times)
    return selected


def spec_augment(x, random):
    bins = torch.arange(64, device=x.device)
    band = (bins[None] - (random[:, 0:1] * 64).floor()).abs() < random[:, 1:2] * 4
    gap = (bins[None] - (random[:, 2:3] * 64).floor()).abs() < random[:, 3:4] * 5
    return x.masked_fill(band[:, :, None] | gap[:, None, :], 128)


def semantic(model, ds):
    return model.target({"text": Signal.now(ds.tokens)}, check=False)


def reciprocal_pair(model, first, second, labels=None, matcher=match):
    """Match two independently observed streams through the same query decoder.

    A transcript is supplied once for each class. The reverse loss groups
    examples by their true text so two recordings of one word never compete.
    """
    (a, x), (b, y) = first, second
    scene_a = model.observe({a: x if isinstance(x, Signal) else Signal.now(x)}, check=False)
    scene_b = model.observe({b: Signal.now(y)}, check=False)
    code_a = model.encoder.embed(scene_a)
    code_b = model.encoder.embed(scene_b)
    predict_b = model.predict(scene_a, [(b, 0)], check=False).latent[:, 0]
    predict_a = model.predict(scene_b, [(a, 0)], check=False).latent[:, 0]
    left, accuracy, _ = matcher(predict_b, code_b, labels)
    right, reverse, _ = matcher(code_a, predict_a, labels)
    return 0.5 * (left + right), {a + "_to_" + b: accuracy, b + "_to_" + a: reverse}


def chosen_pair(w, ds, secondary):
    """One extra present-time matching problem using observed streams alone."""
    x = w.history

    def sensor(k):
        return (k, x[k].values[:, -1])

    if w.label is not None and "rgb" not in x:
        return ("state", x["state"]), ("text", ds.tokens), w.label
    if secondary and "audio" in x:
        return sensor("rgb"), sensor("audio"), None
    if secondary and w.label is not None:
        return sensor("rgb"), ("text", ds.tokens), w.label
    if secondary and "wrist" in x:
        return sensor("rgb"), sensor("wrist"), None
    if secondary and "touch" in x:
        return sensor("state"), sensor("touch"), None
    return sensor("rgb" if "rgb" in x else "touch"), sensor("state"), None


def speech(model, ds, w, random, reciprocal=False, matcher=match):
    augmented = spec_augment(w.history["audio"].values[:, 0], random)
    scene = model.observe({"audio": Signal.now(augmented)}, check=False)
    pred = model.predict(scene, [("text", 0)], check=False)
    words = semantic(model, ds)
    loss, correct, spread = matcher(pred.latent[:, 0], words, w.label)
    # Encourage direct retrieval as well as prediction through the query decoder.
    aligned, _, _ = matcher(model.encoder.embed(scene), words, w.label)
    total = loss + 0.25 * aligned
    metrics = {"text": correct, "spread": spread}
    if reciprocal:
        # The audio code and the queried output of a written word share a
        # target geometry. No speech from a test speaker is used here.
        text = model.observe({"text": Signal.now(ds.tokens)}, check=False)
        pred_audio = model.predict(text, [("audio", 0)], check=False).latent[:, 0]
        reverse, agreement, _ = matcher(model.encoder.embed(scene), pred_audio, w.label)
        total = total + 0.25 * reverse
        metrics["text_to_audio"] = agreement
    return total, dict(metrics, loss=total)


def physical(model, ds, w, random, secondary, aggregate_only, reciprocal=False, matcher=match):
    context = masks(w.history, random, cold=model.config.motion)
    scene = model.observe(context, check=False)
    numeric = [name for name in ("state", "touch") if name in w.future]
    requests = [(name, h) for name in numeric for h in HORIZONS]
    visual = "wrist" if secondary and "wrist" in w.future else "rgb"
    if visual in w.future:
        requests.append((visual, HORIZONS[-1]))
    if reciprocal and "audio" in w.future:
        requests.append(("audio", HORIZONS[-1]))
    if w.label is not None:
        requests.append(("text", 0))
    present = random[:, 4] > 0.12 if w.plan is not None else None
    forward = model.predict(
        scene, requests, w.plan, present=present, aggregate_only=aggregate_only, check=False
    )
    metrics = {}
    n = len(HORIZONS)
    loss = 0.0
    for j, k in enumerate(numeric):
        target = w.future[k].float()
        forecast = forward.values[:, n * j : n * (j + 1), : target.shape[-1]]
        error = F.smooth_l1_loss(forecast, target, beta=0.25)
        loss = loss + 4.0 * error / len(numeric)
        metrics[k] = error
        if ds.name == "explore":
            # Differences cancel the common origin. Score the response to changing
            # only the commands and to changing only the visual scene separately.
            def contrasts(x):
                last = x[:, -1].reshape(-1, 2, 2, x.size(-1))
                return torch.stack((last[:, :, 1] - last[:, :, 0], last[:, 1] - last[:, 0]), 1)

            expected = contrasts(target)
            actual = contrasts(forecast)
            residual = F.smooth_l1_loss(actual, expected, reduction="none", beta=0.08).mean((2, 3))
            have_rgb = context["rgb"].present[::4, -1]
            valid = torch.stack((present[::4], present[::4] & have_rgb), 1)
            contrast = (residual * valid).mean(0)
            metrics["command_effect"] = contrast[0]
            metrics["camera_effect"] = contrast[1]
            loss = loss + 4.0 * contrast.sum()
        if model.config.motion and ds.name == "shear":
            # Intervene on ordering while keeping the physical context and
            # command sum fixed. The shared dropout mask prevents a shortcut.
            difference = forecast[::2, -1] - forecast[1::2, -1]
            effect = target[::2, -1] - target[1::2, -1]
            contrast = F.smooth_l1_loss(difference, effect, beta=0.2, reduction="none").mean(1)
            value = (contrast * present[::2]).mean()
            loss = loss + 2.0 * value
            metrics["contrast_" + k] = value
    # Condition only on observable history and the commands. The future is
    # encoded independently. Both sides receive gradients from the chosen alignment loss.
    y = model.target({"state": Signal.now(w.future["state"][:, -1])}, check=False)
    latent, accuracy, spread = matcher(forward.latent[:, n - 1], y)
    metrics["latent"] = accuracy
    metrics["spread"] = spread
    loss = loss + 0.3 * latent
    goal = y
    if visual in w.future:
        img = model.target({visual: Signal.now(w.future[visual])}, check=False)
        cost, score, _ = matcher(forward.latent[:, n * len(numeric)], img)
        loss = loss + 0.3 * cost
        metrics["visual"] = score
        if secondary:
            goal = img
    if reciprocal:
        for name in ("touch", "audio"):
            if name in w.future:
                target = w.future[name]
                if name == "touch":
                    target = target[:, -1]
                code = model.target({name: Signal.now(target)}, check=False)
                index = requests.index((name, HORIZONS[-1]))
                cost, score, _ = matcher(forward.latent[:, index], code)
                loss = loss + 0.15 * cost
                metrics["future_" + name] = score
        # Random interventions have replicated views and are already paired
        # in the effect loss. No independent negatives are available there.
        if ds.name not in ("explore", "shear"):
            cost, pair = reciprocal_pair(model, *chosen_pair(w, ds, secondary), matcher=matcher)
            loss = loss + 0.12 * cost
            metrics.update(pair)
    if w.label is not None:
        words = semantic(model, ds)
        text, score, _ = matcher(forward.latent[:, -1], words, w.label)
        loss = loss + text
        metrics["text"] = score
        goal = words.index_select(0, w.label)
    if w.plan is not None:
        # Inverse prediction from an explicit goal, with NO command plan.
        cmd = [("action", h) for h in HORIZONS]
        inverse = model.predict(scene, cmd, cue=goal.detach(), check=False)
        u = torch.stack([w.plan[:, :h].mean(1) for h in HORIZONS], 1)
        cost = F.smooth_l1_loss(inverse.values[:, :, : u.size(-1)], u, beta=0.15)
        loss = loss + 0.5 * cost
        metrics["inverse"] = cost
        if reciprocal:
            # These controls are *targets* in the inverse query. Future actions
            # are not provided when predicting the required sequence.
            command = model.target({"action": Signal(w.plan)}, check=False)
            cost, score, _ = matcher(inverse.latent[:, -1], command)
            loss = loss + 0.10 * cost
            metrics["action_code"] = score
    if model.config.motion and ds.name in intent.CARTESIAN:
        instruction = intent.teach(model, scene, w, ds, random)
        metrics["instruction"] = instruction
        loss = loss + instruction
    metrics["loss"] = loss
    return loss, metrics


def batch_loss(
    model,
    ds,
    batch,
    generator,
    *,
    secondary=False,
    aggregate_only=False,
    reciprocal=False,
    matcher=match,
):
    if ds.name == "explore":
        window = ds.draw(batch, generator)
        random = torch.rand(batch // 4, 6, generator=generator, device=ds.device).repeat_interleave(
            4, dim=0
        )
        return physical(model, ds, window, random, secondary, aggregate_only, reciprocal, matcher)
    paired = model.config.motion and ds.name == "shear"
    if paired:
        if batch % 2 or len(ds.rows) % 2:
            raise ValueError("An even number of samples is required for paired effects")
        index = torch.randint(
            len(ds.rows) // 2, (batch // 2,), device=ds.device, generator=generator
        )
        ids = ds.rows.view(-1, 2).index_select(0, index).flatten()
    else:
        ids = ds.random(batch, generator)
    window = ds.window(ids)
    random = torch.rand(
        batch // 2 if paired else batch,
        6 if model.config.motion else 5,
        generator=generator,
        device=ids.device,
    )
    if paired:
        random = random.repeat_interleave(2, dim=0)
    if "audio" in window.history and not window.future:
        return speech(model, ds, window, random, reciprocal, matcher)
    return physical(model, ds, window, random, secondary, aggregate_only, reciprocal, matcher)
