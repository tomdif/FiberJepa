"""Paired demonstrations, their descriptions and causal histories at 5 Hz.

All grouping and language indices stay in the sampler. The model receives
only the visible observations and a target type and time. A language cue is
supplied only for the explicit instruction-conditioned forecast.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from fiber.multimodal import Calibration, Signal

from . import audit, bridge_data, spoken
from .download import digest
from .robot_data import ensure

HORIZON = 8
CAMERAS = ("rgb", "wrist")
VIEWS = ("full", "primary", "still", "cameras", "pose", "reverse", "repeat", "last")


def calibration(index):
    s = index["normalization"]
    return Calibration({"state": [s["mean"], s["std"]]})


def load(split, root=bridge_data.ROOT):
    ensure(split in bridge_data.PARTS, "Unknown partition")
    index = audit.record(bridge_data.INDEX)
    spec = index[split]
    folder = root / split
    for name, sha in spec["files"].items():
        ensure(digest(folder / name) == sha, "Changed input " + name)
    clips = audit.arrays(folder / "clips.npz")
    n = len(clips["episode"])
    b = bridge_data.TICKS
    ensure(
        n == spec["videos"]
        and clips["state"].shape == (n, bridge_data.HISTORY, 7)
        and clips["measured"][:, -HORIZON - 1 :].all()
        and clips["times"].shape == (n, b)
        and (clips["times"][:, -1] == 0).all()
        and (np.diff(clips["times"]) > 0).all()
        and np.array_equal(np.unique(clips["label"]), np.arange(spec["sentences"]))
        and len(clips["text"]) == spec["sentences"],
        "Trajectory schema",
    )
    for k in CAMERAS:
        x = np.load(folder / (k + ".npy"), mmap_mode="r", allow_pickle=False)
        ensure(x.shape == (n, b, 64, 64, 3) and x.dtype == np.uint8, "Camera schema")
        clips[k] = x
    return Recordings(split, clips, calibration(index))


def related(session, labels, count, rng, groups):
    """Propose quartets from one session. Reject duplicate wording throughout the batch."""
    ensure(2 <= count <= len(labels), "Batch size")
    ids = []
    used = set()
    for _ in range(16):
        for base in rng.integers(len(session), size=count * 2):
            if labels[base] in used:
                continue
            candidates = groups[session[base]]
            order = [base]
            if len(candidates) > 1:
                order.extend(rng.choice(candidates, min(8, len(candidates)), replace=False))
            kept = 0
            for i in order:
                if labels[i] in used:
                    continue
                used.add(labels[i])
                ids.append(i)
                if len(ids) == count:
                    return np.asarray(ids)
                kept += 1
                if kept == 4:
                    break
    raise ValueError("Too few different sentences")


def reverse(s):
    """Reverse valid observations within their valid positions. Keep the same clock and masks."""
    visible = s.present
    index = torch.arange(visible.shape[1], device=visible.device)
    sorted_indices = torch.where(visible, index, -1).sort(1, descending=True).values
    original = sorted_indices.gather(1, (visible.cumsum(1) - 1).clamp_min(0))
    ids = torch.where(visible, original, index)
    rows = torch.arange(len(visible), device=visible.device)
    return Signal(s.values[rows[:, None], ids], visible, s.times)


def repeat(s):
    """Hold the last visible observation at every available time, preserving missingness."""
    mask = s.present
    ids = torch.arange(mask.size(1), device=mask.device)
    last = torch.where(mask, ids, -1).amax(1).clamp_min(0)
    value = s.values[torch.arange(len(mask), device=mask.device), last]
    return Signal(value[:, None].expand_as(s.values), mask, s.times)


def prefix(inputs, lead=HORIZON):
    """Strip all observations after the new origin and rebase every clock.

    State is dense on the sample grid and has an exact measurement at the
    new origin. Keep that value in the last slot for the numeric residual.
    Image timestamps vary by recording. Remove at least the last image,
    and erase any additional future values before passing a Signal out.
    """
    ensure(
        0 < lead < inputs["state"].values.shape[1] and set(inputs) <= {*CAMERAS, "state"}, "Lead"
    )
    result = {}
    for k, s in inputs.items():
        end = -lead if k == "state" else -1
        x = s.values[:, :end]
        times = s.times[:, :end] + lead
        ok = s.present[:, :end] & (times <= 0)
        shape = (*ok.shape, *([1] * (x.ndim - 2)))
        result[k] = Signal(x.masked_fill(~ok.view(shape), 0), ok, times.masked_fill(~ok, 0))
    return result


def transform(inputs, view):
    ensure(view in VIEWS, "Unknown input")
    if view == "reverse":
        return {k: reverse(s) for k, s in inputs.items()}
    if view == "repeat":
        return {k: repeat(s) for k, s in inputs.items()}
    result = {}
    for k, s in inputs.items():
        if (view in ("still", "primary") and k != "rgb") or (view == "pose" and k != "state"):
            continue
        if view == "cameras" and k == "state":
            continue
        if view in ("last", "still"):
            s = Signal(s.values[:, -1:], s.present[:, -1:], s.times[:, -1:])
        result[k] = s
    return result


def perturb(inputs, g):
    """Mild photometric changes constant through a clip. No direction-changing flips."""
    out = {}
    for k, s in inputs.items():
        if k in CAMERAS:
            p = torch.rand(len(s.values), 2, device=g.device, generator=g)
            gain = (0.8 + 0.4 * p[:, 0])[:, None, None, None, None]
            bias = (24 * (p[:, 1] - 0.5))[:, None, None, None, None]
            y = ((s.values.float() - 128) * gain + bias + 128).clamp(0, 255).round().byte()
            s = Signal(y, s.present, s.times)
        out[k] = s
    return out


def dropout(inputs, g):
    """Favor primary images for transfer. Retain state if all images are missing."""
    p = torch.rand(len(inputs["state"].values), 2, device=g.device, generator=g)
    out = {}
    for k, s in inputs.items():
        if k in CAMERAS:
            keep = (p[:, 0] >= 0.10) if k == "rgb" else ((p[:, 0] >= 0.05) & (p[:, 0] < 0.52))
            out[k] = Signal(s.values, s.present & keep[:, None], s.times)
    available = out["rgb"].present.any(1) | out["wrist"].present.any(1)
    keep = (~available) | (p[:, 1] < 0.63)
    s = inputs["state"]
    out["state"] = Signal(s.values, s.present & keep[:, None], s.times)
    return out


@dataclass
class Recordings:
    split: str
    clips: dict
    calibration: Calibration

    def __post_init__(self):
        self.groups = {}
        for i, s in enumerate(self.clips["session"]):
            self.groups.setdefault(s, []).append(i)
        self.groups = {k: np.array(v) for k, v in self.groups.items()}

    def sentence(self, ids, device):
        part = self.clips["text"][ids]
        lo = np.flatnonzero(part.any(axis=(0, 2)))[0]
        x = torch.tensor(part[:, lo:], device=device, dtype=torch.long)
        return Signal(x, (x != 0).any(-1))

    def observe(self, rows, device):
        def get(k):
            return torch.from_numpy(self.clips[k][rows]).to(device=device)

        state = self.calibration.normalize("state", get("state"))
        times = torch.arange(1 - state.size(1), 1, device=device).expand(len(state), -1)
        readings = {"state": Signal(state, get("measured"), times)}
        for k in CAMERAS:
            readings[k] = Signal(get(k), get(k + "_valid"), get("times"))
        return readings

    def sample(self, count, seed, device, *, grouped=False):
        ensure(self.split == "train", "Sampling holdout")
        rng = np.random.default_rng(seed)
        c = self.clips
        if grouped:
            rows = related(c["session"], c["label"], count, rng, self.groups)
        else:
            rows = spoken.distinct(c["episode"], c["label"], count, rng)
        x = self.observe(rows, device)
        words = self.sentence(c["label"][rows], device)
        generator = torch.Generator(device=device).manual_seed(seed)
        full = perturb(x, generator)
        observed = dropout(full, generator)
        return observed, full, words
