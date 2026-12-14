"""Hold demonstrations fixed while varying sampling, future prediction and speech."""

from __future__ import annotations

import numpy as np
import torch

from fiber.multimodal import Signal

from . import bridge, narration_train, spoken
from .robot_data import ensure

FOLLOWUP = ("random_future", "equal_future", "spoken_future", "equal_spoken")
NARRATED = ("spoken_future", "equal_spoken")


class Sampler:
    def __init__(self, ds, mode):
        ensure(ds.split == "train" and mode in FOLLOWUP, "Training demonstrations only")
        self.ds = ds
        self.mode = mode
        self.audio = narration_train.load() if mode in NARRATED else None
        labels = ds.clips["label"]
        classes = len(ds.clips["text"])
        self.starts = np.r_[0, np.bincount(labels, minlength=classes).cumsum()]
        self.rows = np.argsort(labels, kind="stable")
        ensure(
            len(self.starts) == classes + 1 and (np.diff(self.starts) > 0).all(), "Unobserved label"
        )
        if self.audio is not None:
            ensure(len(self.audio) == classes, "Training voices out of order")

    def select(self, count, seed):
        clips = self.ds.clips
        rng = np.random.default_rng(seed)
        if self.mode in ("equal_future", "equal_spoken"):
            y = rng.choice(len(self.starts) - 1, size=count, replace=False)
            rows = self.rows[rng.integers(self.starts[y], self.starts[y + 1])]
            ensure(np.array_equal(clips["label"][rows], y), "Mismatched instruction")
            return rows
        return spoken.distinct(clips["episode"], clips["label"], count, rng)

    def sample(self, count, seed, device):
        ids = self.select(count, seed)
        y = self.ds.clips["label"][ids]
        x = self.ds.observe(ids, device)
        words = self.ds.sentence(y, device)
        g = torch.Generator(device=device).manual_seed(seed)
        full = bridge.perturb(x, g)
        mixed = bridge.dropout(full, g)
        if self.audio is None:
            return mixed, full, words, None
        # Separate draws leave the sampler, cameras and dropout identical.
        rng = np.random.default_rng([19831, seed])
        speaker = rng.integers(0, self.audio.shape[1], len(ids))
        use = np.zeros(len(ids), dtype=bool)
        use[rng.choice(len(ids), size=len(ids) // 2, replace=False)] = True
        values = torch.as_tensor(self.audio[y, speaker], device=device)
        signal = Signal(spoken.augment_audio(values, g))
        return mixed, full, words, (signal, torch.tensor(use, device=device))
