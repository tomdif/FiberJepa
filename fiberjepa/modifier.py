"""A supervised two-field readout on top of frozen spoken and written observations."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn

from .steering import CHECKPOINT, Edit, concepts_input, modifier_tokens

VARIANTS = ("summary", "patches", "paired")


class Readout(nn.Module):
    """Pace (including decline) and whether to smooth. No route output."""

    def __init__(self, variant):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError("Unknown modifier readout")
        self.variant = variant
        self.register_buffer("mean", torch.zeros(320))
        self.register_buffer("scale", torch.ones(320))
        local = variant != "summary"
        if local:
            self.patterns = nn.Sequential(nn.Linear(192, 192), nn.GELU(), nn.Linear(192, 128))
            self.local_norm = nn.LayerNorm(256)
        self.project = nn.Sequential(
            nn.Dropout(0.16),
            nn.Linear(320 + 256 * int(local), 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(128, 64),
        )
        self.read = nn.Linear(64, 6)

    @torch.no_grad()
    def normalize(self, features):
        std, mean = torch.std_mean(features.float(), dim=0, correction=0)
        self.mean.copy_(mean)
        self.scale.copy_(std.clamp_min(0.0001))

    def forward(self, features, tokens):
        x = (features - self.mean) / self.scale
        if self.variant != "summary":
            valid = tokens.ne(0).any(-1, keepdim=True)
            patches = self.patterns(tokens)
            maxes = patches.masked_fill(~valid, -1e5).amax(1)
            averages = (patches * valid).sum(1) / valid.sum(1).clamp_min(1)
            pooled = self.local_norm(torch.cat((maxes, averages), -1))
            x = torch.cat((x, pooled), -1)
        rep = self.project(x)
        return self.read(rep), rep

    @classmethod
    def restore(cls, path, *, sha256, device="cpu"):
        with Path(path).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha256:
                raise ValueError("Unexpected modifier weights")
            f.seek(0)
            data = torch.load(f, map_location="cpu", weights_only=True)
        if data["checkpoint"] != CHECKPOINT:
            raise ValueError("Expected the published twelve-source encoder")
        head = cls(data["variant"])
        head.load_state_dict(data["model"], strict=True)
        if (
            not all(torch.isfinite(x).all() for x in head.state_dict().values())
            or (head.scale <= 0).any()
        ):
            raise ValueError("Invalid modifier weights")
        return head.to(device).eval()


def codes(logits):
    if logits.ndim != 2 or logits.size(1) != 6 or not torch.isfinite(logits).all():
        raise ValueError("Expected six finite scores")
    speed = logits[:, :4].argmax(1)
    steady = logits[:, 4:].argmax(1)
    return (2 * speed + steady).clamp_max(6)


@torch.inference_mode()
def listen(p, readout, *, text=None, waveform=None):
    """Read one directive. The returned Edit is the entire control interface."""
    if p.info.get("sha256") != CHECKPOINT:
        raise ValueError("Wrong encoder for this readout")
    if (text is None) == (waveform is None) or readout.training:
        raise ValueError("Supply one input and an evaluation-mode readout")
    if text is not None:
        if type(text) is not str or not 0 < len(text.strip()) or len(text.encode()) > 96:
            raise ValueError("Expected a nonempty request of at most 96 UTF-8 bytes")
        history = {"text": p.text([text])}
    else:
        wav = torch.as_tensor(waveform, device=p.device)
        if (
            wav.ndim != 1
            or not wav.is_floating_point()
            or not 256 < len(wav) <= 160000
            or not torch.isfinite(wav).all()
            # Allow modest overshoot from band-limited resampling of normalized PCM.
            or wav.abs().max() > 1.25
            or wav.std() < 1e-5
        ):
            raise ValueError(
                "Expected up to ten seconds of non-silent, normalized mono audio at 16 kHz"
            )
        history = {"audio": p.speech(wav[None].float())}
    logits, _ = readout(concepts_input(p, history), modifier_tokens(p, history))
    return Edit.decode(int(codes(logits)[0]))
