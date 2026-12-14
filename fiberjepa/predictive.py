"""Use one Fiber-JEPA checkpoint for observations, predictions and action search."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from pathlib import Path

import torch
from torch import Tensor

from fiber.multimodal import (
    Bundle,
    Forecast,
    Query,
    Signal,
    SpeechFeatures,
    StereoFeatures,
    load_checkpoint,
    predict_batch,
)
from fiber.multimodal.model import Request
from fiber.multimodal.signals import CHANNELS, Context
from fiber.multimodal.utterance import UtteranceFeatures, sentences

from .agreement import Agreement, AgreementHead
from .relations import RelationHead
from .search import Ranking, _blocks, _finish, _merge, _positive, _unit, nearest


class Predictor:
    """An inference view of a single trained model. No task or dataset dispatch.

    Construct from a loaded Bundle or use from_checkpoint with a pinned digest.
    The input helpers return Signal objects on the model device. For raw Signal
    and Query objects use that device directly. Numeric data and plans use the
    model's training units unless explicitly converted with a Calibration.
    """

    def __init__(self, bundle: Bundle):
        if bundle.model.training:
            raise ValueError("Use an evaluation model")
        self.model = bundle.model
        self.calibration = bundle.calibration
        self.info = bundle.info
        self.device = next(self.model.parameters()).device
        self._word = SpeechFeatures().to(self.device)
        self._speech = UtteranceFeatures().to(self.device)
        self._stereo = StereoFeatures().to(self.device)
        self._agreement: AgreementHead | RelationHead | None = None

    @classmethod
    def from_checkpoint(cls, path: str | Path, *, sha256: str, device="cpu") -> Predictor:
        """Load only if the checkpoint agrees with the supplied SHA-256 digest."""
        if not isinstance(sha256, str) or len(sha256) != 64:
            raise ValueError("Provide the checkpoint SHA-256")
        return cls(load_checkpoint(path, sha256=sha256, device=device))

    def load_agreement(self, path: str | Path, *, sha256: str) -> None:
        """Attach a compatible optional readout without changing prediction."""
        with Path(path).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha256:
                raise ValueError("Wrong agreement digest")
            f.seek(0)
            packet = torch.load(f, map_location="cpu", weights_only=True)
        if not isinstance(packet, dict) or packet.get("format") not in (
            "fiber-agreement-v1",
            "fiber-relations-v1",
        ):
            raise ValueError("Unexpected agreement format")
        relation = packet["format"] == "fiber-relations-v1"
        spec = packet["spec" if relation else "config"]
        if not self.info.get("sha256") or spec["weight"] != self.info["sha256"]:
            raise ValueError("Readout belongs to a different predictor")
        with torch.random.fork_rng(devices=[]):
            if relation:
                if spec["latent"] != self.model.config.latent:
                    raise ValueError("Unexpected embedding width")
                head = RelationHead(spec["latent"], spec["mode"])
            else:
                if spec["variant"] not in {"predictive", "direct", "transfer"}:
                    raise ValueError("Unknown agreement variant")
                head = AgreementHead(direct=spec["variant"] == "direct")
        head.load_state_dict(packet["model"], strict=True)
        if packet["count"] != sum(v.numel() for v in head.parameters()) or not all(
            torch.isfinite(v).all() for v in head.parameters()
        ):
            raise ValueError("Invalid agreement parameters")
        self._agreement = head.eval().to(self.device)

    def agreement(self, history: Context) -> Agreement:
        """Return advisory input compatibility scores. No inputs are automatically removed."""
        if self._agreement is None:
            raise ValueError("Call load_agreement with a matching readout first")
        return self._agreement.assess(self.model, history)

    def text(self, lines: Sequence[str]) -> Signal:
        """Encode complete UTF-8 strings, retaining the end of long instructions."""
        return sentences(lines, device=self.device)

    def image(self, pixels: Tensor) -> Signal:
        """A batch of uint8 RGB images [batch,64,64,3] for either camera."""
        if pixels.ndim != 4 or pixels.shape[1:] != (64, 64, 3) or pixels.dtype != torch.uint8:
            raise ValueError("Expected uint8 [batch,64,64,3]")
        return Signal.now(pixels.to(self.device))

    def word(self, pcm: Tensor) -> Signal:
        """Isolated mono words [batch,samples] up to one second at 16 kHz."""
        if pcm.ndim != 2 or pcm.size(1) > 16000:
            raise ValueError("For longer utterances use speech()")
        return Signal.now(self._word(pcm.to(self.device)))

    def speech(self, pcm: Tensor, lengths: Tensor | None = None) -> Signal:
        """Full mono utterances [batch,samples] at 16 kHz with optional valid lengths."""
        n = None if lengths is None else lengths.to(self.device)
        return Signal(self._speech(pcm.to(self.device), n))

    def stereo(self, pcm: Tensor) -> Signal:
        """One 400 ms observation [batch,2,19200] per stereo microphone pair at 48 kHz."""
        if not self.model.config.stereo:
            raise ValueError("Checkpoint lacks the stereo front end")
        return Signal.now(self._stereo(pcm.to(self.device)))

    @torch.inference_mode()
    def embed(self, observations: Context) -> Tensor:
        """Independently encode observations as targets or continuous goal cues."""
        return self.model.target(observations)

    @torch.inference_mode()
    def predict(
        self,
        history: Context,
        requests: Sequence[Request],
        *,
        plan: Tensor | None = None,
        cue: Tensor | None = None,
        channels: Tensor | None = None,
    ) -> Forecast:
        """Predict target embeddings and normalized values at the requested offsets."""
        return self.model(history, requests, plan, cue=cue, channels=channels)

    @torch.inference_mode()
    def batch(self, rows: Sequence[Query]) -> list[Forecast]:
        """One network call for single-example histories with different schemas."""
        return predict_batch(self.model, rows)

    def retrieve(
        self,
        history: Context,
        request: Request,
        gallery: Tensor | Iterable[Tensor],
        *,
        plan: Tensor | None = None,
        cue: Tensor | None = None,
        k: int = 1,
        block_size: int = 4096,
        query_block_size: int = 256,
    ) -> Ranking:
        """Compare predictions to a gallery of independently embedded observations."""
        y = self.predict(history, [request], plan=plan, cue=cue)
        return nearest(
            y.latent[:, 0], gallery, k=k, block_size=block_size, query_block_size=query_block_size
        )

    @torch.inference_mode()
    def propose(
        self, history: Context, goal: Context, *, axes: int, slot_differences: bool
    ) -> Tensor:
        """Direct eight-step candidate in normalized command units [-1, 1].

        Use equal-size batches of current and desired observations. Choose the
        slot setting documented for the checkpoint. Only evaluated for image
        goals. This returns a simulator proposal, never a hardware command.
        """
        _positive(axes=axes)
        if axes > CHANNELS:
            raise ValueError("Too many actuators")
        prediction = self.model.inverse(
            self.model.observe(history),
            self.model.observe(goal),
            [("action", h) for h in (1, 4, 8)],
            slot_differences=slot_differences,
        )
        # Invert prefix averages at 1, 4 and 8 into constant segments.
        first, half, full = prediction.values[:, :, :axes].float().unbind(1)
        middle, last = (4 * half - first) / 3, 2 * full - half
        return torch.cat(
            (first[:, None], middle[:, None].expand(-1, 3, -1), last[:, None].expand(-1, 4, -1)), 1
        ).clamp(-1, 1)

    @torch.inference_mode()
    def rank_plans(
        self,
        history: Context,
        request: Request,
        plans: Tensor | Iterable[Tensor],
        goal: Context,
        *,
        k: int = 1,
        block_size: int = 64,
    ) -> Ranking:
        """Rank [batch, candidates, steps, actuators] by cosine to a desired observation.

        Encode history and goals once. The forward prediction sees only history
        and each command program. Goal inputs are used exclusively for scoring.
        This method scores latent agreement and never executes commands.
        """
        _positive(k=k, block_size=block_size)
        target, h = request
        if type(h) is not int or h <= 0 or set(goal) != {target}:
            raise ValueError("Use a positive horizon and a goal in the requested modality")
        memory = self.model.observe(history)
        y = _unit(self.embed(goal))
        if len(y) != len(memory.slots):
            raise ValueError("Supply one goal for each history")
        valid = torch.isfinite(y).all()
        count = 0
        best = None
        width = None
        for block in _blocks(plans, 1, block_size, 4):
            if width is None:
                width = block.shape[-1]
            if block.shape[-1] != width:
                raise ValueError("The actuator schema must be fixed across candidates")
            f = self.model.candidates(
                memory, [request], block.to(self.device), chunk_size=block_size
            )
            pred = _unit(f.latent[:, :, 0])
            scores = (pred * y[:, None]).sum(-1)
            valid = valid & torch.isfinite(scores).all()
            best = _merge(best, scores, count, k)
            count += block.size(1)
        return _finish(best, valid, count, k)
