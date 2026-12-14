"""Rank candidate descriptions of a local photo, a spoken sentence or both."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Query

from .association import associate
from .predictive import Predictor
from .search import nearest

DEFAULT = Path("models/multimodal/shared12_s0.pt")
SHA256 = "bbc8b5d0767c3c0a2332c1e308867d9d2943f4d4969cb29eb511178357ff46be"


def arguments(p):
    p.add_argument("--checkpoint", type=Path, default=DEFAULT)
    p.add_argument(
        "--sha256", default=SHA256, help="expected digest, defaults to the twelve-source weights"
    )
    p.add_argument("--image", type=Path, help="path to an RGB photograph")
    p.add_argument(
        "--wav",
        type=Path,
        action="append",
        help="16 kHz mono signed 16-bit PCM WAV. Repeat with a photo to choose between descriptions.",
    )
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--candidate", action="append", help="one sentence, repeat for each option")
    g.add_argument("--gallery", type=Path, help="UTF-8 file with one candidate per line")
    p.add_argument("--top", type=int, default=3)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=2, help="CPU intra-op threads")


def audio(path):
    try:
        with wave.open(str(path), "rb") as f:
            if (f.getframerate(), f.getnchannels(), f.getsampwidth(), f.getcomptype()) != (
                16000,
                1,
                2,
                "NONE",
            ):
                raise ValueError("Supply a 16 kHz mono 16-bit PCM WAV recording")
            n = f.getnframes()
            raw = f.readframes(n)
    except (wave.Error, EOFError) as exc:
        raise ValueError("Invalid WAV recording") from exc
    if len(raw) != 2 * n or n <= 256:
        raise ValueError("Recording is too short or incomplete")
    samples = torch.from_numpy(np.frombuffer(raw, dtype="<i2").astype("float32")) / 32768
    return samples[None]


def photo(path):
    try:
        import cv2
    except ImportError as exc:
        raise ValueError("Photo input requires OpenCV. Install the unified extra.") from exc
    # Use the same resize, center crop and RGB order as the evaluation data.
    content = path.read_bytes()
    if content:
        pixels = cv2.imdecode(
            np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        )
        if pixels is not None:
            pixels = cv2.resize(pixels, (80, 80), interpolation=cv2.INTER_AREA)
            return torch.from_numpy(pixels[8:72, 8:72, ::-1].copy())[None]
    raise ValueError("Could not open image")


@torch.inference_mode()
def rank(predictor, options, *, pixels=None, waveform=None, top=3, block=128):
    """Keep text out of context. Encode each option once for every visible subset."""
    if (pixels is None and waveform is None) or any(
        x is not None and len(x) != 1 for x in (pixels, waveform)
    ):
        raise ValueError("Provide one photo, one audio recording or both")
    if type(top) is not int or top <= 0 or type(block) is not int or block <= 0:
        raise ValueError("Expected positive sizes")
    if isinstance(options, str):
        raise ValueError("Provide at least two different descriptions")
    labels = [" ".join(s.lower().split()) for s in options]
    if len(labels) < 2 or not all(labels) or len(set(labels)) != len(labels):
        raise ValueError("Provide at least two distinct nonempty descriptions")
    inputs = {}
    if pixels is not None:
        inputs["rgb"] = predictor.image(pixels)
    if waveform is not None:
        inputs["audio"] = predictor.speech(waveform)
    visible = {k: {k: s} for k, s in inputs.items()}
    if len(inputs) == 2:
        visible["rgb+audio"] = inputs
    queries = [Query(h, [("text", 0)]) for h in visible.values()]
    target = torch.cat([o.latent[:, 0] for o in predictor.batch(queries)])
    gallery = (
        predictor.embed({"text": predictor.text(labels[i : i + block])})
        for i in range(0, len(labels), block)
    )
    result = nearest(target, gallery, k=min(top, len(labels)), block_size=block)
    return {
        key: [
            dict(index=i, description=options[i], cosine=score)
            for i, score in zip(ids, values, strict=True)
        ]
        for key, ids, values in zip(
            visible, result.indices.tolist(), result.scores.tolist(), strict=True
        )
    }


def run(args):
    if args.threads < 1:
        raise ValueError("--threads must be positive")
    if args.image is None and args.wav is None:
        raise ValueError("Provide --image, --wav or both")
    torch.set_num_threads(args.threads)
    options = (
        args.candidate
        if args.gallery is None
        else args.gallery.read_text(encoding="utf-8").splitlines()
    )
    predictor = Predictor.from_checkpoint(args.checkpoint, sha256=args.sha256, device=args.device)
    pixels = photo(args.image) if args.image is not None else None
    waves = [audio(path) for path in (args.wav or [])]
    output = {"sha256": args.sha256, "candidates": len(options)}
    selected = 0
    if len(waves) > 1:
        if pixels is None:
            raise ValueError("Comparing alternative recordings requires --image")
        scores = associate(
            predictor, "rgb", predictor.image(pixels), "audio", [predictor.speech(x) for x in waves]
        )
        selected = int(scores.index[0])
        output["association"] = {
            "image_to_audio": scores.forward[0].tolist(),
            "audio_to_image": scores.reverse[0].tolist(),
            "reciprocal": scores.reciprocal[0].tolist(),
            "index": selected if selected >= 0 else None,
        }
        if selected < 0:
            return {**output, "rankings": {}}
    output["rankings"] = rank(
        predictor, options, top=args.top, pixels=pixels, waveform=waves[selected] if waves else None
    )
    return output
