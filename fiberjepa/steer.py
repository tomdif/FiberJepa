"""Apply a user or agent timing edit to a fixed, predicted TwoRoom route."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .describe import DEFAULT, audio
from .forecast import _unique
from .modifier import Readout, listen
from .predictive import Predictor
from .steering import CHECKPOINT, DIRECTIONS, Edit, route_scores, timed_commands

WEIGHTS = Path("models/multimodal/modifiers/balanced.pt")
READOUT = "6a07d5cc7655294ce3121eedd1d654eb3827bd52b85295ef202a5d9e365df359"
DEMO = Path("results/multimodal/modifiers/dev/rooms.npz")


def arguments(parser):
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT)
    parser.add_argument("--readout", type=Path, default=WEIGHTS)
    parser.add_argument("--goal", choices=DIRECTIONS, required=True)
    parser.add_argument("--room", type=int, default=0, help="development fixture, 0 to 31")
    parser.add_argument(
        "--door", type=int, choices=(0, 1), default=0, help="development camera variant"
    )
    parser.add_argument("--image", type=Path, help="custom 64 x 64 TwoRoom frame")
    parser.add_argument(
        "--xy", nargs=2, type=float, help="measured position in the custom frame's world"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--request", help="written timing request")
    group.add_argument("--wav", type=Path, help="16 kHz mono 16-bit PCM recording")
    group.add_argument(
        "--edit", help='validated JSON tool input, e.g. {"pace":"normal","steady":true}'
    )


def scene(args):
    if (args.xy is None) != (args.image is None):
        raise ValueError("Provide both a camera frame and a measured position")
    if args.image is not None:
        try:
            import cv2
        except ImportError as exc:
            raise ValueError("Image input requires the unified extra") from exc
        frame = cv2.imread(str(args.image), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if frame is None or frame.shape != (64, 64, 3):
            raise ValueError("Expected one 64 x 64 TwoRoom camera frame")
        if not all(0 <= x < 224 for x in args.xy):
            raise ValueError("Measured position is outside the board")
        return frame[:, :, ::-1].copy(), np.asarray(args.xy, dtype=np.float32)
    if not 0 <= args.room < 32:
        raise ValueError("Expected fixture index from 0 through 31")
    with np.load(DEMO, allow_pickle=False) as cases:
        return cases["images"][args.room, args.door], cases["xy"][args.room, 0, args.door, 0, 0, 0]


def apply(scores, edit):
    """Return a JSON-compatible record. Only one integer and two fields reach retiming."""
    scores = np.asarray(scores)
    if scores.shape != (8,) or not np.isfinite(scores).all():
        raise ValueError("Expected eight finite route scores")
    route = int(scores.argmax())
    commands = timed_commands(route, edit)
    return dict(
        route=route,
        route_scores=scores.tolist(),
        edit=edit.to_dict(),
        ticks=len(commands),
        commands=commands.tolist(),
        command_sum=commands.sum(0).tolist(),
    )


def run(args):
    torch.set_num_threads(2)
    image, position = scene(args)
    predictor = Predictor.from_checkpoint(args.checkpoint, sha256=CHECKPOINT)
    scores = route_scores(predictor, image[None], position[None], [args.goal])[0].cpu().numpy()
    if args.edit is not None:
        edit = Edit.from_dict(json.loads(args.edit, object_pairs_hook=_unique))
        source = "structured"
    else:
        head = Readout.restore(args.readout, sha256=READOUT)
        waveform = None if args.wav is None else audio(args.wav)[0]
        edit = listen(predictor, head, text=args.request, waveform=waveform)
        source = "audio" if waveform is not None else "text"
    return dict(
        simulation="TwoRoom",
        executed=False,
        goal=args.goal,
        position=position.tolist(),
        checkpoint=CHECKPOINT,
        source=source,
        readout=None if source == "structured" else READOUT,
        **apply(scores, edit),
    )
