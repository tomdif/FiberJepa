"""Run a local batch of missing-sensor and future queries described in JSON."""

from __future__ import annotations

import json
import math
import wave
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Query, Signal
from fiber.multimodal.signals import CHANNELS, IMAGE, NUMERIC, STREAMS

from . import describe
from .predictive import Predictor
from .search import nearest

DEFAULT = Path("models/multimodal/fiber13_s0.pt")
SHA256 = "75ad8ba11c7f68990e75f2a7db3aced71c9e47cb0161af004c2ec2320c45949b"


def arguments(p):
    p.add_argument("file", type=Path, help="UTF-8 JSON request or list of requests")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT)
    p.add_argument("--sha256", default=SHA256, help="expected checkpoint SHA-256")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--top", type=int, default=3, help="maximum matches per choice list")
    p.add_argument(
        "--compact",
        action="store_true",
        help="hide embeddings when a readout or ranking is available",
    )


def _fields(obj, required, optional=()):
    if not isinstance(obj, dict) or not set(required) <= obj.keys() <= set(required) | set(
        optional
    ):
        raise ValueError(
            f"Expected fields {sorted(required)} and optional fields {sorted(optional)}"
        )


def _array(values):
    if not isinstance(values, list) or not values:
        raise ValueError("Expected a nonempty array")
    return values


def _number(v):
    return type(v) in (int, float) and -3.4e38 <= v <= 3.4e38 and math.isfinite(v)


def _matrix(rows, *, gaps, device):
    _array(rows)
    width = len(_array(rows[0]))
    if width > CHANNELS or any(not isinstance(v, list) or len(v) != width for v in rows):
        raise ValueError(f"Use a rectangular array of at most {CHANNELS} channels")
    if not all(_number(x) or (gaps and x is None) for row in rows for x in row):
        raise ValueError("Invalid reading or command")
    mask = torch.tensor([[x is not None for x in row] for row in rows], device=device)
    if not mask.any():
        raise ValueError("Omit an entirely absent stream")
    data = torch.tensor(
        [[x if x is not None else 0 for x in row] for row in rows],
        dtype=torch.float32,
        device=device,
    )
    return data[None], mask[None]


def _times(obs, count, device):
    if "times" not in obs:
        return None
    times = _array(obs["times"])
    if len(times) != count or not all(_number(t) and t <= 0 for t in times):
        raise ValueError("Use one time at or before zero per observation")
    t = torch.tensor(times, device=device, dtype=torch.float32)
    if not (t[1:] > t[:-1]).all():
        raise ValueError("Times must increase strictly")
    return t


def _path(root, name):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Expected a local filename")
    return root / name


def _camera(path, mode):
    if mode == "photo":
        return describe.photo(path)[0]
    if mode != "frame":
        raise ValueError("Camera transform must be frame or photo")
    try:
        import cv2
    except ImportError as exc:
        raise ValueError("Images require the unified extra") from exc
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    x = cv2.imdecode(data, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION) if len(data) else None
    if x is None:
        raise ValueError("Unreadable frame")
    return torch.from_numpy(
        cv2.resize(x, (64, 64), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()
    )


def _stereo(path):
    try:
        with wave.open(str(path), "rb") as f:
            if (
                f.getframerate(),
                f.getnchannels(),
                f.getsampwidth(),
                f.getnframes(),
                f.getcomptype(),
            ) != (48000, 2, 2, 19200, "NONE"):
                raise ValueError("Use exactly 400 ms of stereo 48 kHz PCM16")
            payload = f.readframes(19200)
    except (wave.Error, EOFError) as exc:
        raise ValueError("Invalid stereo WAV") from exc
    if len(payload) != 76800:
        raise ValueError("Incomplete stereo WAV")
    return (
        torch.from_numpy(np.frombuffer(payload, "<i2").reshape(-1, 2).T.astype("float32"))[None]
        / 32768
    )


def _signal(p, name, data, units, root):
    if name == "text":
        if not isinstance(data, str) or not data.strip():
            raise ValueError("Expected a nonempty UTF-8 string")
        return p.text([" ".join(data.lower().split())])
    if name == "audio":
        _fields(data, ("file", "kind"))
        path = _path(root, data["file"])
        kind = data["kind"]
        if kind == "stereo":
            return p.stereo(_stereo(path))
        if kind not in ("word", "speech"):
            raise ValueError("Audio kind must be word, speech or stereo")
        pcm = describe.audio(path)
        return p.word(pcm) if kind == "word" else p.speech(pcm)
    if name in IMAGE:
        _fields(data, ("files",), ("times", "transform"))
        mode = data.get("transform", "frame")
        frames = [_camera(_path(root, k), mode) for k in _array(data["files"])]
        times = _times(data, len(frames), p.device)
        return Signal(torch.stack(frames)[None].to(p.device), times=times)
    if name not in NUMERIC:
        raise ValueError("Unknown stream")
    _fields(data, ("values",), ("times",))
    x, mask = _matrix(data["values"], gaps=True, device=p.device)
    if name != "action":
        if units is None:
            raise ValueError("Specify calibration or explicitly use standardized values")
        if units != "standardized":
            cal = p.calibration[units]
            if name not in cal.stats:
                raise ValueError(f"No {name} calibration for {units}")
            x = cal.normalize(name, x)
    x = x.masked_fill(~mask, 0.0)
    return Signal(x, mask.any(-1), _times(data, x.size(1), p.device), mask)


def _history(p, d, units, root):
    if not isinstance(d, dict) or not d or set(d) - set(STREAMS):
        raise ValueError("Supply one or more recognized sensors")
    return {k: _signal(p, k, v, units, root) for k, v in d.items()}


def _query(p, d, root):
    _fields(d, ("history", "requests"), ("calibration", "plan", "cue", "choices"))
    units = d.get("calibration")
    if "calibration" in d and (
        not isinstance(units, str) or units != "standardized" and units not in p.calibration
    ):
        raise ValueError("Unknown calibration")
    history = _history(p, d["history"], units, root)
    targets = []
    for item in _array(d["requests"]):
        if (
            not isinstance(item, list)
            or len(item) != 2
            or item[0] not in STREAMS
            or type(item[1]) is not int
            or not 0 <= item[1] <= p.model.config.max_steps
        ):
            raise ValueError(
                "Requests are [sensor, nonnegative integer offset] pairs within the model horizon"
            )
        targets.append(tuple(item))
    plan = None
    if "plan" in d:
        plan = _matrix(d["plan"], gaps=False, device=p.device)[0]
    cue = p.embed(_history(p, d["cue"], units, root)) if "cue" in d else None
    choices = d.get("choices", {})
    if not isinstance(choices, dict) or set(choices) - {name for name, _ in targets}:
        raise ValueError("Choices must be keyed by a requested sensor")
    galleries = {}
    for name, options in choices.items():
        items = _array(options)
        if name == "text":
            if not all(isinstance(x, str) and x.strip() for x in items):
                raise ValueError("Expected nonempty text choices")
            lines = [" ".join(x.lower().split()) for x in items]
            if len(lines) != len(set(lines)):
                raise ValueError("Repeated text choice")
            galleries[name] = p.embed({"text": p.text(lines)})
        else:
            galleries[name] = torch.cat(
                [p.embed({name: _signal(p, name, x, units, root)}) for x in items]
            )
    return Query(history, targets, plan, cue=cue), galleries


def _physical(p, query, units, name, values):
    if name not in ("state", "touch"):
        return {}
    if units in p.calibration and name in p.calibration[units].stats:
        cal = p.calibration[units]
        size = len(cal.stats[name][0])
        return {"values": cal.native(name, values[:size]).tolist(), "units": "native"}
    if units == "standardized" and name in query.history:
        size = query.history[name].values.size(-1)
        return {"values": values[:size].tolist(), "units": units}
    return {}


@torch.inference_mode()
def forecast(p: Predictor, data, *, root=Path("."), top=3, compact=False):
    """Read explicitly supplied observations. Never pass the gallery to the query."""
    if type(top) is not int or top < 1:
        raise ValueError("top must be positive")
    rows = [data] if isinstance(data, dict) else _array(data)
    prepared = [_query(p, d, Path(root)) for d in rows]
    forecasted = p.batch([q for q, _ in prepared])
    output = []
    for d, (q, galleries), pred in zip(rows, prepared, forecasted, strict=True):
        units = d.get("calibration")
        result = []
        for i, (name, h) in enumerate(q.requests):
            z = pred.latent[0, i]
            entry = _physical(p, q, units, name, pred.values[0, i])
            if name in galleries:
                gallery = galleries[name]
                rank = nearest(z, gallery, k=min(top, len(gallery)))
                entry["matches"] = [
                    dict(index=j, cosine=v)
                    for j, v in zip(rank.indices.tolist(), rank.scores.tolist(), strict=True)
                ]
            if not compact or not entry:
                entry["embedding"] = z.tolist()
            result.append(dict(sensor=name, offset=h, **entry))
        output.append(dict(calibration=units, forecasts=result))
    return dict(sha256=p.info["sha256"], parameters=p.info["count"], rows=output)


def _unique(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return fields


def run(args):
    if args.threads <= 0:
        raise ValueError("Thread count must be positive")
    torch.set_num_threads(args.threads)
    data = json.loads(args.file.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    p = Predictor.from_checkpoint(args.checkpoint, sha256=args.sha256, device=args.device)
    return forecast(p, data, root=args.file.parent, top=args.top, compact=args.compact)
