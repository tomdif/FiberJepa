"""Compare action sequences from one shared measurement or several JSON scenes."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from . import forecast as io
from .instruments import load_system, preserve_layout
from .kinematics import ACTUATORS, HORIZON
from .motor import Observation

DEFAULT = Path("models/multimodal/fiber13_motor_s0.pt")
SHA256 = "5520798924e0fd4c9e288812b6db7ecdfaaf4fe62c4a3c7800655fe4fde20555"


def arguments(p):
    p.add_argument(
        "file", type=Path, help="UTF-8 JSON with current readings and one or more candidate plans"
    )
    p.add_argument("--checkpoint", type=Path, default=DEFAULT)
    p.add_argument("--sha256", default=SHA256, help="expected system SHA-256")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--last", action="store_true", help="report the last measurement only")
    p.add_argument(
        "--embedding", action="store_true", help="include the predicted terminal embedding"
    )


@torch.inference_mode()
def compare(model, data, *, root=Path("."), last=False, embedding=False):
    """Cache a read-only observation once, then branch into multiple equal-length plans."""
    io._fields(data, ("calibration", "state", "previous", "plans"), ("touch", "frame"))
    name = data["calibration"]
    if not isinstance(name, str) or name not in ACTUATORS:
        raise ValueError("Unknown motor calibration")
    dev = next(model.parameters()).device
    state, seen = io._matrix([data["state"]], gaps=True, device=dev)
    previous = io._matrix(data["previous"], gaps=False, device=dev)[0]
    frame = touch = None
    if "touch" in data:
        touch = io._matrix([data["touch"]], gaps=False, device=dev)[0][:, 0]
    if "frame" in data:
        frame = io._camera(io._path(Path(root), data["frame"]), "frame")[None].to(dev)
    plans = [io._matrix(plan, gaps=False, device=dev)[0] for plan in io._array(data["plans"])]
    steps = plans[0].size(1)
    if not 1 <= steps <= HORIZON or any(z.shape != (1, steps, ACTUATORS[name]) for z in plans):
        raise ValueError(
            "Expected equal-length plans of one to eight commands in the specified schema"
        )
    u = torch.cat(plans)
    view = model.encode(name, state[:, 0], previous, visible=seen[:, 0], touch=touch, frame=frame)
    calibration = model.calibration[name].stats
    contact = "not_in_schema"
    if "touch" in calibration:
        contact = "measured" if touch is not None else "missing_training_mean"
        if touch is None:
            view = preserve_layout(view, len(calibration["touch"][0]))
    values = []
    width = state.size(2)
    for seq in u.split(256):
        obs = Observation(*(x.expand(len(seq), *x.shape[1:]) for x in view))
        change, z = model.motor(obs, seq)
        pos = model.calibration[name].native(
            "state", view.state[:, None, :width] + change[:, :, :width]
        )
        if not (torch.isfinite(pos).all() and torch.isfinite(z).all()):
            raise ValueError("Nonfinite prediction")
        mask = seen[0, 0].tolist()
        for x, code in zip(pos, z, strict=True):
            out = [[v if k else None for v, k in zip(row, mask, strict=True)] for row in x.tolist()]
            record = {"final": out[-1]} if last else {"states": out}
            if embedding:
                record["embedding"] = code.tolist()
            values.append(record)
    return dict(calibration=name, touch=contact, steps=steps, plans=values)


def run(a):
    if a.threads <= 0:
        raise ValueError("Thread count must be positive")
    if a.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    torch.set_num_threads(a.threads)
    data = json.loads(a.file.read_text(encoding="utf-8"), object_pairs_hook=io._unique)
    rows = [data] if isinstance(data, dict) else io._array(data)
    model = load_system(a.checkpoint, sha256=a.sha256, device=a.device)
    output = [
        compare(model, d, root=a.file.parent, last=a.last, embedding=a.embedding) for d in rows
    ]
    return dict(sha256=a.sha256, parameters=sum(p.numel() for p in model.parameters()), rows=output)
