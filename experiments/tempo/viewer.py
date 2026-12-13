"""Build a local trajectory explorer from the published Tempo records.

One deflate stream per shape and camera keeps decompression bounded. The
discrete grade always comes from the unrounded trace. Pose data is quantized
for display. The webpage does not need network, a web server or WebGL.
"""

from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

import numpy as np

from experiments.replication.design import COUNT, errors
from experiments.transfer.design import ANGLE, HOLD, POSITION, SEEDS, STEPS, Body, Camera, planar
from experiments.transfer.records import require
from experiments.transfer.viewer import encode

from .analyze import ALL, check, decode, from_trace
from .design import ARMS, CAPS, EXTRA, ROOT, TRACES, label, load
from .statistics import grade

LENGTHS = [CAPS[-1] if a in EXTRA else STEPS for a in ALL]


def b64(data):
    return base64.b64encode(data).decode("ascii")


def board(setting, cases):
    body = Body(**setting["body"])
    cam = Camera(**setting["camera"])
    return dict(
        boxes=body.boxes.tolist(),
        com=body.com.tolist(),
        matrix=cam.projection().tolist(),
        tilt=cam.tilt,
        roll=cam.roll,
        cases=cases.astype(float).round(7).tolist(),
    )


def pack_track(cases, body, data):
    """One model fit and 40 starts. Return lossless grade flags and rounded frames."""
    pose = data["pose"]
    distance, turn = errors(cases, body, pose)
    inside = (distance <= POSITION) & (turn <= ANGLE)
    entry, hold = grade(cases, body, pose)
    bits = inside.astype(np.uint8) + 2 * data["brake"].astype(np.uint8)
    if "override" in data:
        bits += 4 * data["override"].astype(np.uint8)
    center = pose[..., :2] + planar(body.com, pose[..., 2].astype(float))
    frames = encode(np.concatenate((data["pusher"], center, pose[..., 2:]), -1))
    return frames, bits, np.stack([entry, hold], -1)


def block(frames, bits):
    """Store unsigned differences modulo 65536. Arrange channels consecutively."""
    require(frames.shape == bits.shape + (5,) and frames.dtype == np.dtype("<u2"), "Display frames")
    require(bits.dtype == np.uint8 and bits.max() <= 7, "Display flags")
    deltas = frames.copy()
    deltas[..., 1:, :] -= frames[..., :-1, :]
    raw = deltas.swapaxes(-1, -2).astype("<u2", copy=False).tobytes()
    return raw + bits.tobytes()


def pair(settings, tasks, j, fetch):
    body = Body(**settings[j]["body"])
    rows = tasks[j]
    bytecode = []
    outcomes = np.zeros((len(ALL), COUNT, len(SEEDS), 2), dtype=np.uint8)
    for a, (arm, n) in enumerate(zip(ALL, LENGTHS, strict=True)):
        xy = np.empty((COUNT, len(SEEDS), n, 5), dtype="<u2")
        flags = np.empty(xy.shape[:-1], dtype=np.uint8)
        for k, seed in enumerate(SEEDS):
            data = fetch(j, arm, seed, body, rows)
            frames, mask, grades = pack_track(rows, body, data)
            xy[:, k] = frames
            flags[:, k] = mask
            outcomes[a, :, k] = np.maximum(grades, 0)
        bytecode.append(block(xy, flags))
    raw = b"".join(bytecode)
    require(len(raw) == sum(LENGTHS) * COUNT * len(SEEDS) * 11, "Layout")
    return b64(zlib.compress(raw, level=6)), outcomes


def write(out, settings, cases, fetch, expected, *, example=False):
    require(example or expected is not None, "Compare all outcomes to published grades")
    boards = [board(s, row) for s, row in zip(settings, cases, strict=True)]
    config = dict(
        boards=boards,
        arms=list(ALL),
        lengths=LENGTHS,
        seeds=list(SEEDS),
        needed=HOLD,
        count=COUNT,
        strict=len(ARMS),
        example=example,
    )
    header = Path(__file__).with_name("viewer.html").read_text()
    start, end = header.split("__REPLAYS__")
    out.parent.mkdir(exist_ok=True, parents=True)
    events = []
    with out.open("x", encoding="utf-8") as f:
        data = json.dumps(config, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
        f.write(start.replace("__CONFIG__", data))
        for j in range(len(settings)):
            bitstream, y = pair(settings, cases, j, fetch)
            if expected is not None:
                require(
                    np.array_equal(y.transpose(1, 2, 0, 3), np.maximum(expected[j], 0)),
                    "Event mismatch",
                )
            events.append(y)
            f.write(f'<script type="application/octet-stream" id="pair-{j}">{bitstream}</script>\n')
            if (j + 1) % 20 == 0:
                print("Packed pairs", j + 1, flush=True)
        f.write(end.replace("__EVENTS__", b64(np.stack(events).tobytes())))
    print("Wrote", out, out.stat().st_size, "bytes")


def run(traces, out):
    check(traces=traces)
    settings, cases = load()
    events = decode({k: (ROOT / k).read_text() for k in ("outcomes.csv", "sensors.csv")})[0]

    def fetch(j, arm, seed, body, rows):
        path = traces / label(j, arm, seed)
        return from_trace(path, arm, rows, body)[1]

    write(out, settings, cases, fetch, events)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--traces", type=Path, default=TRACES)
    p.add_argument("--out", type=Path, default=Path("reports/Fiber-JEPA-tempo.html"))
    run(**vars(p.parse_args()))
