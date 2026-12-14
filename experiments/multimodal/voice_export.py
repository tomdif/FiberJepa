"""Build a self-contained, offline viewer from the released TwoRoom experiment."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import struct
import zlib
from pathlib import Path

import numpy as np

from . import audit, scores, speech_control, speech_world, tables
from .download import digest
from .robot_data import ensure

ROOT = Path("viewer/listen")
OUTPUT = Path("output/visualizations/Fiber-JEPA-listen.html")


def camera(x):
    """Losslessly wrap the original 64 x 64 bytes as a standard RGB PNG."""
    ensure(x.shape == (64, 64, 3) and x.dtype == np.uint8, "Wrong view")

    def chunk(kind, contents):
        return (
            struct.pack(">I", len(contents))
            + kind
            + contents
            + struct.pack(">I", zlib.crc32(kind + contents))
        )

    raw = b"".join(b"\x00" + line.tobytes() for line in x)
    packet = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">2I5B", 64, 64, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(packet).decode("ascii")


def check(data, world):
    ensure(speech_control.summary(data) == world["stats"], "Different aggregate scores")
    for k in speech_control.METHODS:
        value = data[k + "_scores"]
        ensure(
            value.shape == (256, 2, 2, 8) and np.array_equal(value.argmax(-1), data[k + "_choice"]),
            "Wrong chosen action",
        )


def layout(paths):
    canonical = speech_world.programs()
    ok = (paths[:, None] == canonical[None]).all((-1, -2))
    ensure((ok.sum(0) == 1).all() and (ok.sum(1) == 1).all(), "Unknown program")
    return ok.argmax(-1).tolist()


def export():
    name = tables.BASE
    meta, data = scores.rooms(name, "test", tables.identity(name))
    check(data, meta)
    rooms = audit.arrays(audit.ROOT / "rooms" / "test.npz")
    entries = []
    for i in range(meta["groups"]):
        room = dict(
            cameras=[camera(v) for v in rooms["images"][i]],
            start=rooms["state"][i].tolist(),
            plans=layout(rooms["plan"][i]),
            trace=rooms["trajectory"][i].tolist(),
            doors=rooms["doors"][i].tolist(),
            word=rooms["label"][i].tolist(),
            clips=data["utterance"][i].tolist(),
            goals=rooms["goal"][i].tolist(),
            cross=int(rooms["cross"][i].argmax()),
            recognized=data["recognized"][i, 0].astype(int).tolist(),
            scores={k: data[k + "_scores"][i].tolist() for k in speech_control.METHODS},
        )
        entries.append(room)
    return dict(
        weights=meta["model"],
        rooms=meta["world"],
        results=meta["file"],
        radius=speech_world.RADIUS,
        commands=speech_world.programs().astype(int).tolist(),
        summary=meta["stats"],
        entries=entries,
    )


def build(out):
    page = (ROOT / "index.html").read_text()
    payload = json.dumps(export(), allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    for k, text in {
        "DATA": payload,
        "JS": (ROOT / "listen.js").read_text(),
        "CSS": (ROOT / "listen.css").read_text(),
    }.items():
        tag = "__" + k + "__"
        ensure(page.count(tag) == 1, "Template")
        page = page.replace(tag, text)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page)
    print(out, out.stat().st_size, digest(out))


def verify_browser(filename):
    """Compare the browser's decoded decisions, sensor bytes and trajectories to the ledgers."""
    result = audit.record(filename)
    name = tables.BASE
    meta, data = scores.rooms(name, "test", tables.identity(name))
    check(data, meta)
    rooms = audit.arrays(audit.ROOT / "rooms" / "test.npz")

    def hashed(x):
        return hashlib.sha256(x.tobytes()).hexdigest()

    expected = {k: hashed(rooms[k].astype("<f4")) for k in ("plan", "goal", "trajectory")}
    expected["images"] = hashed(rooms["images"])
    for k in speech_control.METHODS:
        expected[k] = hashed(data[k].astype(np.uint8))
        expected[k + "_choice"] = hashed(data[k + "_choice"])
        expected[k + "_scores"] = hashed(data[k + "_scores"].astype("<f4"))
    ensure(expected == result, "Browser replay differs from archived run")
    print(
        "Verified",
        len(expected),
        "digests for",
        meta["decisions"],
        "decisions and",
        len(speech_control.METHODS),
        "input conditions",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUTPUT)
    p.add_argument("--verify", type=Path)
    a = p.parse_args()
    if a.verify:
        verify_browser(a.verify)
    else:
        build(a.out)
