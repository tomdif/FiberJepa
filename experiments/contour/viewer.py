"""Build an offline viewer from verified command traces and true simulator poses."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from experiments.replication.design import COUNT, GROUPS, errors
from experiments.transfer.design import HOLD, SEEDS, STEPS, Body, Camera, attainment, planar
from experiments.transfer.records import require
from experiments.transfer.viewer import encode, flags

from .analyze import check, decode, names
from .design import PANELS, ROOT, TRACES, key, load


def track(cases, body, pose, pusher):
    distance, angle = errors(cases, body, pose)
    mask = flags(distance, angle)
    first, end = attainment(distance, angle)
    center = pose[..., :2] + planar(body.com, pose[..., 2])
    path = np.concatenate([pusher, center, pose[..., 2:]], axis=-1)
    return encode(path), mask, first, end


def pack(root, panel):
    settings, cases = load(panel)
    arms = PANELS[panel]
    shape = (GROUPS, COUNT, len(SEEDS), len(arms))
    data = np.empty((*shape, STEPS, 5), dtype="<u2")
    states = np.empty(shape, dtype="<u4")
    entry, hold, *_ = decode(panel, {f: (ROOT / f).read_text() for f in names(panel)})
    boards = []
    for j, s in enumerate(settings):
        body = Body(**s["body"])
        boards.append(
            dict(
                boxes=body.boxes.tolist(),
                com=body.com.tolist(),
                matrix=Camera(**s["camera"]).projection().tolist(),
                roll=s["camera"]["roll"],
                tilt=s["camera"]["tilt"],
            )
        )
        for k, seed in enumerate(SEEDS):
            for m, arm in enumerate(arms):
                idx = (j, slice(None), k, m)
                leaf = root / key(panel, j, arm, seed) / "trajectory.npz"
                with np.load(leaf, allow_pickle=False) as t:
                    frames, bits, first, end = track(
                        cases[j], body, t["pose"].astype(float), t["pusher"]
                    )
                require(
                    np.array_equal(first, entry[idx]) and np.array_equal(end, hold[idx]), str(leaf)
                )
                data[idx] = frames
                states[idx] = bits
    return data, dict(
        arms=list(arms),
        boards=boards,
        cases=cases.reshape(-1, 2, 5).tolist(),
        inside=states.ravel().tolist(),
        entry=entry.ravel().tolist(),
        hold=hold.ravel().tolist(),
    )


def render(panels):
    config = dict(
        groups=GROUPS, count=COUNT, seeds=list(SEEDS), steps=STEPS, needed=HOLD, panels={}
    )
    leaves = []
    n = 0
    for name, (frames, info) in panels.items():
        size = GROUPS * COUNT * len(SEEDS) * len(info["arms"])
        require(
            frames.shape == (GROUPS, COUNT, len(SEEDS), len(info["arms"]), STEPS, 5), "Trace shape"
        )
        require(all(len(info[k]) == size for k in ("inside", "entry", "hold")), "Grade shape")
        config["panels"][name] = dict(**info, offset=n)
        leaves.append(np.ascontiguousarray(frames, dtype="<u2").tobytes())
        n += size
    raw = base64.b64encode(b"".join(leaves)).decode("ascii")
    payload = json.dumps(config, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    return template.replace("__INPUT__", payload).replace("__FRAMES__", raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--traces", type=Path, default=TRACES)
    p.add_argument("--out", type=Path, default=Path("reports/Fiber-JEPA-contour.html"))
    args = p.parse_args()
    check(traces=args.traces)
    html = render({name: pack(args.traces, name) for name in PANELS})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        f.write(html)
    print("Wrote", args.out)


if __name__ == "__main__":
    main()
