"""Show the first registered task from the controller's perspective."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from experiments.replication.design import COUNT, Body, Camera, errors
from experiments.transfer.design import ANGLE, POSITION, SEEDS, STEPS, attainment
from experiments.transfer.records import digest, read, require, sha
from experiments.transfer.run import replay
from experiments.transfer.scene import Renderer, Simulator

from .analyze import REGISTERED
from .design import TRACES, key, load


def encode(rgb):
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    require(ok, "PNG encoding failed")
    return "data:image/png;base64," + base64.b64encode(buf).decode("ascii")


@torch.no_grad()
def data(traces):
    settings, tasks = load("fresh")
    s, cases = settings[0], tasks[0]
    b = Body(**s["body"])
    sim = Simulator(b, COUNT, "cuda")
    canvas = Renderer(b, Camera(**s["camera"]), "cuda")
    p0, v0, q0 = sim.scene(cases[:, 0])
    pg, _, qg = sim.scene(cases[:, 1])
    first = canvas.render(p0, q0)
    goal = canvas.render(pg, qg)
    fields = {"goal": encode(goal[0].cpu().numpy())}
    for arm in ("contour", "legacy"):
        leaf = traces / key("fresh", 0, arm, SEEDS[0])
        log = read(leaf / "receipt.json")
        path = leaf / "trajectory.npz"
        require(sha(path) == log["trajectory"] and log["registry"] == REGISTERED, "Receipt")
        require(
            digest(first) == log["raw"]["start"] and digest(goal) == log["raw"]["goal"], "Images"
        )
        with np.load(path, allow_pickle=False) as f:
            record = dict(f)
        replay(sim, cases, record)
        dist, angle = errors(cases, b, record["pose"])
        entry, hold = attainment(dist, angle)
        require(
            entry.tolist() == log["outcome"]["first"] and hold.tolist() == log["outcome"]["hold"],
            "Grades",
        )
        p = torch.as_tensor(record["pusher"][0], device="cuda")
        q = torch.as_tensor(record["pose"][0], device="cuda")
        rgb = torch.cat([first[:1], canvas.render(p, q)]).cpu().numpy()
        ok = (dist[0] <= POSITION) & (angle[0] <= ANGLE)
        init_d = np.linalg.norm(cases[0, 0, 2:4] - cases[0, 1, 2:4])
        init_a = abs(np.angle(np.exp(1j * float(cases[0, 0, 4] - cases[0, 1, 4]))))
        fields[arm] = dict(
            frames=[encode(x) for x in rgb],
            distance=np.r_[init_d, dist[0]].round(2).tolist(),
            angle=np.degrees(np.r_[init_a, angle[0]]).round(2).tolist(),
            ok=[False, *ok.tolist()],
            entry=int(entry[0]),
            hold=int(hold[0]),
        )
        require(len(rgb) == STEPS + 1, "Frame count")
    require(
        (fields["contour"]["entry"], fields["contour"]["hold"]) == (14, 23), "Contour annotation"
    )
    require((fields["legacy"]["entry"], fields["legacy"]["hold"]) == (22, -1), "Legacy annotation")
    return fields


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, default=TRACES)
    parser.add_argument("--output", type=Path, default=Path("reports/Fiber-JEPA-first-puzzle.html"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    raw = json.dumps(data(args.traces), separators=(",", ":"), allow_nan=False)
    text = (
        raw
        if args.json
        else Path(__file__).with_name("example.html").read_text().replace("__EXAMPLE__", raw)
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(text)
    print("Replayed, checked and exported", args.output)
