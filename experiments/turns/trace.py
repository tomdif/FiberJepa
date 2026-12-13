"""Post-run audit of visual motion prediction on the practice starts.

Feed the recorded commands back through the RGB interface. Never fit to
these examples. All alternative box encodings predict the very same moves
of the reference controller from the same measured image features.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from experiments.orbit.evaluate import batch
from experiments.paarbench.frozen import BASE
from fiber.orbit.reposition import Rim

from .geometry import Corrected, divide, gains
from .run import OUT
from .segments import N, sets, short


class Probe:
    def __init__(self, root, tag):
        self.tag = tag
        self.paths = [root / short(n, j, 0) for n, j in sets("practice")]
        self.policy = Rim(fit=0, device="cpu", graph=False)
        self.corrected = Corrected(self.policy.model)
        self.records = []

    def reset(self, start, goal):
        p = self.policy
        p.reset(start, goal)
        self.data = []
        path = self.paths[len(self.records)]
        rows = json.loads(path.read_text())["rows"]
        self.controls = np.array([r["commands"] for r in rows], dtype=np.float32)
        self.boxes = np.stack([p.boxes, divide(p.boxes), divide(p.boxes, True)])
        self.corrected.calibration(gains(p.boxes))
        self.choices = torch.tensor(self.boxes, dtype=torch.float32)

    @torch.no_grad()
    def act(self, current):
        p = self.policy
        x, g = p.observe(current)
        action = self.controls[:, p.tick].copy()
        start = torch.as_tensor(x, dtype=torch.float32)
        u = torch.as_tensor(action)
        predictions = []
        for rect in self.choices.unbind(0):
            predictions.append(p.model.advance(start, u, rect)[0].numpy())
        predictions.append(self.corrected.advance(start, u, self.choices[1])[0].numpy())
        # Apply the same predicted unwrap and position prior used by Rim.
        next_pose = predictions[0 if self.tag == "rim" else -1]
        theta = np.arctan2(next_pose[:, 5], next_pose[:, 4])
        for i, tr in enumerate(p.tracks):
            delta = (float(theta[i]) - tr.phase + np.pi) % (2 * np.pi) - np.pi
            tr.phase += np.clip(delta, -1.22, 1.22)
            tr.origin = next_pose[i, 2:4].copy()  # The two practice families have centered origins.
        self.offset = p.offset
        self.data.append(
            dict(
                x=x,
                g=g,
                pred=np.stack(predictions, 1),
                offset=p.offset.copy(),
                reposition=p.move.copy(),
            )
        )
        p.p = p.p + 100 * p.response[0, 0] * action + p.response[1, 0] * p.v
        p.v = 100 * p.response[0, 1] * action + p.response[1, 1] * p.v
        p.tick += 1
        if p.tick == 100:
            data = {k: np.stack([q[k] for q in self.data], 1) for k in self.data[0]}
            self.records.append(dict(**data, label=p.labels, boxes=self.boxes[0]))
        return action


def trace(tag="rim", root=OUT):
    directory = root / "practice" / tag
    probe = Probe(directory, tag)
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(BASE.resolve()), str(Path.cwd())]),
        "SDL_VIDEODRIVER": "dummy",
        "PYGAME_HIDE_SUPPORT_PROMPT": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    with tempfile.TemporaryDirectory() as tmp:
        args = [
            ".venv/bin/python",
            "-m",
            "experiments.turns.simulator",
            "practice",
            "--fit",
            "0",
            "--tag",
            tag,
            "--out",
            tmp,
        ]
        with subprocess.Popen(
            args, cwd=BASE, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env
        ) as sim:
            try:
                batch(sim, N, probe)
                if sim.wait() != 0:
                    raise RuntimeError("Replaying images failed")
            except BaseException:
                sim.terminate()
                raise
        for path in probe.paths:
            if (Path(tmp) / path.name).read_bytes() != path.read_bytes():
                raise ValueError("Commands, grades or image hashes changed")
    arrays = {k: np.concatenate([a[k] for a in probe.records]) for k in probe.records[0]}
    folder = Path("artifacts/turns")
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / (tag + ".npz")).open("wb") as f:
        np.savez_compressed(f, **arrays)
    print("Observed labels", np.bincount(arrays["label"]))


if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument("tags", nargs="+", choices=("rim", "inertia"))
    for tag in parser.parse_args().tags:
        trace(tag)
