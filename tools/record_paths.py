"""Execute the diagram's actual commands in JEPA Dojo at 100 Hz on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from tools.plot_paths import prediction

OUTPUT = Path("benchmarks/illustration/motion.json")
NAMES = ("Upper arc", "Straight", "Lower arc")


def to_table(x):
    """Map 224 px camera coordinates to 512 px physical coordinates."""
    return (x + 0.5) * (512 / 224) - 0.5


@torch.no_grad()
def record(checkpoint, source):
    settings = json.loads(Path("benchmarks/pusht-pro/lock.json").read_text())
    simulator = source / "jepa_dojo/pusht_pro/sim.py"
    if hashlib.sha256(simulator.read_bytes()).hexdigest() != settings["upstream"]["sim.py"]:
        raise ValueError("Simulator does not match the model's registry")
    sys.path.insert(0, str(source.resolve()))
    from jepa_dojo.pusht_pro import sim

    if Path(sim.__file__).resolve() != simulator.resolve():
        raise ValueError("Loaded a different simulator")
    torch.set_num_threads(1)
    z, actions, path, predicted = prediction(checkpoint)
    length = actions.shape[1]
    # Rows 0–2 run without contact. Rows 3–5 put a T on the same table.
    engine = sim.PushTSim(6, device="cpu")
    xy = to_table(z[0, :2])
    com = to_table(z[0, 2:4])
    origin = torch.cat((com - engine.com_local, torch.zeros(1)))
    parked = torch.tensor([402.0, 35.0, 0.0])
    objects = torch.stack([parked] * 3 + [origin] * 3)
    state = engine.make_state(xy.expand(6, -1), objects)
    frames = []

    def capture():
        p = state.pusher_pos
        pose = state.block_pose
        if not torch.equal(pose[:3], objects[:3]):
            raise ValueError("Unexpected contact during free motion")
        frames.append(torch.cat((p[:3], p[3:], engine.com_world(pose[3:]), pose[3:, 2:]), 1))

    capture()
    for i in range(length):
        u = actions[:, i].repeat(2, 1)
        # Log the ten frames inside PushTSim.step and check the exact public step output.
        expected = engine.step(state, u)
        target = state.pusher_pos + u * sim.ACTION_SCALE
        for _ in range(sim.SUBSTEPS):
            state = engine._substep(state, target)
            capture()
        for field in ("pusher_pos", "pusher_vel", "block_pose"):
            if not torch.equal(getattr(state, field), getattr(expected, field)):
                raise ValueError("Simulator substeps diverged from its public step")
    traces = torch.stack(frames, 1)
    aim = to_table(path[:, -1])
    torch.testing.assert_close(aim, aim[:1].expand(3, -1), rtol=0, atol=0.0001)
    rollouts = torch.cat(
        (to_table(predicted[..., :4]), torch.atan2(predicted[..., 5:6], predicted[..., 4:5])), dim=2
    )
    return dict(
        seed=0,
        checkpoint=settings["models"][0]["sha"],
        simulator=settings["upstream"]["sim.py"],
        units="Table pixels, clockwise radians, seconds",
        dt=sim.DT,
        commands=length,
        substeps=sim.SUBSTEPS,
        nominal_end=aim[0].tolist(),
        frames=["free_x", "free_y", "pusher_x", "pusher_y", "center_x", "center_y", "yaw"],
        forecast=["pusher_x", "pusher_y", "center_x", "center_y", "yaw"],
        trials=[
            dict(
                route=label,
                actions=actions[i].tolist(),
                free=to_table(path[i]).tolist(),
                forecast=rollouts[i].tolist(),
                frames=traces[i].tolist(),
            )
            for i, label in enumerate(NAMES)
        ],
    )


def verify(result):
    if result["commands"] != 14 or result["substeps"] != 10 or result["dt"] != 0.01:
        raise ValueError("Timebase")
    if [trial["route"] for trial in result["trials"]] != list(NAMES):
        raise ValueError("Route labels")
    frames = np.asarray([r["frames"] for r in result["trials"]])
    if frames.shape != (3, 141, 7) or not np.isfinite(frames).all():
        raise ValueError("Invalid trajectory")
    np.testing.assert_array_equal(frames[:, 0], np.tile(frames[0, 0], (3, 1)))
    actions = np.array([p["actions"] for p in result["trials"]])
    if actions.shape != (3, 14, 2) or np.max(np.abs(actions)) > 1 or not np.isfinite(actions).all():
        raise ValueError("Action stream")
    free = np.array([p["free"] for p in result["trials"]])
    np.testing.assert_allclose(
        free[:, -1], np.tile(result["nominal_end"], (3, 1)), rtol=0, atol=1e-4
    )
    forecast = np.array([p["forecast"] for p in result["trials"]])
    if forecast.shape != (3, 14, 5) or not np.isfinite(forecast).all():
        raise ValueError("Invalid forecast")
    return frames


def compare(reference, rerun):
    verify(reference)
    verify(rerun)
    for k, v in reference.items():
        if k != "trials" and k != "nominal_end" and rerun[k] != v:
            raise ValueError(k)
    for a, b in zip(reference["trials"], rerun["trials"], strict=True):
        for field in ("actions", "frames", "free", "forecast"):
            np.testing.assert_allclose(a[field], b[field], rtol=0, atol=0.002)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--simulator", type=Path, default=Path("research/jepa-dojo"))
    p.add_argument("--checkpoint", type=Path, default=Path("models/pro_0.pt"))
    p.add_argument(
        "--out", type=Path, help="Export to a new file instead of checking the published one"
    )
    a = p.parse_args()
    data = record(a.checkpoint, a.simulator)
    frames = verify(data)
    if a.out:
        with a.out.open("x") as f:
            json.dump(data, f, allow_nan=False, separators=(",", ":"))
            f.write("\n")
    else:
        compare(json.loads(OUTPUT.read_text()), data)
    print("Verified three paired free and contact replays at 100 Hz.")
    for row, points in zip(data["trials"], frames, strict=True):
        moved = np.linalg.norm(points[:, 4:6] - points[0, 4:6], axis=1)
        print(
            row["route"],
            "travel",
            round(moved[-1], 2),
            "turn",
            round(np.rad2deg(points[-1, 6]), 2),
            "first movement",
            int(np.flatnonzero(moved > 0.001)[0]) / 100,
        )
