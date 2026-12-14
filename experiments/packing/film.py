"""Render actual command histories from the first tight 16-cube reset."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from . import protocol as p
from . import trial

WIDTH = 960
HEIGHT = 720
FPS = 30
TASK = 3
GROUP = 42
INDEX = 0
COUNT = 16
ARMS = ("fiber", "legacy")
DIR = Path("artifacts/packing-film")


def project(camera, position):
    center, forward, up, focal = camera
    point = position - center
    z = point @ forward
    p.check(z > 0, "Behind camera")
    return [
        int(round(WIDTH / 2 + focal * (point @ np.cross(forward, up)) / z)),
        int(round(HEIGHT / 2 - focal * (point @ up) / z)),
    ]


def frame_basis(renderer):
    cameras = renderer.scene.camera
    center = np.mean([c.pos for c in cameras], axis=0)
    cam = cameras[0]
    f = HEIGHT * cam.frustum_near / (cam.frustum_top - cam.frustum_bottom)
    return center, cam.forward.copy(), cam.up.copy(), f


def capture(arm):
    import mujoco as mj

    trial.verify()
    key = (arm, COUNT, GROUP, TASK, "evaluation")
    data, meta = trial.read(key)
    n = INDEX
    commands = trial.split_arrays(data, "actions", "length")[n]
    choices = trial.split_arrays(data, "selection", "length")[n]
    moves = trial.split_arrays(data, "moves", "n_moves")[n]
    env = p.make(COUNT)
    x, g = p.reset(env, COUNT, int(data["seed"][n]), TASK)
    np.testing.assert_array_equal(x, data["initial"][n])
    np.testing.assert_array_equal(g, data["goal"][n])
    e = env.unwrapped
    m = e._model
    state = e._data
    # Only change rendering parameters. The terminal state digest is
    # checked after the last command, alongside the exact first hit.
    m.vis.global_.offwidth = WIDTH
    m.vis.global_.offheight = HEIGHT
    m.vis.quality.offsamples = 4
    m.vis.quality.shadowsize = 2048
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.azimuth = 164
    camera.elevation = -51
    camera.lookat[:] = [0.425, 0, 0.064]
    camera.distance = 0.919
    out = DIR / arm
    encoder = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-video_size",
        f"{WIDTH}x{HEIGHT}",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-crf",
        "16",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-g",
        str(FPS),
        "-movflags",
        "+faststart",
        str(out.with_suffix(".mp4")),
    ]
    timeline = []
    missed = []
    with (
        mj.Renderer(m, height=HEIGHT, width=WIDTH) as renderer,
        subprocess.Popen(encoder, stdin=subprocess.PIPE) as child,
    ):
        for j in range(len(commands) + 1):
            if j:
                x, ok, stop = p.step(env, commands[j - 1].copy())
                p.check(stop == (j == len(commands)), "Different termination")
            renderer.update_scene(state, camera=camera)
            frame = renderer.render()
            child.stdin.write(frame.tobytes())
            basis = frame_basis(renderer)
            k = int(np.searchsorted(moves[:, 0], max(0, j - 1), side="right") - 1)
            phase = int(choices[j - 1, 0]) if j else 0
            if phase == trial.STAGES.index("recover") and (
                not timeline or timeline[-1][1] != phase
            ):
                missed.append(j)
            placed = int(sum(e._compute_successes()))
            if k >= 0:
                active = int(moves[k, 1])
                source = state.joint(f"object_joint_{active}").qpos[:3]
                a = project(basis, source)
                b = project(basis, moves[k, 6:9])
                temp = int(moves[k, 2])
            else:
                active = -1
                a = b = [0, 0]
                temp = 0
            timeline.append([placed, phase, k + 1, active, temp, len(missed), *a, *b])
            if not j % 500:
                print(arm, j, placed, len(missed), flush=True)
        child.stdin.close()
        p.check(child.wait() == 0, "Failed to encode")
    env.close()
    p.check(ok == data["solved"][n] and p.key(x) == p.key(data["end"][n]), "Trajectory changed")
    p.check(len(missed) == data["misses"][n], "Incomplete trigger ledger")
    report = dict(
        name=arm,
        task=TASK,
        group=GROUP,
        index=n,
        start=meta["starts"][n],
        length=len(commands),
        solved=bool(ok),
        missed=missed,
        stages=trial.STAGES,
        fps=FPS,
        width=WIDTH,
        height=HEIGHT,
        trace=timeline,
        actions=p.key(commands),
        ledger=meta["data"],
        end=p.key(x),
        moves=moves[:, :3].astype(int).tolist(),
    )
    out.with_suffix(".json").write_text(
        json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n"
    )
    print(arm, len(timeline), p.key(x), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("arms", choices=ARMS, nargs="+")
    args = a.parse_args()
    DIR.mkdir(parents=True, exist_ok=True)
    for name in args.arms:
        capture(name)
