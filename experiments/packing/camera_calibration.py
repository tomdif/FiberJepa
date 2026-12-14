"""Repeat the color calibration on development photographs only."""

from __future__ import annotations

import argparse

import cv2
import numpy as np

from . import analysis, cameras, reference, sight, visual
from . import protocol as p
from . import visual_study as src


def sample(images, xyz):
    uv = np.rint(cameras.project(xyz + [0.0, 0.0, 0.02])).astype(int)
    p.check((uv >= 0).all() and (uv < cameras.SIDE).all(), "Calibration crop")
    return np.stack([f[q[:, 1], q[:, 0]] for f, q in zip(images, uv, strict=True)])


def repeat(n):
    env, cam = src.fixture(n)
    colors = []
    frames = []
    scores = {"exposed": [], "supports": []}
    try:
        for task in range(1, 6):
            for i in range(5):
                x, _ = p.reset(env, n, p.seed_for(42, task, i, "development"), task)
                photos = cam()
                frames.append(p.key(photos))
                truth = p.positions(x) * 0.1 + visual.ORIGIN
                above = sight.exposed(truth)
                if task <= 3 and n in sight.SWATCHES:
                    p.check(above.all(), "Covered calibration target")
                    colors.extend(sample(photos, truth))
                pred = sight.detect(photos, n)
                mm = 1000 * np.linalg.norm(pred[:, :3] - truth, axis=1)
                for k, mask in (("exposed", above), ("supports", ~above)):
                    scores[k].extend(mm[mask])
        if colors:
            swatches = np.rint(np.median(colors, axis=0)).astype(int)
            np.testing.assert_array_equal(swatches, sight.SWATCHES[n])
        return dict(
            colors=swatches.tolist() if colors else "first twelve of sixteen",
            photos=frames,
            measurements={
                k: dict(count=len(v), max_mm=round(float(max(v)), 5) if v else None)
                for k, v in scores.items()
            },
        )
    finally:
        cam.close()
        env.close()
        src.fixture.cache_clear()


def run(write=False):
    cv2.setNumThreads(1)
    result = dict(lock=src.verify())
    for n in src.SIZES:
        d = repeat(n)
        print(n, d["measurements"], flush=True)
        result[str(n)] = d
    analysis.save(reference.DIR / "calibration.json", result, write)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--write", action="store_true")
    run(arg.parse_args().write)
