"""Check visible registration against known camera geometry on unscored pilot images."""

from __future__ import annotations

import argparse

import numpy as np

from fiber.contour.board import SIGNS, SIZE, estimate, project
from fiber.registration import grid, transform

from . import outline_cases as bodies
from .outline_camera import Camera, draw, matrix
from .transcript import check, emit, read, sha

FILE = bodies.HOME / "pilot.json"


def calculate():
    result = []
    for k, shape in enumerate(bodies.SHAPES):
        for j, kind in enumerate(bodies.GROUPS):
            file = bodies.CACHE / ("pilot_" + bodies.location(shape, j).stem + ".npz")
            with np.load(file, allow_pickle=False) as data:
                images = data["rgb"]
            check(images.shape == (8, 2, SIZE, SIZE, 3), "Pilot images")
            for i, pair in enumerate(images):
                spec = draw(k, j, i, pilot=True)
                native = pair[1]
                moved = Camera(spec)(native)
                recovered, ok = estimate(moved)
                mapping = grid(moved)
                check(ok and mapping is not None, "Tilted square")
                check(grid(native) is None and transform(native, None) is native, "Native identity")
                residual = project(recovered, SIGNS) - project(matrix(spec), SIGNS)
                error = np.linalg.norm(residual, axis=1) * SIZE / 2
                restored = transform(moved, mapping)
                result.append(
                    dict(
                        shape=shape,
                        kind=kind,
                        index=i,
                        camera=spec,
                        native=sha(native.tobytes()),
                        tilted=sha(moved.tobytes()),
                        corner_pixels=np.round(error, 6).tolist(),
                        mean_rgb_before=round(
                            float(np.abs(moved.astype(float) - native).mean()), 6
                        ),
                        mean_rgb_after=round(
                            float(np.abs(restored.astype(float) - native).mean()), 6
                        ),
                    )
                )
    return result


def summary(rows):
    check(len(rows) == 96, "Pilot size")
    for n, r in enumerate(rows):
        j, i = divmod(n, 8)
        k, j = divmod(j, 4)
        check(
            r["index"] == i
            and r["kind"] == bodies.GROUPS[j]
            and r["shape"] == tuple(bodies.SHAPES)[k]
            and r["camera"] == draw(k, j, i, pilot=True),
            "Pilot order",
        )
        check(
            len(r["corner_pixels"]) == 4
            and min(r["corner_pixels"]) >= 0
            and all(len(bytes.fromhex(r[key])) == 32 for key in ("native", "tilted")),
            "Pilot evidence",
        )
    worst = np.array([max(r["corner_pixels"]) for r in rows])
    return dict(
        n=len(rows),
        worst=float(worst.max()),
        median_max=round(float(np.median(worst)), 6),
        mean_rgb={
            k: round(float(np.mean([r["mean_rgb_" + k] for r in rows])), 6)
            for k in ("before", "after")
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("record", "recompute", "verify"))
    mode = p.parse_args().mode
    rows = read(FILE)["rows"] if mode == "verify" else calculate()
    info = summary(rows)
    emit(FILE, dict(summary=info, rows=rows), mode == "record")
    print(info)
