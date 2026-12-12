"""Independent checks of the sample, grade computation and optical diagnostics."""

import numpy as np

from experiments.replication.analyze import lock, regrade, visualize
from experiments.replication.design import COUNT, GROUPS
from experiments.replication.rectify import NOMINAL, homography
from experiments.transfer.design import STEPS, Body, Camera, planar


def test_loaded_sampler_and_hold():
    _, settings, tables = lock()
    body = Body(**settings[0]["body"])
    tasks = tables[0]
    q = np.repeat(tasks[:, 1:2, 2:].astype(float), STEPS, axis=1)
    q[..., :2] -= planar(body.com, q[..., 2])
    q[:, 0:15, 0] += 40
    q[0, -1, 2] += 1.0
    e, h = regrade(tasks, body, q)
    assert np.all(e == 16)
    assert h[0] == -1 and np.all(h[1:] == 25)


def test_raw_camera_and_table_axes_are_scored_separately():
    _, settings, tables = lock()
    corners = (NOMINAL + 1) * 256 - 0.5
    h = []
    for item in settings:
        measured = (Camera(**item["camera"]).project(corners) + 0.5) / 256 - 1
        h.append(homography(NOMINAL, measured))
    matrices = np.repeat(np.stack(h)[:, None], COUNT, axis=1)
    known = tables.astype(float)
    theta = known[..., 4:]
    z = np.concatenate(
        [(known[..., :4] + 0.5) * 224 / 512 - 0.5, np.cos(theta), np.sin(theta)], axis=-1
    )
    observations = np.stack([z.copy(), z.copy()], 2)
    observations[:, :, 0, 0, 2] += 14
    diag = visualize(settings, known, observations, matrices, np.ones((GROUPS, COUNT), dtype=bool))
    assert diag["max_corner_px"] == 0
    assert diag["raw"]["translation_over_20"] == 2400
    assert diag["rectified"]["translation_over_20"] == 0
    assert diag["rectified"]["median_angle_deg"] == 0
