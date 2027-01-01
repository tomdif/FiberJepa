"""Reproduction tests for the archived-task and calibrated motion experiments."""

import numpy as np
import pytest
import torch

pytest.importorskip("cv2")
from experiments.multimodal import omni_v12_droid_arc as arc
from experiments.multimodal.omni_v12_actuated_room import fit, route
from experiments.multimodal.omni_v12_contact_core import regions
from experiments.multimodal.omni_v12_droid_abstain import reject
from experiments.multimodal.omni_v12_droid_path_cache import identity, split


def test_physical_episode_exclusion_ignores_the_repack():
    p = "droid_raw/1.0.1/Lab/k/recording"
    q = p.replace("raw", "256p")
    assert identity(p) == identity(q) and split(p) == split(q)
    assert identity(p) != identity(p + "3")


def test_arc_endpoints_and_frechet_special_cases():
    rng = np.random.default_rng(12)
    p = rng.normal(size=(8, 6, 7))
    q = rng.normal(size=(8, 7))
    a = arc.path(q, p, mix=1)
    np.testing.assert_allclose(a.cumsum(1)[:, 5::6], p, atol=1e-7)
    np.testing.assert_allclose(arc.path(q, p, mix=0).sum(1), q, atol=1e-7)
    np.testing.assert_allclose(arc.score(a, a)[0], np.ones(8), atol=1e-9)
    np.testing.assert_allclose(arc.score(np.zeros_like(a), a)[0], np.zeros(8), atol=1e-9)
    assert np.isnan(arc.score(a, np.zeros_like(a))[0]).all()
    linear = np.zeros_like(a)
    linear[:, :, 0] = 1.0
    np.testing.assert_allclose(arc.score(-linear, linear)[0], -1.0)
    linear[:, :, 3:] = 72
    np.testing.assert_allclose(arc.score(linear * 2, linear)[0], 0.0)


def test_learned_chord_is_antisymmetric_and_telescopes():
    torch.manual_seed(101)
    m = arc.Arc().eval()
    q = torch.randn(3, 256)
    rows = torch.stack([q[[0, 1]], q[[1, 2]], q[[0, 2]], q[[1, 0]]])
    c, _ = m.estimate(rows)
    torch.testing.assert_close(c[0] + c[1], c[2])
    torch.testing.assert_close(c[0], -c[3])


def test_visual_abstention_detects_low_and_global_change():
    im = torch.zeros(3, 2, 24, 24, 3, dtype=torch.uint8)
    im[1, 1, :6] = 99
    im[2, 1] = 230
    assert reject(im)[0].tolist() == [True, False, True]


def test_appearance_distinguishes_uncovered_paint_from_transported_area():
    y, x = np.indices((115, 115))

    def scene(a, b):
        im = np.full((115, 115, 3), 255, np.uint8)
        im[20:52, 10:55] = [120, 208, 166]
        im[20:52, b : b + 25] = [173, 117, 39]
        im[(x - a) ** 2 + (y - 73) ** 2 < 30] = [44, 77, 182]
        return im

    disk, block = regions(scene(18, 13), scene(72, 76))
    np.testing.assert_allclose(disk[3], [18, 73])
    np.testing.assert_allclose(block[3], [25, 35.5])


def test_analytic_predictor_rejects_uncontrolled_motion_and_follows_door():
    rng = np.random.default_rng(9)
    a = rng.normal(size=(90, 2))
    jac = np.array([[0.4, -1.7], [2, 0.1]])
    z = a @ jac
    z[:6] *= 20
    np.testing.assert_allclose(fit(z, a)["B"], jac, atol=0.08)
    assert fit(np.zeros_like(z), a) is None
    x = np.full((88, 88, 3), 255, np.uint8)
    x[:59, 41:47] = 0
    xy, _ = route(x, np.array([15.0, 25]), np.array([62.0, 25]))
    assert np.max(xy[:, 1]) > 60 and np.all(x[xy[:, 1].astype(int), xy[:, 0].astype(int), 0] == 255)


def test_window_signatures_and_filtered_batch_indices():
    pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    from experiments.multimodal.omni_v12_hjepa_clean import Subset
    from experiments.multimodal.omni_v12_hjepa_overlap import fingerprint

    table = np.arange(5 * 70 * 3).reshape(5, 70, 3)
    ids = np.array([1, 4])
    view = Subset(table, ids)
    i = np.array([[0], [1]])
    t = np.array([[2, 3], [7, 8]])
    np.testing.assert_array_equal(view[i, t], table[ids][i, t])
    x = fingerprint(table[4])
    assert len(x) == 63 and x[0] == fingerprint(table[4, :8])[0]
    assert not np.isin(fingerprint(table[2]), x).any()
