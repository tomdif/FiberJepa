"""Unit tests for RequestV2 shared-weight factor-aligned readout and CalibratedRefusal."""

from __future__ import annotations

import numpy as np
import torch

from fiberjepa import request, request_v2, tempo


def test_request_v2_forward_and_calibrate():
    torch.manual_seed(0)
    m = request_v2.RequestV2(width=64)
    keys = torch.randn(5, 16, 320)
    tokens = torch.randn(5, 16, 64, 192)
    m.calibrate(keys)
    lg, z, att = m.encode(keys[0], tokens[0], torch.zeros(16, dtype=torch.bool))
    assert lg.shape == (16, 7) and z.shape == (16, 3, 96) and att.shape == (16, 3, 64)
    assert torch.allclose(att.sum(-1), torch.ones(16, 3), atol=1e-5)

    rng = np.random.default_rng(1)
    in_bank = rng.normal(size=(40, 288))
    in_bank /= np.linalg.norm(in_bank, axis=-1, keepdims=True)
    ref_bank = rng.normal(size=(15, 288))
    ref_bank /= np.linalg.norm(ref_bank, axis=-1, keepdims=True)
    check_l = rng.normal(size=(5, 20, 7))
    check_z = rng.normal(size=(5, 20, 3, 96))
    check_y = np.array([0, 2, 3, 4, 6] * 4)
    cal = request_v2.CalibratedRefusal(in_bank, ref_bank).fit(check_l, check_z, check_y)
    adj = cal.adjust_logits(check_l[1], check_z[1], is_audio=True)
    # Pace & smooth logits MUST stay untouched!
    assert np.allclose(adj[:, :5], check_l[1, :, :5])
    frame = tempo.Directions(np.array([[10.2, 0.56], [8.2, 0.56], [8.2, 0.46], [6.2, 0.56]]))
    edits = request.edits(adj, frame)
    assert edits.shape == (20,)
