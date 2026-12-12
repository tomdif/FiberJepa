import hashlib

import numpy as np
import pytest

from experiments.cube.actions import hash_actions, prefix
from experiments.cube.analyze import ROOT, unpack


def test_termination_and_replan_prefix():
    v = np.arange(125).reshape(25, 5) / 128.0
    for hit in (1, 25, 26, 50, 0):
        n = min(hit or 50, 25)
        y = prefix(v, hit)
        assert y.shape == (50, 5) and y.dtype == np.float32
        np.testing.assert_array_equal(y[:n], v[:n])
        assert not y[n:].any()
        assert hash_actions(y) == hashlib.sha256(y.astype("<f4").tobytes()).hexdigest()


def test_pairing_and_digest_guard():
    body = (ROOT / "trials.csv").read_text()
    y = unpack(body)
    assert y["audit"].shape == (4, 3, 1000, 8)
    assert int((y["audit"][..., 4] == 0).sum()) == 1
    header, row, tail = body.split("\n", 2)
    fields = row.split(",")
    fields[8] = "0"
    with pytest.raises(ValueError, match="Digest mismatch"):
        unpack("\n".join((header, ",".join(fields), tail)))
