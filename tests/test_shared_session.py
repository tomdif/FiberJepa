import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from experiments.shared.settings import TRIALS
from fiber.shared.policy import PRIMARY, Session


class Echo:
    step = 5

    def recurrent(self, obs, memory):
        assert obs.replan == (memory[0] is not None)
        assert obs.current.shape == obs.goal.shape == (1, 32, 32, 3)
        return obs.history * 0.25, [1]


def test_primary_design_and_inputs():
    assert asdict(PRIMARY) == asdict(TRIALS["offset"])
    assert PRIMARY.total() == 225 and PRIMARY.span == 5
    cv2 = pytest.importorskip("cv2")
    folder = Path("benchmarks/shared/arrangements")
    record = json.loads((folder / "practice.jsonl").read_text().splitlines()[128])
    assert record["kind"] == "return"
    for key, sha in zip(("first", "last"), record["frames"], strict=True):
        rgb = cv2.imread(str(folder / (key + ".png")))[:, :, ::-1]
        assert hashlib.sha256(rgb.tobytes()).hexdigest() == sha


def test_session_owns_its_state():
    x = np.zeros((32, 32, 3), np.uint8)
    past = np.ones((5, 2), np.float32)
    s = Session(Echo(), x, 2, past=past)
    with pytest.raises(ValueError):
        s.advance(x, executed=past)
    past[:] = 0
    first = s.advance(x)
    assert np.all(first == 0.25)
    first[:] = 0
    assert np.all(s.advance(x) == 0.0625)
    assert np.all(s.advance(x, executed=-np.ones((5, 2))) == -0.25)
    assert not Session(Echo(), x, 2).advance(x).any()
    for width in (0, 6):
        with pytest.raises(ValueError):
            Session(Echo(), x, width)
    with pytest.raises(ValueError):
        s.advance(x, executed=np.ones((4, 2)))
    with pytest.raises(ValueError):
        s.advance(x.astype(float))
