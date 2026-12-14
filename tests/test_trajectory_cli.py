"""Check the offline trajectory interface and both example interventions."""

import json
from pathlib import Path

import pytest
import torch

from experiments.multimodal import shear
from fiber.multimodal import Calibration, Config, FiberJEPA
from fiberjepa import trajectory
from fiberjepa.kinematics import PredictiveSystem, load_system
from fiberjepa.motor import Motor


def examples():
    return json.loads(Path("examples/trajectory.json").read_text())


def test_integrals_equal_even_when_outcomes_differ():
    for i, query in enumerate(examples()):
        d = shear.generate(1, 713 + i)
        for key in ("state", "touch"):
            assert query[key] == d[key][2].tolist()
        assert query["previous"] == d["action"][:2].tolist()
        plans = d["action"].reshape(2, 11, 2)[:, 2:10]
        assert query["plans"] == plans.tolist()
        assert (plans[0].sum(0) == plans[1].sum(0)).all()
        assert (plans[0] != plans[1]).any()
        assert abs(float(d["state"][10, -1] - d["state"][21, -1]) - [0, 0.02916517][i]) < 1e-6


def test_branches_match_independent_calls():
    torch.manual_seed(162)
    net = PredictiveSystem(
        FiberJEPA(Config(width=48, heads=3, slots=4, depth=1, latent=32)),
        Motor(latent=32),
        {
            "shear": Calibration(
                {"state": [[2.0, 8.0, 4.0], [0.2, 0.3, 1.0]], "touch": [[0.0, 0.0], [1.0, 1.0]]}
            )
        },
    ).eval()
    row = examples()[0]
    row["state"][1] = None
    answer = trajectory.compare(net, row, embedding=True)
    assert all(len(q["embedding"]) == 32 for q in answer["plans"])
    for i, plan in enumerate(row["plans"]):
        expected = trajectory.compare(net, dict(row, plans=[plan]), last=True)["plans"][0]["final"]
        actual = answer["plans"][i]["states"][-1]
        assert expected[1] is actual[1] is None
        assert actual[::2] == pytest.approx(expected[::2], abs=1e-5)
    broken = [
        dict(calibration="???"),
        dict(plans=[]),
        dict(previous=[[1]]),
        dict(plans=[plan, plan[:1]]),
        dict(future=[0]),
        dict(touch=[None, None]),
        dict(state=[1, torch.nan, 0]),
    ]
    for patch in broken:
        with pytest.raises(ValueError):
            trajectory.compare(net, dict(row, **patch))


def test_invalid_digest_before_deserialization(tmp_path):
    f = tmp_path / "bad.pt"
    f.write_bytes(b"no weights")
    with pytest.raises(ValueError, match="digest"):
        load_system(f, sha256="0" * 64)


@pytest.mark.checkpoints
def test_downloaded_package():
    if not trajectory.DEFAULT.exists():
        pytest.skip("fetch multimodal-motor")
    net = load_system(trajectory.DEFAULT, sha256=trajectory.SHA256)
    assert sum(p.numel() for p in net.parameters()) == 5244250
    for query, truth in zip(examples(), ([5.429, 5.549], [67.445, 42.221]), strict=True):
        result = trajectory.compare(net, query, last=True)["plans"]
        assert [1000 * v["final"][2] for v in result] == pytest.approx(truth, abs=0.01)
