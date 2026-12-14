"""Small offline contracts for the mixed-input demonstration and measured equivalence."""

import json
import wave

import numpy as np
import pytest
import torch

from examples import multimodal as demo
from experiments.multimodal import audit, mixed
from fiber.multimodal import Calibration, Config, FiberJEPA


def test_wave_is_mono_and_bounded(tmp_path):
    file = tmp_path / "clip.wav"
    for count, rate in ((16000, 16000), (16001, 16000), (8000, 8000)):
        with wave.open(str(file), "wb") as f:
            f.setparams((1, 2, rate, count, "NONE", "not compressed"))
            f.writeframes(np.arange(count, dtype="<i2").tobytes())
        if count == rate == 16000:
            assert demo.clip(file).shape == (1, 64, 64)
        else:
            with pytest.raises(ValueError, match="16 kHz"):
                demo.clip(file)


def test_demo_can_hide_every_answer():
    norm = Calibration(dict(state=([0, 0], [1, 1])))
    # No goal, outcome, simulator label or wall location is available at this boundary.
    world = dict(
        images=np.zeros((1, 2, 64, 64, 3), np.uint8),
        state=np.ones((1, 2), np.float32),
        plan=np.ones((1, 8, 8, 2), np.float32),
    )
    queries, _ = demo.door_cases(norm, world, 0, torch.zeros(1, 24))
    cases, _ = demo.cart_cases(
        Calibration(dict(state=([0] * 3, [1] * 3), touch=([0] * 2, [1] * 2))), 42
    )
    assert len(queries) == 18
    assert set(queries[1].history) == {"rgb", "state"}
    assert set(cases[1].history) == {"state", "touch", "action"}
    assert cases[1].plan.shape == (1, 8, 2)
    assert torch.equal(cases[0].plan.sum(1), cases[1].plan.sum(1))
    assert not torch.equal(cases[0].plan, cases[1].plan)
    net = FiberJEPA(Config(width=64, heads=2, depth=1, latent=24, motion=True, response=True))
    _, summary = mixed.parity(net, [{"ask": queries[0], "room": queries[1], "cart": cases[1]}])
    assert summary == dict(rows=3, requests=4, encoder_calls=1, batches=1)


def test_native_phone_format(tmp_path):
    file = tmp_path / "imu.csv"
    norm = Calibration(dict(state=([0.0] * 6, [1.0] * 6)))
    np.savetxt(file, np.ones((64, 6)), delimiter=",")
    q = demo.motion_case(norm, file)
    assert q.history["state"].values.shape == (1, 64, 6)
    np.savetxt(file, np.ones((63, 6)), delimiter=",")
    with pytest.raises(ValueError, match="64 rows"):
        demo.motion_case(norm, file)


def test_mixed_reports_use_matching_rows_and_full_precision():
    for folder in (audit.PAPER / "mixed").iterdir():
        if not folder.is_dir():
            continue
        cpu, gpu = [
            json.loads((folder / (device + ".json")).read_text()) for device in ("cpu", "cuda")
        ]
        assert cpu["model"] == gpu["model"]
        assert cpu["inputs"] == gpu["inputs"]
        for name, source in cpu["inputs"].items():
            assert source["sha256"] == audit.pack_hash(name, "dev")
            assert len(set(source["rows"])) == 32
        for r in (cpu, gpu):
            out = r["outputs"]
            assert set(out) == set(r["inputs"]) | {"text_only"}
            assert r["precision"] == "float32"
            assert r["totals"] == dict(
                rows=32 * len(out),
                requests=32 * sum(len(v["queries"]) for v in out.values()),
                encoder_calls=32,
                batches=32,
            )
            errors = [
                y for v in out.values() for k in ("latent_max_abs", "numeric_max_abs") for y in v[k]
            ]
            assert len(errors) == len(out) * 64
            assert (
                0 <= min(errors) <= max(errors) == r["max_absolute_difference"] <= mixed.TOLERANCE
            )
