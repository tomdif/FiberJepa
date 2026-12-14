"""Local files and UTF-8 messages use the same predictor as the Python API."""

import json
import wave
from copy import deepcopy

import numpy as np
import pytest
import torch

from fiber.multimodal import Bundle, Calibration, Config, FiberJEPA, Signal
from fiberjepa import Predictor
from fiberjepa.forecast import _unique, forecast


@pytest.fixture()
def p():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(417)
        m = FiberJEPA(
            Config(width=48, heads=3, depth=1, slots=4, latent=24, motion=True, stereo=True)
        ).eval()
        yield Predictor(
            Bundle(
                m,
                {"device": Calibration({"state": [[10, 5], [2, 4]]})},
                {"count": sum(x.numel() for x in m.parameters()), "sha256": "a" * 64},
            )
        )


def row():
    return dict(
        history={"state": {"values": [[None, 1], [12, 5]], "times": [-3, 0]}},
        calibration="device",
        requests=[["state", 1], ["text", 0], ["state", 2]],
        plan=[[0.2], [0.8]],
        cue={"text": "LEFT "},
        choices={"text": ["Left", "right"]},
    )


def test_matches_normalized_python_call_and_prefixes(p):
    first = row()
    second = deepcopy(first)
    second["choices"]["text"] = ["up", "down"]
    second["plan"][1][0] = -0.8
    third = dict(history={"text": "é🦾" * 45}, requests=[["state", 0]])
    args = forecast(p, [first, second, third], top=1)
    assert len(args["rows"]) == 3
    a, b, c = [entry["forecasts"] for entry in args["rows"]]
    state = Signal(
        torch.tensor([[[0.0, -1.0], [1.0, 0.0]]]),
        times=torch.tensor([-3.0, 0.0]),
        channels=torch.tensor([[[False, True], [True, True]]]),
    )
    ref = p.predict(
        {"state": state},
        [("state", 1), ("text", 0), ("state", 2)],
        plan=torch.tensor([[[0.2], [0.8]]]),
        cue=p.embed({"text": p.text(["left"])}),
    )
    torch.testing.assert_close(
        torch.tensor([e["embedding"] for e in a]), ref.latent[0], rtol=2e-5, atol=2e-5
    )
    native = p.calibration["device"].native("state", ref.values[0, 0, :2])
    torch.testing.assert_close(torch.tensor(a[0]["values"]), native)
    assert a[0]["units"] == "native" and "values" not in c[0]
    assert len(a[1]["matches"]) == 1 and "values" not in a[1]
    assert a[0] == b[0] and a[1]["embedding"] == b[1]["embedding"]
    assert a[2] != b[2]
    assert json.loads(json.dumps(args, allow_nan=False)) == args


def test_masked_numbers_and_numeric_gallery(p):
    d = dict(
        calibration="standardized",
        history={"touch": {"values": [[None, 1], [1, 2]]}},
        requests=[["touch", 2], ["rgb", 3]],
        choices={"touch": [{"values": [[0, 0]]}, {"values": [[1, 2]]}]},
    )
    result = forecast(p, d, compact=True)["rows"][0]["forecasts"]
    assert sorted(t["index"] for t in result[0]["matches"]) == [0, 1]
    assert result[0]["units"] == "standardized" and len(result[0]["values"]) == 2
    assert "embedding" not in result[0] and len(result[1]["embedding"]) == 24
    assert "values" not in result[1]


def _wav(path, n, c, hz):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(c)
        w.setsampwidth(2)
        w.setframerate(hz)
        w.writeframes(np.arange(n * c, dtype="<i2").tobytes())


def test_real_file_formats_and_all_seven_inputs(p, tmp_path):
    cv2 = pytest.importorskip("cv2")
    a = tmp_path / "image.png"
    assert cv2.imwrite(str(a), np.full((20, 71, 3), [25, 36, 250], dtype=np.uint8))
    _wav(tmp_path / "one.wav", 16000, 1, 16000)
    _wav(tmp_path / "two.wav", 19200, 2, 48000)
    d = dict(
        calibration="standardized",
        requests=[["rgb", 1], ["audio", 0], ["state", 3]],
        history=dict(
            rgb={"files": ["image.png"]},
            wrist={"files": ["image.png"], "transform": "photo"},
            text="A view",
            audio={"file": "two.wav", "kind": "stereo"},
            state={"values": [[2.0, 3.0]]},
            action={"values": [[0.0]]},
            touch={"values": [[1.0]]},
        ),
        choices={
            "audio": [{"file": "one.wav", "kind": "word"}, {"file": "one.wav", "kind": "speech"}]
        },
    )
    result = forecast(
        p,
        [d, dict(history={"audio": {"file": "one.wav", "kind": "speech"}}, requests=[["text", 0]])],
        root=tmp_path,
    )
    assert len(result["rows"]) == 2 and len(result["rows"][0]["forecasts"][1]["matches"]) == 2
    d["history"]["audio"]["file"] = "one.wav"
    with pytest.raises(ValueError, match="stereo"):
        forecast(p, d, root=tmp_path)


@pytest.mark.parametrize(
    "change",
    [
        {"calibration": "unknown"},
        {"calibration": None},
        {"requests": [["rgb", True]]},
        {"requests": [["state", -2]]},
        {"requests": [["state", 0.5]]},
        {"requests": [["task", 1]]},
        {"plan": [[1], [None]]},
        {"plan": [[1]]},
        {"plan": [[2], [1, 3]]},
        {"history": {}},
        {"history": {"foo": {}}},
        {"history": {"state": {"values": [[None, None]]}}},
        {"history": {"state": {"values": [[5]]}}},
        {"history": {"state": {"values": [[1, True]]}}},
        {"history": {"state": {"values": [[0, float("inf")]]}}},
        {"history": {"state": {"values": [[1, 2]], "times": [1]}}},
        {"history": {"state": {"values": [[0, 1], [2, 3]], "times": [0, -1]}}},
        {"history": {"text": "  "}},
        {"choices": {"rgb": []}},
        {"choices": {"text": ["leFt", " left"]}},
        {"cue": {}},
        {"mystery": 0},
    ],
)
def test_invalid_requests_are_rejected(change, p):
    with pytest.raises(ValueError):
        forecast(p, {**row(), **change})


def test_missing_units_and_duplicate_fields(p):
    r = row()
    r.pop("calibration")
    with pytest.raises(ValueError, match="calibration"):
        forecast(p, r)
    with pytest.raises(ValueError, match="Duplicate"):
        json.loads('{"a":1,"a":5}', object_pairs_hook=_unique)
