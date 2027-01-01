"""Decode the locked BridgeData selection with native Python integer timestamps."""

from pathlib import Path

from . import omni_v12_widow_data as data
from .omni_v12_cache import file_digest, save_json


def run():
    plan = data.OUT / "plan.json"
    spec = data.read(plan)
    assert spec["code"] == file_digest(Path(data.__file__)) and len(spec["ids"]) == 197
    helper = data.OUT / "decode.json"
    proof = dict(
        plan=file_digest(plan),
        code=file_digest(Path(__file__)),
        reason="PyAV seek expects native Python integer timestamps. Keep every selected video and frame fixed.",
    )
    if helper.exists():
        assert data.read(helper) == proof
    else:
        save_json(helper, proof)
    video = data.video

    def convert(key, target, table):
        starts = [int(i) for i in target]
        assert all(i == k for i, k in zip(starts, target, strict=True))
        return video(key, starts, table)

    data.video = convert
    try:
        data.run()
    finally:
        data.video = video


if __name__ == "__main__":
    run()
