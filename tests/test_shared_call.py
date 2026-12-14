"""Exercise all schemas without depending on weights or downloading recordings."""

from dataclasses import replace

import pytest
import torch

from experiments.multimodal import shared_call as check
from experiments.multimodal import shared_call_check as report
from fiber.multimodal import Config, FiberJEPA


@torch.inference_mode()
def test_every_sensor_subset_and_one_call():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        m = FiberJEPA(
            Config(
                width=48,
                heads=3,
                depth=1,
                slots=4,
                latent=24,
                response=True,
                stereo=True,
                motion=True,
                temporal=True,
                paths="area",
                refinement="adaptive",
            )
        ).eval()
        rows, masked = check.fixtures(m)
        assert len({frozenset(row.history) for row in rows}) == 127
        assert all(set(row.history) == set(check.STREAMS) for row in masked)
        assert all(
            set(row.history) == {k for j, k in enumerate(check.STREAMS) if (bits >> j) & 1}
            for bits, row in enumerate(rows, 1)
        )
        ids = (0, 7, 9, 12, 30, 31, 38, 55, 62, 63, 124, 126)
        small = [rows[i] for i in ids]
        dense = [masked[i] for i in ids]
        out, calls = check.measured(m, small)
        assert calls == report.CALLS
        complete, _ = check.measured(m, dense)
        for r, a, b in zip(small, out, complete, strict=True):
            check.check(a, b)
            check.check(a, check.stream_query(m, r))
        with pytest.raises(ValueError):
            check.measured(m, [replace(small[0], requests=[("rgb", -1)])])
        assert not m.encoder._forward_hooks and not m.decode[0]._forward_hooks


def test_rejects_lost_items_or_changed_maximum():
    r = report.audit.record(report.FOLDER / "shared12_s0/cpu.json")["subsets"]
    report.coverage(r)
    with pytest.raises(ValueError, match="maximum"):
        report.coverage({**r, "worst": {}})
    with pytest.raises(ValueError, match="Incomplete"):
        report.coverage({**r, "rows": r["rows"][1:]})
    r["rows"][0]["stream"]["latent"] = float("nan")
    with pytest.raises(ValueError, match="Inconsistent"):
        report.coverage(r)
