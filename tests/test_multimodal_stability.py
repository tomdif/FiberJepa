"""Fail closed when a progress log is incomplete or disagrees with an archived fit."""

import pytest

from experiments.multimodal.stability import log

LINES = """step 1 loss 2.0 grad 3.0 examples/s 128.0 seconds 1.0 peak_GiB 0.8
step 16 loss 2.0 grad 3.0 examples/s 1024.0 seconds 2.0 peak_GiB 0.9
model.pt digest
"""


def verify(record):
    trace = [dict(step=k + 1, gradient=3.0, loss=2.0) for k in range(16)]
    return log(record, "model", "digest", 16, 128, trace)


def test_progress():
    assert verify(LINES) == dict(peak_GiB=0.9, seconds=2.0, examples_per_second=1024.0)


@pytest.mark.parametrize(
    "old,new",
    [
        ("model.pt", "wrong.pt"),
        (" 16 ", " 15 "),
        ("128.0", "120.0"),
        ("0.9", "0.6"),
        ("grad 3.0", "grad nan"),
        ("grad 3.0", "grad 4.0"),
        ("loss 2.0", "loss 0.2"),
        ("seconds 2.0", "seconds 0.5"),
        ("peak_GiB", "peak"),
        ("digest", "other"),
    ],
)
def test_changed_progress(old, new):
    with pytest.raises(ValueError):
        verify(LINES.replace(old, new))
