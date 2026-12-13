"""Exercise the fixed-arm parser on publicly released tables before new evaluations."""

import pytest

from experiments.paarbench.analyze_adapters import decode_first, records
from experiments.paarbench.slope_report import (
    METHODS,
    PARAMS,
    TASK,
    changes,
    sensitivity,
    validate,
)


def tables(kind):
    source = "control" if kind == "continued" else "chart"
    info, events = records(source)
    ref = decode_first(source, info, events)[0]
    # Synthetic fixture for configuration and event alignment only.
    for spec in info.values():
        spec["params"] = dict(PARAMS, training_rule=kind)
        for col in spec["columns"].values():
            col["tag"] = METHODS[kind]
            col["params"] = dict(spec["params"])
    return info, events, ref


@pytest.mark.parametrize("kind", ["slope", "continued"])
def test_report_requires_an_unchanged_objective_and_exact_order(kind):
    info, events, ref = tables(kind)
    first = validate(kind, info, events)
    for panel, values in ref.items():
        assert (first[panel] == values).all()
    with pytest.raises(ValueError, match="Unpaired task"):
        validate(kind, info, events.replace("test100", "test200", 1))
    info[TASK]["columns"]["test300"]["params"]["training_rule"] = "arbitrary"
    with pytest.raises(ValueError, match="Column identity"):
        validate(kind, info, events)


def test_sensitivity_combines_repeats_and_preserves_zero_contrast():
    _, _, ref = tables("slope")
    a = ref[TASK]
    r = sensitivity(a, a)
    assert (
        r["unique_episodes"]["counts"]["total"] <= r["unique_segments"]["counts"]["total"] <= len(a)
    )
    for v in r.values():
        assert v["interval_pp"] == [0.0, 0.0]
    lines = changes(ref, dict(delta=ref, continued={TASK: a})).splitlines()
    assert len(lines) == 1 + 20 * (5 + 4 + 4 + 4)
