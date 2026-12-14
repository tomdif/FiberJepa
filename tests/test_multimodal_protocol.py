"""No scoring required to check the declared split and setpoint horizon."""

import numpy as np

from experiments.multimodal import contact_controls as cc
from experiments.multimodal import protocol, ridge


def test_fixed_recipe_and_evaluator():
    plan = protocol.check()
    assert plan["primary"] == "unified_s0"
    assert plan["rooms"]["test"]["starts"] == 240
    assert plan["rooms"]["test"]["shared_starts"] == 7
    assert len(set(plan["rooms"]["test"]["first_new_start"])) == 233
    assert sum(run["seed"] != 0 for run in plan["checks"].values()) == 2
    assert plan["checks"]["unified_s0"]["domains"] == plan["checks"]["unified_raw0"]["domains"]


def test_passive_ignores_commands_and_copy_stops_at_prefix():
    rng = np.random.default_rng(4842)
    x = dict(
        episode=np.zeros(120),
        state=rng.normal(size=(120, 8)),
        action=rng.normal(size=(120, 8)),
        touch=rng.normal(size=(120, 6)),
    )
    r = np.array([78])
    params = cc.fit(x, np.arange(2, 68))
    norm = dict(state=[np.zeros(8), np.ones(8)])
    old = cc.score(params, x, r, norm)
    base = ridge.design(x, r, 0)
    x["action"][78:] += 1000
    np.testing.assert_array_equal(ridge.design(x, r, 0), base)
    changed = cc.score(params, x, r, norm)
    for k in old:
        if k.startswith("setpoint"):
            assert (old[k] != changed[k]).all()
        else:
            np.testing.assert_array_equal(changed[k], old[k])
    x["action"][86:] += 100
    for k, v in cc.score(params, x, r, norm).items():
        np.testing.assert_array_equal(v, changed[k])
