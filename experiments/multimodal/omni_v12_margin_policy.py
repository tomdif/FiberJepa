"""Use the alternative predictor only if its estimated action effect is large.

A model can improve on a bad one by forecasting near-identical outcomes
for every command. Use the improvement of the best candidate over a
random candidate to test whether the forecast resolves a useful choice.
The threshold uses mean recent error divided by the square root of the
number of recent observations. This is a heuristic, not a confidence bound.
"""

import numpy as np

from . import omni_v12_reach_policy as earlier

paths = earlier.paths
pool = earlier.pool


def allow(stats):
    cost = np.asarray(stats["cost"])
    err = np.asarray(stats["alternative"])
    assert err.shape == (4,) and cost.shape == (32,) and np.isfinite(cost).all() and np.isfinite(err).all()
    return bool(stats["changed"] and cost.mean() - cost.min() > err.mean() / np.sqrt(len(err)))


def predict(net, setting, z, goal, actions, menu, mask):
    head, protected = setting
    idx, stats = earlier.predict(net, head, z, goal, actions, menu, mask)
    candidate = stats["changed"]
    use = candidate and (not protected or allow(stats))
    stats.update(candidate=candidate, proposed=stats["cost"], changed=use)
    if candidate and not use:
        idx, baseline = earlier.predict(net, None, z, goal, actions, menu, mask)
        stats["cost"] = baseline["cost"]
    return idx, stats
