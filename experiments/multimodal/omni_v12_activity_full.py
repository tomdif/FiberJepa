"""Evaluate fixed early action sensitivity in the full frozen planner.

Route the RGB pair that the planner already has to the shared spatial
predictor. Preserve the implementation of the public search and the same
proposal budget. Evaluation is single threaded within each process.
"""

from unittest.mock import patch

import numpy as np
import torch

from . import omni_v12_activity_policy as proposal
from . import omni_v12_ordinal_full as core

VARIANTS = ["base", "early", "rolled"]
PREFIX = 0


class Search:
    def __init__(self, base, variant):
        assert variant in VARIANTS
        self.base = base
        self.variant = variant
        self.updates = []

    @torch.inference_mode()
    def run_episode(self, env, goal_rgb, axes, budget, seed):
        assert self.variant != "base"
        original = env.render
        current = []

        def render():
            rgb = original()
            current[:] = [rgb]
            return rgb

        def model(goal):
            pair = np.stack([proposal.resize(x[None]) for x in (current[0], goal_rgb)])
            out = self.base.activity_model(torch.from_numpy(pair).to(goal.device))
            return proposal.retrace.relevance(out, "early")

        actor = core.Search(self.base, "rolled" if self.variant == "rolled" else "ordinal")
        with (
            patch.object(core, "PREFIX", PREFIX),
            patch.object(env, "render", render),
            patch.object(self.base, "order_model", model, create=True),
        ):
            result = actor.run_episode(env, goal_rgb, axes, budget, seed)
        self.updates = actor.updates
        assert self.updates and self.updates[0] == 0
        return result
