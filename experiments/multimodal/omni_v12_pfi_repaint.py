"""Native PFI verification of counterfactual grasp training with identical actions."""

import argparse
from pathlib import Path
from unittest.mock import patch

from . import omni_v12_pfi_new_panel as models
from . import omni_v12_pfi_second as scorer
from .omni_v12_cache import file_digest


def select(task, method, fit):
    agent, weights = models.make(task, method, fit)
    return agent, dict(**weights, launcher=file_digest(Path(__file__)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fit", type=int, required=True)
    a = p.parse_args()
    with patch.object(scorer, "select", select):
        scorer.run("cube", a.fit, "repaint", ["p10", "cross", "p3", "off", "far"], 1, 10)
