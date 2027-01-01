"""Negative controls for the periodic predictor. Same readout and pulse schedule."""

import argparse
from pathlib import Path
from unittest.mock import patch

from . import omni_v12_pfi_phase as phase
from .omni_v12_cache import file_digest
from .omni_v12_pfi_split import SEEDS

TESTS = {"scrambled": (phase.independent, "shuffled"), "memoryless": (phase.independent, "instant")}


def select(task, method, fit):
    with patch.dict(phase.METHODS, TESTS):
        agent, proof = phase.select(task, method, fit)
    return agent, dict(**proof, wrapper=file_digest(Path(__file__)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fit", type=int, choices=SEEDS, default=3072)
    p.add_argument("--method", choices=list(TESTS), required=True)
    a = p.parse_args()
    with patch.object(phase.evaluation, "select", select):
        phase.evaluation.run("reacher", a.fit, a.method, ["off", "cross"], 1, 2)
