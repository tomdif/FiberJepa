"""Load only cached Reacher inputs and the original score implementations."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments.decision.source import archive
from experiments.transfer.records import read, require, sha

PROFILE = "reacher-world-model-full"
PROGRESS = "b4c17ca4649c9bf47272fa66c38da7a684f2a020"
LEWM = "8edfeb336732b5f3ce7b8b210d0ba370a09e2cac"
SOURCE = "d08304942e98542d7fc1d3c0da2f0c68f439114a0dfe9125ed0802a18f64699b"
FILES = {
    "reacher-code/jepa.py": "7de87eabd061b9af3186e57198ff951e747168e4b5260bd94a51db9bd18ec62d",
    "reacher-code/module.py": "f7688fea10208c5127093bd1a7525935e12d2a6df0a0ae1f069f7c4dda99252a",
    "reacher-code/reacher.yaml": "ea6e4aa4c5e43c7fb29304ee78db29e670fcc6b6b1e7474c60e408bd40786e82",
    "reacher-code/lewm.py": "41bad7fd21e0f14aea4c9c3d39a9c87037e787746d953ab62cdc0677e938ce96",
    PROFILE + "/config.json": "04dea4c0db0f492189e080c430584be3ffaa4662ef3b877176d2d354b58c863f",
    PROFILE + "/model.pt": "f7331bf87bf4c8543fa8797072e660266e55d9a9354702120cec1faadd76609a",
}
BASE = "D-JEPA-supervision-v1/reacher"
SPLITS = {"calibration": 128, "train": 384}
DIMS = {"context": (3, 192), "goal": (192,), "future": (63, 5, 192)}
MODELS = ("lewm", "tdjepa")
FIELDS = tuple(w + "_" + p for w in MODELS for p in DIMS)
SOURCE_ID = "source_identity_sha256"


def load(z, split):
    n = SPLITS[split]
    d = archive(z, f"{BASE}/{split}/inputs.npz", ["candidate_ids", SOURCE_ID, *FIELDS])
    ids = d["candidate_ids"]
    require(
        ids.dtype == np.int64 and ids.shape == (n, 63) and (np.sort(ids) == np.arange(1, 64)).all(),
        "Wrong candidate bank",
    )
    for w in MODELS:
        for p, shape in DIMS.items():
            a = d[w + "_" + p]
            require(
                a.dtype == np.float16 and a.shape == (n, *shape) and np.isfinite(a).all(),
                "Cached features",
            )
    require(d[SOURCE_ID].shape == (n,) and len(set(d[SOURCE_ID])) == n, "Source keys")
    return d


def checked_import(path):
    s = importlib.util.spec_from_file_location("_reaching_" + path.stem, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def load_code(root):
    for file, h in FILES.items():
        require(sha(root / file) == h, "Changed upstream file " + file)
    src = (root / "D-JEPA/src").resolve()
    h = hashlib.sha256()
    for p in sorted(src.glob("djepa/**/*.py")):
        h.update(str(p.relative_to(src)).encode() + bytes.fromhex(sha(p)))
    require(h.hexdigest() == SOURCE, "D-JEPA Python sources")
    sys.path.insert(0, str(src))
    try:
        import djepa.reacher_world_model as arm
        from djepa.reacher_contract import ReacherPlanningProfile
        from djepa.temporal_transport import lexicographic_integer_ranks
    finally:
        sys.path.pop(0)
    require(Path(arm.__file__).resolve() == src / "djepa/reacher_world_model.py", "D-JEPA path")
    profile = read(root / PROFILE / "config.json")
    net = arm.ReacherWorldModel(
        task_name="DMC-Reacher",
        planning_profile=ReacherPlanningProfile.reviewed(),
        fusion_alpha=profile["fusion_alpha"],
        gate_threshold=profile["gate_threshold"],
        gate_advantage_decimals=profile["gate_decimals"],
    )
    state = torch.load(
        root / PROFILE / "model.pt", map_location="cpu", weights_only=True, mmap=True
    )
    files = root / "reacher-code"
    head = checked_import(files / "module.py").QuasimetricHead(192)
    for m, scope, n in ((net, "adapters.", 34), (head, "tdjepa.dist_head.", 6)):
        block = {k.removeprefix(scope): x for k, x in state.items() if k.startswith(scope)}
        require(len(block) == n, "Weight partition")
        m.load_state_dict(block, strict=True)
        m.eval().requires_grad_(False)
    # Input features already contain the context and futures. No backbone
    # forward pass, goal fitting, encoder substitution or synthetic actions.
    lewm = checked_import(files / "lewm.py").JEPA(None, None, None)
    time = checked_import(files / "jepa.py").JEPA(
        None,
        None,
        None,
        dist_head=head,
        planning_cost_mode="td_jepa",
        planning_cost_terminal_weight=0.3,
    )
    return net, lewm.eval(), time.eval(), lexicographic_integer_ranks


def score_fn(model):
    def run(trajectory, goal):
        return model.criterion(dict(predicted_emb=trajectory, goal_emb=goal[:, None, None, :]))

    return run


def features(d, rank):
    z = []
    for w in MODELS:
        z.append(F.layer_norm(d[w + "_future"][:, :, -1] - d[w + "_goal"][:, None], (192,)))
    return torch.cat([*z, rank.float()], -1)


@torch.no_grad()
def measure(models, batch):
    """Call both upstream criteria and check the exact features used by the released gate."""
    net, lewm, time, ranker = models
    callbacks = [score_fn(x) for x in (lewm, time)]
    captured = []
    hook = net.refiner.candidate_encoder.register_forward_pre_hook(
        lambda m, a: captured.append(a[0].detach().clone())
    )
    try:
        result = net.forward_from_features(
            **batch, lewm_criterion=callbacks[0], tdjepa_criterion=callbacks[1]
        )
    finally:
        hook.remove()
    ids = batch["candidate_ids"]
    ranks = []
    for name, fn in zip(MODELS, callbacks, strict=True):
        seq = net._full_trajectory(batch[name + "_context"], batch[name + "_future"])
        cost = fn(seq, batch[name + "_goal"])
        ranks.append(ranker(cost.double(), ids).double() / 62.0)
    ranked = torch.stack(ranks, -1)
    encoded = features(batch, ranked)
    require(len(captured) == 1 and torch.equal(captured[0], encoded), "Unequal scorer inputs")
    require(torch.equal(result.base_score, 0.4 * ranks[0] + 0.6 * ranks[1]), "Fusion inputs")
    require(torch.equal(ranker(result.final_gated_score, ids), result.target_ranks), "Reacher gate")
    choices = torch.stack([*ranks, ranker(result.base_score, ids), result.target_ranks], -1).argmin(
        1
    )
    return encoded, choices, ranked, result.gate_active
