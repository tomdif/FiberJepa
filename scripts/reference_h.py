"""Rerun the pinned H-JEPA release with its solver, tasks and pairing rules intact."""

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
os.environ["HJEPA_HOME"] = str(Path("data/hjepa").resolve())
os.environ["HF_HUB_OFFLINE"] = "1"
repo = Path("research/H-JEPA").resolve()
sys.path.insert(0, str(repo / "h_jepa"))

import numpy as np
import planning_eval
import torch
from omegaconf import OmegaConf

from scripts.get_hjepa import FILES, download
from scripts.get_hweights import BEST, INFO, fetch

# Inspected globals from the pinned LFS objects. Never resolve names from a pickle.
MODULES = {
    "loss": "InverseDynamicsLoss InverseDynamicsModel",
    "models.encoders.seq_encoder": "PerStepMLP SequenceEncoder SequenceMLPEncoder",
    "models.hjepa": "HJEPA",
    "models.jepa": "FusionEncoder JEPA ProjectedEncoder ProjectedPredictor",
    "models.module": "Attention CLSDecoder ConditionalBlock Embedder FeedForward MLP ResidualLatentMLP Transformer",
    "models.predictors.predictors": (
        "ARPredictor CausalTransformerPredictor _CTAttention _CTConditionalBlock "
        "_CTFeedForward _CTTransformer"
    ),
    "numpy._core.multiarray": "_reconstruct scalar",
    "numpy": "dtype ndarray",
    "sklearn.preprocessing._data": "StandardScaler",
    "torch._C._nn": "gelu",
    "torch.nn.functional": "relu",
    "torch.nn": (
        "GELU MultiheadAttention ReLU SiLU Softmax BatchNorm1d ModuleDict ModuleList "
        "Sequential Conv1d Conv2d Dropout Identity Linear LayerNorm TransformerEncoder "
        "TransformerEncoderLayer"
    ),
    "torch.nn.modules.linear": "NonDynamicallyQuantizableLinear",
    "transformers.activations": "GELUActivation",
    "transformers.models.vit.configuration_vit": "ViTConfig",
    "transformers.models.vit.modeling_vit": (
        "ViTAttention ViTEmbeddings ViTLayer ViTMLP ViTModel ViTPatchEmbeddings"
    ),
}


def reviewed():
    names = [
        getattr(importlib.import_module(mod), key)
        for mod, attrs in MODULES.items()
        for key in attrs.split()
    ]
    return names + [
        type(np.dtype(kind)) for kind in ("f8", "f4", "f2", "i8", "i4", "u1", "bool", "U", "S")
    ]


def run(env, model, seed, inspect=False, limit=None, secondary=False):
    if secondary and (env, model) != ("droid", "hjepa_l2"):
        raise ValueError("The secondary solver rate is specific to DROID H-JEPA L2.")
    plan = "flat" if model == "lewm" else model.split("_")[-1]
    name = f"{env}_{model}"
    prefix = f"{env}/{name}/seed{seed}/"
    key = prefix + name + "_object.ckpt"
    ckpt = fetch(key)
    fetch(prefix + "normalizer.pt")
    assert str(Path(planning_eval.swm.__file__).resolve().parent) == str(repo / "stable_worldmodel")
    with torch.serialization.safe_globals(reviewed()):
        obj = torch.load(ckpt, map_location="cpu", weights_only=True)
        n = sum(p.numel() for p in obj.parameters())
        print(name, seed, n, "parameters", flush=True)
        if inspect:
            return
        obj = obj.cuda()
        droid = env == "droid"
        if droid:
            import droid_eval
        for planner_seed in [1, 2, 3] if droid else [seed]:
            cfg = OmegaConf.load(repo / f"h_jepa/config/eval/{env}_{plan}.yaml")
            cfg.policy = str(ckpt.resolve())
            cfg.seed = planner_seed
            suffix = f"seed{seed}" + (f"/p{planner_seed}" if droid else "")
            root = "smoke" if limit else "reference"
            output_name = model
            if secondary:
                # droid_eval.py's header lists a different top-level rate from
                # the evaluation shell script and config. Preserve both cells.
                assert cfg.solver.solvers.level2.optimizer_kwargs.lr == 0.3
                cfg.solver.solvers.level2.optimizer_kwargs.lr = 0.01
                output_name = f"{model}_lr001"
            dest = Path(f"results/hjepa/{root}/{env}/{output_name}/{suffix}")
            dest.mkdir(parents=True, exist_ok=True)
            cfg.output.dir = str(dest.resolve())
            if not droid:
                assert cfg.load_eval_trajs_path.endswith(FILES[env][0])
                cfg.load_eval_trajs_path = str(download(env).resolve())
            if limit:
                if droid:
                    cfg.num_eval = limit
                else:
                    cfg.eval.num_eval = limit
            meta = dict(
                env=env,
                model=model,
                seed=seed,
                planner_seed=planner_seed,
                parameters=n,
                checkpoint=INFO["files"][key],
                normalizer=INFO["files"][prefix + "normalizer.pt"],
                revision=INFO["revision"],
                torch=str(torch.__version__),
                limit=limit,
            )
            if droid:
                meta["solver_lr"] = (
                    [float(cfg.solver.optimizer_kwargs.lr)]
                    if plan == "flat"
                    else [float(v.optimizer_kwargs.lr) for v in cfg.solver.solvers.values()]
                )
                meta["secondary"] = secondary
            rec = dest / "release.json"
            if rec.exists():
                assert json.loads(rec.read_text()) == meta
            rec.write_text(json.dumps(meta, indent=2) + "\n")
            if droid:
                droid_eval.run_clip_eval(cfg, model=obj, results_dir=dest)
            else:
                planning_eval.run_planning_eval(cfg, model=obj, results_dir=dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("env", choices=[*BEST, "droid"])
    p.add_argument("--model", nargs="+")
    p.add_argument("--seed", type=int, nargs="+")
    p.add_argument("--inspect", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument(
        "--secondary-droid-hjepa",
        action="store_true",
        help="Additional H-JEPA L2 setting from the DROID source comment, stored separately",
    )
    x = p.parse_args()
    if x.secondary_droid_hjepa:
        if x.env != "droid" or (x.model and x.model != ["hjepa_l2"]):
            p.error("--secondary-droid-hjepa only applies to DROID hjepa_l2")
        x.model = ["hjepa_l2"]
    seeds = x.seed or ([1, 1000, 10000] if x.env == "droid" else [42, 43, 44])
    models = x.model or (
        ["hjepa_l2", "hwm_l2", "lewm"]
        if x.env == "droid"
        else [BEST[x.env], "lewm"] + (["hwm_l3"] if x.env == "fourroom" else [])
    )
    for model in models:
        for seed in seeds:
            run(x.env, model, seed, x.inspect, x.limit, x.secondary_droid_hjepa)
