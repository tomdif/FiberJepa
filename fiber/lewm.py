"""LeWorldModel reference. Use released state dict, class, criterion, and CEM implementation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import requests
import torch
from torch import nn

from .data import Archive
from .evaluate import sha

HASHES = {
    "pusht": "48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607",
    "tworoom": "566f223624ea4bfb39dbfe6ae731198dd6ea73b7b8919fed6b1ecafca810f7dd",
    "reacher": "eb70b1fd5409f8f81875d62f5ee5a20dd220a3128a477de66b5760f475f0f469",
    "cube": "2839a907362f403f9136383016e91774373a295d958ae75121791f22a9fddf89",
}


def files(task, root="data"):
    name = "tworooms" if task == "tworoom" else task
    base = f"https://huggingface.co/quentinll/lewm-{name}/resolve/main/"
    d = Path(root) / "lewm" / task
    d.mkdir(exist_ok=True, parents=True)
    for filename in ("config.json", "weights.pt"):
        path = d / filename
        if not path.exists():
            r = requests.get(base + filename, timeout=(20, 90))
            r.raise_for_status()
            path.write_bytes(r.content)
    if sha(d / "weights.pt") != HASHES[task]:
        raise IOError("Unexpected LeWM weights")
    return d


def get_reference(task, device, root="data"):
    from stable_worldmodel.wm.lewm.lewm import LeWM
    from stable_worldmodel.wm.lewm.module import MLP, Embedder, Predictor
    from transformers import ViTConfig, ViTModel

    d = files(task, root)
    cfg = json.loads((d / "config.json").read_text())
    enc = ViTModel(
        ViTConfig(
            hidden_size=192,
            num_hidden_layers=12,
            num_attention_heads=3,
            intermediate_size=768,
            patch_size=14,
            image_size=224,
        ),
        add_pooling_layer=False,
    )

    def clean(name):
        return {k: v for k, v in cfg[name].items() if not k.startswith("_") and k != "norm_fn"}

    model = LeWM(
        enc,
        Predictor(**clean("predictor")),
        Embedder(**clean("action_encoder")),
        MLP(**clean("projector"), norm_fn=nn.BatchNorm1d),
        MLP(**clean("pred_proj"), norm_fn=nn.BatchNorm1d),
    )
    state = torch.load(d / "weights.pt", map_location="cpu", weights_only=True)
    # The original HF ViT state dict follows Transformers v4. In v5 only
    # names change, so use a one-to-one mapping and still load strictly.
    if hasattr(enc, "layers") and "encoder.encoder.layer.0.layernorm_before.bias" in state:

        def rename(k):
            if not k.startswith("encoder.encoder.layer."):
                return k
            for old, new in [
                ("encoder.encoder.layer.", "encoder.layers."),
                (".attention.attention.query.", ".attention.q_proj."),
                (".attention.attention.key.", ".attention.k_proj."),
                (".attention.attention.value.", ".attention.v_proj."),
                (".attention.output.dense.", ".attention.o_proj."),
                (".intermediate.dense.", ".mlp.fc1."),
                (".output.dense.", ".mlp.fc2."),
            ]:
                k = k.replace(old, new)
            return k

        v5 = {rename(k): v for k, v in state.items()}
        assert len(v5) == len(state)
        state = v5
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).to(device)


class LeWMPolicy:
    def __init__(self, task, device="cuda", root="data", seed=42, samples=300, iters=30):
        import stable_worldmodel as swm
        from sklearn.preprocessing import StandardScaler

        self.model = get_reference(task, device, root)
        self.device = device
        with Archive(task, root) as db:
            a = db._f["action"][:]
            self.na = a.shape[1]
            self.scaler = StandardScaler().fit(a[~np.isnan(a).any(1)])
        self.solver = swm.solver.CEMSolver(
            model=self.model,
            batch_size=1,
            num_samples=samples,
            var_scale=1.0,
            n_steps=iters,
            topk=samples // 10,
            device=device,
            seed=seed,
        )
        self.meta = dict(
            model="LeWM",
            ckpt=HASHES[task],
            seed=seed,
            n=samples,
            iters=iters,
            topk=samples // 10,
            parameters=sum(p.numel() for p in self.model.parameters()),
            device=device,
        )

    def pixels(self, x):
        t = torch.as_tensor(np.ascontiguousarray(x)).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        return (
            (t - t.new_tensor([0.485, 0.456, 0.406])[None, :, None, None])
            / t.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        )[:, None]

    def __call__(self, obs):
        import stable_worldmodel as swm
        from gymnasium.spaces import Box

        n = len(obs.current)
        info = {
            "pixels": self.pixels(obs.current),
            "goal": self.pixels(obs.goal),
            "action": torch.zeros(n, 1, self.na),
        }
        self.solver.configure(
            action_space=Box(-1.0, 1.0, shape=(n, self.na), dtype=np.float32),
            n_envs=n,
            config=swm.PlanConfig(horizon=5, receding_horizon=5, action_block=5),
        )
        a = self.solver.solve(info)["actions"].cpu().numpy().reshape(-1, self.na)
        return self.scaler.inverse_transform(a).reshape(n, 25, self.na)
