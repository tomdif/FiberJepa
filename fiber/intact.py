"""Adapter for the released single-task E1 INTACT weights. Inference only."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import Archive
from .evaluate import sha


def get_model(task, seed, device="cpu", root="data", code=None):
    repo = Path(
        code or os.getenv("INTACT_CODE", Path(__file__).resolve().parents[2] / "INTACT-JEPA")
    )
    if not (repo / "jepa.py").is_file():
        raise FileNotFoundError("Point INTACT_CODE to zju3dv/INTACT-JEPA at d6e40c0")
    from transformers import ViTConfig, ViTModel

    sys.path.insert(0, str(repo))
    try:
        from jepa import JEPA
        from module import MLP, ARPredictor, Embedder, IntentActionActor
    finally:
        sys.path.pop(0)
    path = next(
        (Path(root) / "intact" / f"s{seed}" / "checkpoints").glob(
            f"intact_goal_{task}_s{seed}_*/*.pt"
        )
    )
    a = 25 if task == "cube" else 10
    vit = ViTModel(
        ViTConfig(
            image_size=224,
            patch_size=14,
            hidden_size=192,
            num_hidden_layers=12,
            num_attention_heads=3,
            intermediate_size=768,
        ),
        add_pooling_layer=False,
        use_mask_token=False,
    )
    model = JEPA(
        encoder=vit,
        predictor=ARPredictor(
            num_frames=3,
            depth=6,
            heads=16,
            mlp_dim=2048,
            input_dim=192,
            hidden_dim=192,
            output_dim=192,
            dim_head=64,
            dropout=0.1,
        ),
        action_encoder=Embedder(input_dim=a, emb_dim=192),
        projector=MLP(192, 2048, 192, norm_fn=nn.BatchNorm1d),
        pred_proj=MLP(192, 2048, 192, norm_fn=nn.BatchNorm1d),
        intent_actor=IntentActionActor(embed_dim=192, action_emb_dim=192, action_dim=a),
        intent_mode="goal_displacement",
        predict_residual=False,
    )
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    model.requires_grad_(False).eval().to(device)
    return model, path


class Intact:
    def __init__(self, task, seed=0, device="cpu", root="data", code=None):
        self.task = task
        self.model, p = get_model(task, seed, device, root, code)
        self.device = device
        self.meta = dict(
            model="INTACT Direct E1 reproduction", seed=seed, ckpt=sha(p), device=device
        )
        # Match the release: per primitive action, exclude NaN rows.
        with Archive(task, root) as db:
            act = db._f["action"][:]
        act = act[np.isfinite(act).all(1)].astype(np.float64)
        self.mu = torch.as_tensor(act.mean(0), device=device, dtype=torch.float32)
        self.sd = torch.as_tensor(act.std(0), device=device, dtype=torch.float32)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device)

    def pixels(self, frames):
        x = torch.as_tensor(np.ascontiguousarray(frames), device=self.device)
        return ((x.float() / 255.0 - self.mean) / self.std).permute(0, 3, 1, 2).contiguous()

    def encode(self, frames, chunk=64):
        z = []
        for i in range(0, len(frames), chunk):
            pixels = self.pixels(frames[i : i + chunk])
            z.append(self.model.encode({"pixels": pixels[:, None]})["emb"][:, 0])
        return torch.cat(z)

    def encode_history(self, hist):
        h = torch.as_tensor(hist, device=self.device, dtype=torch.float32)
        return ((h - self.mu) / self.sd).flatten(1)

    def from_z(self, z, g, h, horizon=5, return_emb=False):
        model = self.model
        states = z[:, None]
        prev = h[:, None]
        actions = []
        for k in range(horizon):
            cur = states[:, -1]
            u = model.goal_intent(cur, g, horizon - k)
            emb = model.action_encoder(prev[:, -1:])[:, -1]
            a = model.intent_actor.action_mean(cur, u, emb)
            actions.append(a)
            states, prev = model.rollout_one_step(states, a, prev, 3)
        raw = torch.stack(actions, 1).view(len(z), horizon * 5, -1) * self.sd + self.mu
        return (raw, states[:, 1:]) if return_emb else raw

    def __call__(self, obs):
        z, g = self.encode(np.concatenate([obs.current, obs.goal])).chunk(2)
        h = self.encode_history(obs.history)
        return self.from_z(z, g, h).cpu().numpy()


def verify(policy, obs):
    """Check equivalence of the cached-latent path and released Direct code."""
    h = policy.encode_history(obs.history)
    ref = policy.model.get_action(
        {
            "pixels": policy.pixels(obs.current)[:, None],
            "goal": policy.pixels(obs.goal)[:, None],
            "action": h[:, None],
        },
        horizon=5,
    )
    expected = ref.view(len(h), 25, -1) * policy.sd + policy.mu
    delta = np.abs(expected.cpu().numpy() - policy(obs))
    return {"max_abs": float(delta.max()), "mean_abs": float(delta.mean())}
