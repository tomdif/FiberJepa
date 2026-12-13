"""Run the published four-task E5 INTACT Direct actor with its own task heads.

The released paper runtime has a different actor from the single-task E1
checkpoints. Load it only after verifying the source and checkpoint hashes.
The pinned ViT-Tiny constructor below avoids a separate pretraining package.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from fiber.data import Archive
from fiber.evaluate import Observations, close_env, make_env, save_result, solve_batch

from .data import TASKS, check, digest
from .develop import summarize
from .plain import SEEDS

REPO = Path("research/INTACT-JEPA")
HISTORY = "official"
RUNTIME = REPO / "paper_runtime"
MODEL = REPO / "checkpoints/PAPER_E5_GOAL_MANIFEST.json"
OUTPUT = Path("results/shared/intact")
CACHE = Path("scratch/e5")
CONFIG = {
    10: "5e46a485b314c2124c55ade2c0415a5ee22910efb9113e8736af45dbdb0a9d85",
    25: "0425c622ba7f6c40b0af9259cf6266dec358d21acb55846f9ac77223ab92b708",
}


def pinned():
    hashes = RUNTIME / "RUNTIME_SHA256SUMS"
    check(
        digest(hashes) == "dc1fe102b4918fbd1dd35f96e33d44b1ac40a802cdc0ab9ce6527027dce6d600",
        "Paper runtime",
    )
    for line in hashes.read_text().splitlines():
        checksum, name = line.split()
        check(digest(RUNTIME / name) == checksum, "Different " + name)
    check(
        digest(MODEL) == "18ca7a8f016c87c9cb1b43e9e7a537cf4ab805c628d42654cb502e41fdff22ed",
        "Checkpoint manifest",
    )
    check(not any(k.startswith("INVERSE_") for k in os.environ), "Remove actor overrides")
    return json.loads(MODEL.read_bytes())


def runtime():
    spec = importlib.util.spec_from_file_location("e5_settings", RUNTIME / "sitecustomize.py")
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    check(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "Deterministic setting")
    sys.path.insert(0, str(RUNTIME.resolve()))
    for name in ("module", "jepa"):
        if name in sys.modules:
            check(
                Path(sys.modules[name].__file__).resolve().parent == RUNTIME.resolve(),
                "Runtime conflict",
            )


def new_model(config):
    from hydra.utils import instantiate
    from transformers import ViTConfig, ViTModel

    # This is the ViT configuration in the original single-task adapter.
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
    return instantiate({**config, "encoder": vit})


def fingerprint(model):
    h = hashlib.sha256()
    for name, x in model.encoder.state_dict().items():
        h.update(name.encode())
        h.update(x.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


class Peer:
    step = 25

    def __init__(self, item, task, db, device, cache):
        shard = next(r for r in item["shards"] if r["task"] == task)
        path = cache / shard["path"]
        check(path.stat().st_size == shard["bytes"] and digest(path) == shard["sha256"], "Weights")
        config = path.parent / "config.json"
        output_dim = 5 * db.act.shape[-1]
        check(digest(config) == CONFIG[output_dim], "Unknown E5 configuration")
        model = new_model(json.loads(config.read_bytes()))
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        check(model.get_action_dim() == output_dim and not model.predict_residual, "Architecture")
        model.interpolate_pos_encoding = True
        model.actor_warmstart = True
        self.meta = dict(
            model="INTACT shared encoder E5 Direct",
            parameters=sum(p.numel() for p in model.parameters()),
            encoder=sum(p.numel() for p in model.encoder.parameters()),
            encoder_sha256=fingerprint(model),
            seed=item["seed"],
            ckpt=shard["sha256"],
            commit=self.step,
            horizon=5,
            device=device,
        )
        self.model = model.requires_grad_(False).eval().to(device)
        self.device = device
        a = db._f["action"][:]
        actions = a[np.isfinite(a).all(1)].astype(np.float64)
        self.mu = torch.as_tensor(actions.mean(0), device=device, dtype=torch.float32)
        self.sd = torch.as_tensor(actions.std(0), device=device, dtype=torch.float32)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device)

    def pixels(self, frame):
        rgb = torch.as_tensor(frame, device=self.device)
        x = (rgb.float() / 255 - self.mean) / self.std
        return x.permute(0, 3, 1, 2).contiguous()[:, None]

    @torch.inference_mode()
    def __call__(self, obs):
        actions = torch.as_tensor(obs.history, dtype=torch.float32, device=self.device)
        h = (actions - self.mu) / self.sd
        info = dict(
            pixels=self.pixels(obs.current),
            goal=self.pixels(obs.goal),
            action=h.reshape(len(h), 1, -1),
        )
        u = self.model.get_action(info, horizon=5)
        return (u.reshape(len(h), 25, -1) * self.sd + self.mu).cpu().numpy()


def probe(agent, db):
    ids = db.episodes.sample("val", n=2)
    inputs = Observations(db.frames(ids), db.frames(ids + 25), db.histories(ids), False)
    u = agent(inputs)
    check(
        u.shape == (2, 25, db.act.shape[1]) and np.isfinite(u).all() and u.std() > 1e-5,
        "Invalid control",
    )
    return dict(
        sha256=hashlib.sha256(u.tobytes()).hexdigest(),
        rms=float(np.linalg.norm(u) / np.sqrt(u.size)),
    )


def run(agent, db, envs, batch, seed, label, target, smoke):
    cap = 2 if smoke else 100 if label == HISTORY else 50
    panel = label if label == HISTORY else "lewm"
    rows = db.episodes.sample(panel, n=100 if label == HISTORY else 50, seed=seed)[:cap]
    params = dict(
        task=db.task,
        policy=agent.meta,
        history=label == HISTORY,
        n=cap,
        batch=batch,
        seed=seed,
        offset=25,
        budget=50,
        panel=label,
        smoke=smoke,
    )
    if target.exists():
        result = json.loads(target.read_bytes())
        check(
            result["config"] == params and [r["row"] for r in result["records"]] == list(rows),
            "Stale run",
        )
        return
    records = []
    for i in range(0, len(rows), batch):
        part, _ = solve_batch(
            agent,
            db,
            rows[i : i + batch],
            seed + i,
            history=label == HISTORY,
            save_actions=True,
            pool=envs,
        )
        records.extend(part)
    summary = summarize(records)
    save_result(target, dict(config=params, records=records, summary=summary))
    print(
        db.task, agent.meta["seed"], label, seed, summary["solved"], summary["by"]["25"], flush=True
    )


def main(seeds, tasks, device, cache, dest, smoke, batch):
    import cv2

    check(not smoke or dest != OUTPUT, "Smoke tests use a scratch folder")
    records = pinned()["training_seeds"]
    runtime()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(42)
    np.random.seed(42)
    for task in tasks:
        envs = []
        try:
            with Archive(task) as db:
                for item in records:
                    seed = item["seed"]
                    if seed not in seeds:
                        continue
                    agent = Peer(item, task, db, device, cache)
                    agent.meta["probe"] = probe(agent, db)
                    if not envs:
                        for _ in range(min(batch, 2 if smoke else 50)):
                            envs.append(make_env(task))
                    for name, group in (("cold", (42,)), (HISTORY, (0, 1, 42))):
                        for key in group:
                            target = dest / task / f"s{seed}_{name}_{key}.json"
                            run(agent, db, envs, batch, key, name, target, smoke)
                    del agent
        finally:
            for e in envs:
                close_env(e)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    cli.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--dest", type=Path, default=OUTPUT)
    cli.add_argument("--cache", type=Path, default=CACHE)
    cli.add_argument("--batch", type=int, default=10)
    cli.add_argument("--smoke", action="store_true")
    main(**vars(cli.parse_args()))
