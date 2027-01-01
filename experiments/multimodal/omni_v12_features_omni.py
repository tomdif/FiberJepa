"""Check identical RGB observations and fixed command effects on two runtimes."""

import argparse
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import torch

from fiberjepa import omni_v5

from .omni_v12_cache import file_digest, save_json

WEIGHT = "5da9438335c3d31518bc696b1b8150cc271161b002416af885827b1bc2663e95"
TASKS = ["pusht", "tworoom", "reacher", "cube"]


@torch.inference_mode()
def run(root, name):
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.15)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(0)
    model = omni_v5.load(
        Path("models/multimodal/fiber_v5_omni.pt"), sha256=WEIGHT, device="cuda", attach_ssl=True
    ).model
    model._ssl.load_vision()
    model.eval().requires_grad_(False)
    path = Path("results/multimodal/omni_v12/pod_probe")
    path.mkdir(exist_ok=True, parents=True)
    report = dict(
        source=file_digest(Path(__file__)),
        core=file_digest(Path(omni_v5.__file__)),
        sha=WEIGHT,
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        transformers=importlib.metadata.version("transformers"),
        inputs={},
    )
    for task in TASKS:
        src = root / "scratch/v12_registry" / (task + "_joint.npz")
        reg = root / "results/multimodal/omni_v12/foundation" / (task + ".json")
        assert file_digest(src) == json.loads(reg.read_text())["parts"]["joint"]["sha"]
        with np.load(src) as t:
            x = torch.from_numpy(t["rgb"][np.r_[0:8, 256:264]].copy())
            dim = int(t["axes"])
        s = model._ssl
        _, z = s.encode_rgb_world(x)
        p = model.omni5.vision_disreg.encode_patches(z)
        obs, goal = p.chunk(2)
        mask = torch.zeros(8, 8, device="cuda")
        mask[:, :dim] = 1
        fixed = torch.linspace(-0.6, 0.6, 8 * 4 * 8, device="cpu").reshape(8, 4, 8).cuda() * mask[:, None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model.omni5.world.rollout_twin(obs, torch.zeros_like(obs), fixed[:, None], mask)[0][:, 0]
        single = torch.cat(
            [
                model.omni5.vision_disreg.encode_patches(s.encode_rgb_world(x[[i, i + 8]])[1])[:1]
                for i in range(8)
            ]
        )
        dist = (goal - obs).square().mean((1, 2))
        delta = (single - obs).square().mean((1, 2))
        f = path / f"{name}_{task}.npz"
        assert not f.exists()
        np.savez_compressed(
            f,
            p=p.float().cpu().numpy(),
            pred=pred.float().cpu().numpy(),
            single=single.float().cpu().numpy(),
            z=z[:, ::16].float().cpu().numpy(),
        )
        report["inputs"][task] = dict(
            input=file_digest(src), out=file_digest(f), gap=dist.tolist(), batch=delta.tolist()
        )
        print(task, float(dist.mean()), float(delta.mean()), flush=True)
    save_json(path / (name + ".json"), report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--name", choices=["a100", "rtx"], required=True)
    run(**vars(parser.parse_args()))
