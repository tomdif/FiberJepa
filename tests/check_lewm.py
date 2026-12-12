"""Compare the frozen original HF-v4 model/transform to the scoring adapter.

Run first with PYTHONPATH=external/vit4:. and --original. Then run without
the overlay. The comparison uses the exact same validation pixels and action
candidates. Requires the release at research/le-wm (8edfeb3).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torchvision.transforms import v2

from fiber.data import TASKS, Archive
from fiber.evaluate import save_result
from fiber.lewm import LeWMPolicy


def original_model(task):
    from transformers import ViTConfig, ViTModel

    sys.path.insert(0, str(Path("research/le-wm").resolve()))
    from jepa import JEPA
    from module import MLP, ARPredictor, Embedder
    from torch import nn

    d = Path("data/lewm") / task
    cfg = json.loads((d / "config.json").read_text())
    enc = ViTModel(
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

    def block(cls, k):
        return cls(**{key: val for key, val in cfg[k].items() if key != "_target_"})

    def proj(k):
        return MLP(
            input_dim=cfg[k]["input_dim"],
            output_dim=cfg[k]["output_dim"],
            hidden_dim=cfg[k]["hidden_dim"],
            norm_fn=nn.BatchNorm1d,
        )

    net = JEPA(
        encoder=enc,
        predictor=block(ARPredictor, "predictor"),
        action_encoder=block(Embedder, "action_encoder"),
        projector=proj("projector"),
        pred_proj=proj("pred_proj"),
    )
    net.load_state_dict(
        torch.load(d / "weights.pt", map_location="cpu", weights_only=True), strict=True
    )
    return net.eval().requires_grad_(False)


@torch.inference_mode()
def main():
    import transformers

    p = argparse.ArgumentParser()
    p.add_argument("--original", action="store_true")
    o = p.parse_args()
    assert transformers.__version__.split(".")[0] == ("4" if o.original else "5")
    torch.set_num_threads(2)
    transform = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            v2.Resize(224),
        ]
    )
    records = {}
    for task in TASKS:
        with Archive(task) as db:
            idx = db.episodes.sample("val", n=8, seed=231)
            a = db.frames(idx)
            g = db.frames(idx + 25)
            na = db.act.shape[1]
        pt = Path(f"scratch/{task}_lewm_ref.npz")
        if o.original:
            model = original_model(task)

            def preprocess(img):
                return torch.stack([transform(im) for im in img])[:, None]
        else:
            policy = LeWMPolicy(task, device="cpu")
            model = policy.model
            preprocess = policy.pixels
        pixels = preprocess(a)
        goals = preprocess(g)
        eps = torch.randn(8, 48, 5, na * 5, generator=torch.Generator().manual_seed(92))
        emb = model.encode(dict(pixels=pixels))["emb"]
        costs = []
        pred = []
        for i in range(8):
            info = dict(
                pixels=pixels[i : i + 1, None].expand(-1, 48, -1, -1, -1, -1),
                goal=goals[i : i + 1, None].expand(-1, 48, -1, -1, -1, -1),
                action=torch.zeros((1, 48, 1, na)),
            )
            costs.append(model.get_cost(info, eps[i : i + 1]))
            pred.append(info["predicted_emb"])
        data = dict(
            pixels=pixels.numpy(),
            emb=emb.numpy(),
            pred=torch.cat(pred).numpy(),
            cost=torch.cat(costs).numpy(),
        )
        if o.original:
            np.savez(pt, **data)
            print(task, pt)
        else:
            with np.load(pt) as ref:
                record = {}
                for key, x in data.items():
                    y = ref[key]
                    record[key] = dict(
                        max_abs=float(np.max(np.abs(x - y))),
                        rms_relative=float(np.linalg.norm(x - y) / np.linalg.norm(y)),
                    )
                record["same_winner"] = int(sum(data["cost"].argmin(1) == ref["cost"].argmin(1)))
                print(task, record, flush=True)
                records[task] = record
    if records:
        save_result("results/checks/lewm.json", records)
        assert all(
            r["pixels"]["max_abs"] == 0
            and r["cost"]["rms_relative"] < 1e-4
            and r["same_winner"] == 8
            for r in records.values()
        )


if __name__ == "__main__":
    main()
