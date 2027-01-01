"""Apply the fixed one-camera recrop comparison to the H-JEPA public clips.
Use only two RGB images. Score after inference with the public implementation.
"""

import sys
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_droid_recrop as crop
from . import omni_v12_droid_stationary as station
from .omni_v12_droid_arc import SEEDS, path, score
from .omni_v12_droid_path_cache import CLIPS, OUT, UP, digest, load
from .omni_v12_droid_path_score import benchmark_answers, benchmark_inputs
from .omni_v12_droid_response import exact

ROOT = OUT / "roll_public"


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    sys.path.insert(0, str(UP))
    from traj_metrics import frechet_skill_over_floor

    images, records = benchmark_inputs()
    plan = dict(
        source=digest(Path(__file__)),
        training=digest(station.RESULT / "plan.json"),
        rule=digest(crop.ROOT / "plan.json"),
        records=records,
        metric=digest(UP / "traj_metrics.py"),
        data=digest(CLIPS),
        seeds=SEEDS,
        primary="Secondary public H-JEPA 16. Same 8-candidate scoring policy. Report base and mean without selecting crops, same three fits. No physical execution.",
    )
    exact(ROOT / "plan.json", plan)
    x = torch.as_tensor(images).cuda()
    methods = {}
    for seed in SEEDS:
        ck = station.RESULT / "flow" / f"s{seed}_8500.pt"
        assert digest(ck) == load(ck.with_suffix(".json"))["weights"]
        m = station.Anchored()
        m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True)["state"])
        m.eval().cuda().to(memory_format=torch.channels_last)
        bank, values = crop.candidates(m, x)
        weights = torch.softmax(values[:, 0, :8] / 0.045, dim=-1)
        for key, a in [
            ("base", bank[:, 0]),
            ("average", bank[:, :8].mean(1)),
            ("score", torch.einsum("bh,bhtc->btc", weights, bank[:, :8])),
        ]:
            pred = a.cpu().numpy()
            methods[f"{key}_{seed}"] = (digest(ck), path(pred[:, -1], pred))
    gt = benchmark_answers()
    exact(ROOT / "truth.json", dict(plan=digest(ROOT / "plan.json"), actual=gt[:, :, :3].tolist()))
    for k, (proof, a) in methods.items():
        # Metric consumes the translation component.
        v, radius = score(a, gt)
        native = [frechet_skill_over_floor(b, y)[0] for b, y in zip(a, gt, strict=True)]
        np.testing.assert_allclose(v, native, atol=1.0e-8)
        exact(
            ROOT / f"{k}.json",
            dict(weights=proof, plan=digest(ROOT / "plan.json"), actions=a.tolist(), skills=v.tolist()),
        )
        print(k, round(100 * v.mean(), 2), flush=True)


if __name__ == "__main__":
    run()
