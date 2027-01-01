"""Future-goal inversion on fixed recordings. No candidate menu supplied."""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_goal_gradient as policy
from . import omni_v12_nine_eval as trial
from .omni_v12_cache import file_digest, save_json

stamp = trial.stamp
prior = trial.prior
held = trial.held
extra = trial.extra
f = trial.f
OUT = trial.OUT.parent / "goal_gradient"
CHUNK = 16


@torch.no_grad()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.19)
    f.seed(8435)
    net, ssl = held.get.load()
    earlier, baseline = prior.load()
    models, weights = trial.load()
    trained = {
        f"{prefix}_{k}": v
        for prefix, heads in [("seven", earlier), ("nine", models)]
        for k, v in heads.items()
        if k.startswith("matched_")
    }
    groups = {}
    parents = {}
    for source in (held, extra, stamp.data):
        parent = source.OUT / "plan.json"
        spec = f.read(parent)
        assert spec["model"] == held.get.WEIGHT and source.input_plan() == spec["registry"]
        parents[source.OUT.name] = file_digest(parent)
        for t, reg in spec["registry"].items():
            if t not in groups or source == stamp.data:
                label = "later_" + t if source == stamp.data else t
                groups[label] = (source, t, reg)
    assert len(groups) == 23

    plan = dict(
        model=held.get.WEIGHT,
        code=file_digest(Path(__file__)),
        parents=parents,
        training=file_digest(trial.training.OUT / "plan.json"),
        early=file_digest(prior.training.OUT / "plan.json"),
        policy=file_digest(Path(policy.__file__)),
        reader=file_digest(Path(trial.__file__)),
        weights=weights,
        baseline=baseline,
        groups={k: [s.OUT.name, t] for k, (s, t, r) in groups.items()},
        step=policy.STEP,
        batch=CHUNK,
        criterion="For all earlier and later panels and both groups of frozen models use images 3 and 4, the last individual command of block 3 and goal image 10. Apply a shared correction of active-axis RMS 0.05 to hold and clip. Measure RMSE versus recorded block 4 and alignment with its departure from hold. Primary is nine-source goal gradient minus stationary gradient, compared with hold and the next episode goal cyclically. Report raw and stationary directions and repetition controls. No access to candidate actions or intermediate future frames, no domain weighting or model selection. Complete every panel before analysis.",
    )
    path = OUT / "plan.json"
    OUT.mkdir(exist_ok=True, parents=True)
    if path.exists():
        assert f.read(path) == plan
    else:
        save_json(path, plan)
    lock = file_digest(path)
    print("sealed", lock, flush=True)
    for group, (source, t, reg) in groups.items():
        tic = time.monotonic()
        dest = OUT / (group + ".json")
        if dest.exists():
            assert f.read(dest)["plan"] == lock
            continue
        x, u = source.get_data(t, reg)
        assert len(x) == len(reg["ids"]) and u.shape[:3] == (len(x), 10, 4)
        later = source == stamp.data
        if later:
            meta = stamp.OUT / (t + ".json")
            archive = f.read(meta)
            assert archive["plan"] == parents[source.OUT.name]
        rows = []
        sequences = []
        for i, rgb in enumerate(x):
            if later:
                prev = archive["rows"][i]
            else:
                meta = source.OUT / t / f"case_{i:03}.json"
                prev = f.read(meta)
                assert prev["plan"] == parents[source.OUT.name]
            images = np.stack([cv2.resize(a, (224, 224), interpolation=cv2.INTER_LINEAR) for a in rgb])
            assert f.sha(images) == prev["images"] and reg["ids"][i] == prev["episode"] and prev["i"] == i
            np.testing.assert_array_equal(u[i], prev["actions"])

            subset = images[[3, 4, 10]].copy()
            z = net.vision_disreg.encode_patches(ssl.encode_rgb_world(torch.from_numpy(subset))[1]).float()
            sequences.append(z)
            rows.append(
                dict(i=i, other=(i + 1) % len(x), original=file_digest(meta), observations=f.sha(subset))
            )
        z = torch.stack(sequences)
        goals = z[:, 2]
        negative = goals.roll(-1, 0)
        d = u.shape[-1]
        a = torch.tensor(u[:, 3, -1], device=z.device, dtype=torch.float).clamp(-1, 1)
        last = torch.nn.functional.pad(a, (0, 8 - d))
        mask = torch.zeros_like(last)
        mask[:, :d] = 1
        outputs = {}
        for k, head in trained.items():
            moves = []
            for j in range(0, len(z), CHUNK):
                part = slice(j, j + CHUNK)
                now = z[part, 1]
                update = policy.aim(
                    head, now, now - z[part, 0], goals[part], negative[part], last[part], mask[part]
                )
                moves.append(update)
            y = torch.cat(moves)
            assert y.isfinite().all() and not y[:, :, d:].any()
            outputs[k] = y[:, :, :d].tolist()
        save_json(
            dest, dict(plan=lock, group=group, rows=rows, updates=outputs, seconds=time.monotonic() - tic)
        )
        print(group, len(rows), round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    run()
