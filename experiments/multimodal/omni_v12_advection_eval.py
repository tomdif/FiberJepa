"""Compare full patch forecasts on the same observations and commands.

Keep the earlier frozen model's saved scores and choice from the existing
archive. This avoids rerunning the baseline with a different batch size.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_advection_fit as training
from . import omni_v12_motion_check as gate
from . import omni_v12_outcomes as held
from . import omni_v12_unseen as extra
from .omni_v12_cache import file_digest, save_json

policy = training.policy
f = held.f
OUT = training.OUT.parent / "advection_eval"


def load():
    fit = training.OUT / "plan.json"
    spec = f.read(fit)
    assert (
        spec["code"] == file_digest(Path(training.__file__))
        and spec["model"] == held.get.WEIGHT
        and spec["policy"] == file_digest(Path(policy.__file__))
    )
    models = {}
    weights = {}
    for kind in spec["kinds"]:
        for s in spec["seeds"]:
            ck = training.OUT / kind / f"seed_{s}.pt"
            info = f.read(ck.with_suffix(".json"))
            assert info["plan"] == file_digest(fit) and info["sha"] == file_digest(ck)
            state = torch.load(ck, map_location="cpu", weights_only=True)
            assert state["plan"] == info["plan"] and state["seed"] == s and state["kind"] == kind
            name = f"{kind}_{s}"
            model = policy.Dynamics()
            model.load_state_dict(state["state"])
            models[name] = model.cuda().eval().requires_grad_(False)
            weights[name] = info["sha"]
    return models, weights


def forecast(models, current, velocity, actions, order):
    assert len(current) == len(velocity) == len(actions) == 6 and order.shape == (6, 6)
    d = actions.size(-1)
    mask = current.new_zeros(72, 8)
    mask[:, :d] = 1
    controls = torch.nn.functional.pad(actions[order].flatten(0, 1), (0, 8 - d)).repeat(2, 1, 1)
    z = current.repeat_interleave(6, dim=0).repeat(2, 1, 1)
    vel = torch.cat([torch.zeros_like(current), velocity]).repeat_interleave(6, dim=0)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        return {name: head(z, vel, controls, mask).view(2, 6, 6, 256, 256) for name, head in models.items()}


def measure(z, actions, prev, models):
    order = torch.tensor(prev["order"], device=z.device)
    u = torch.as_tensor(actions, device=z.device).float().clamp(-1, 1)
    cur = z[4:10]
    current_motion = cur - z[3:9]
    preds = forecast(models, cur, current_motion, u[4:], order)
    target = z[5:11]
    copy = (cur - target).square().mean((-1, -2))
    scores = {name: (y - target[None, :, None]).square().mean((-1, -2)).tolist() for name, y in preds.items()}
    selected = gate.conservative(
        torch.tensor(prev["trust"]["copy"]), torch.tensor(prev["trust"]["distances"])
    )
    assert selected == prev["selection"]
    return dict(copy=copy.tolist(), selected=selected, scores=scores)


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.18)
    f.seed(8435)
    net, ssl = held.get.load()
    models, weights = load()
    path = OUT / "plan.json"
    OUT.mkdir(exist_ok=True, parents=True)
    groups = {}
    parents = {}
    for source in (held, extra):
        parent = source.OUT / "plan.json"
        old = f.read(parent)
        assert old["model"] == held.get.WEIGHT and old["code"] == file_digest(Path(source.__file__))
        assert source.input_plan() == old["registry"]
        parents[source.OUT.name] = file_digest(parent)
        for t, reg in old["registry"].items():
            if t not in groups:
                groups[t] = (source, reg)
    plan = dict(
        model=held.get.WEIGHT,
        code=file_digest(Path(__file__)),
        policy=file_digest(Path(policy.__file__)),
        gate=file_digest(Path(gate.__file__)),
        training=file_digest(training.OUT / "plan.json"),
        weights=weights,
        parents=parents,
        registry={k: v[0].OUT.name for k, v in groups.items()},
        criterion="Primary is matched with the existing conservative decision from earlier transitions. Compare the actual command forecasting error and retrieval against v10 on original shuffled six-way menus, ties fractional. No velocity for primary. Report always-on and previous observed velocity as diagnostics. Resample entire recordings, pair camera views, and keep all panels separate. All 14 panels must finish. Previously inspected data, no per-domain selection.",
    )
    if path.exists():
        assert f.read(path) == plan
    else:
        save_json(path, plan)
    lock = file_digest(path)
    print("sealed", lock, flush=True)
    for t, (source, reg) in groups.items():
        out = OUT / (t + ".json")
        if out.exists():
            assert f.read(out)["plan"] == lock
            continue
        tic = time.monotonic()
        x, u = source.get_data(t, reg)
        assert len(x) == len(reg["ids"]) and u.shape[:3] == (len(x), 10, 4)
        rows = []
        for i, rgb in enumerate(x):
            src = source.OUT / t / f"case_{i:03}.json"
            prev = f.read(src)
            images = np.stack([cv2.resize(a, (224, 224), interpolation=cv2.INTER_LINEAR) for a in rgb])
            assert (
                prev["images"] == f.sha(images)
                and prev["plan"] == parents[source.OUT.name]
                and prev["i"] == i
            )
            assert prev["episode"] == reg["ids"][i] and prev["domain"] == t
            np.testing.assert_array_equal(u[i], prev["actions"])
            z = net.vision_disreg.encode_patches(ssl.encode_rgb_world(torch.from_numpy(images))[1]).float()
            rows.append(dict(i=i, original=file_digest(src), **measure(z, u[i], prev, models)))
        save_json(out, dict(plan=lock, source=t, rows=rows, seconds=time.monotonic() - tic))
        print(t, len(rows), round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    run()
