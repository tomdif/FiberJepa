"""A common-data comparison of the two learned motion predictors.
Reread canonical RGB and commands and recompute the historical checks for
both fits. Keep the original v10 outcomes fixed across every comparison.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_independent_eval as stamp
from . import omni_v12_nine_fit as training
from .omni_v12_cache import file_digest, save_json

prior = stamp.prior
old = prior.held
extra = prior.extra
f = prior.f
policy = training.policy
held = old
OUT = training.OUT.parent / "nine_eval"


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


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.19)
    f.seed(8435)
    net, ssl = held.get.load()
    earlier, baseline = prior.load()
    models, weights = load()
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
        earlier=file_digest(prior.OUT / "plan.json"),
        training=file_digest(training.OUT / "plan.json"),
        policy=file_digest(Path(policy.__file__)),
        reader=file_digest(Path(stamp.__file__)),
        weights=weights,
        baseline=baseline,
        groups={k: [s.OUT.name, t] for k, (s, t, r) in groups.items()},
        criterion="Use the same nine-source models and historical relative rule everywhere. Also recompute the seven-source forecast with the same batching. Primary ranking uses zero velocity and the matched objective. Earlier comparison uses only saved estimates for v10. Report paired changes and losses by source, plus older history rule, forecast objective and no switch. Complete all 23 panels before scoring. Both datasets have been evaluated before.",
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
            early = net.vision_disreg.encode_patches(
                ssl.encode_rgb_world(torch.from_numpy(images[:5]))[1]
            ).float()
            cmds = torch.tensor(u[i], device=early.device, dtype=torch.float).clamp(-1, 1)
            h7 = stamp.history(earlier, early, cmds[:4])
            h9 = stamp.history(models, early, cmds[:4])
            z = net.vision_disreg.encode_patches(ssl.encode_rgb_world(torch.from_numpy(images))[1]).float()
            order = torch.tensor(prev["order"], device=z.device)

            def predict(heads):
                preds = prior.forecast(heads, z[4:10], z[4:10] - z[3:9], cmds[4:], order)
                return {k: (v[0] - z[5:, None]).square().mean((-2, -1)).tolist() for k, v in preds.items()}

            rows.append(
                dict(
                    i=i,
                    original=file_digest(meta),
                    hist7=h7,
                    hist9=h9,
                    s7=predict(earlier),
                    s9=predict(models),
                )
            )
        save_json(dest, dict(plan=lock, group=group, rows=rows, seconds=time.monotonic() - tic))
        print(group, len(rows), round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    run()
