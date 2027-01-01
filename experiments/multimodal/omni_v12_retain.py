"""Check measured retention with real recordings on both sides of a planner
intervention. No weights are fit or modified. The sensor classifier uses
the existing text embeddings and raw labels only for grading.
"""

import argparse
import gc
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fiberjepa import omni_v6

from . import omni_v12_continuation as robust
from . import omni_v12_custody as frozen
from . import omni_v12_foundation_eval as ref
from .omni_v12_cache import file_digest, save_json

DATA = Path("scratch/joint")


def measure_sensors(model, meta):
    from . import inertial_data, streams
    from . import omni_v5_fit_sensors as phone

    dev = torch.device("cuda")
    sensor = model.omni5.sensor
    mean, std = [
        torch.tensor(meta["sensor_" + k + "_8ch"], device=dev, dtype=torch.float32).reshape(1, 1, 8)
        for k in ("mean", "std")
    ]
    labels = [f"a person {name}" for name in inertial_data.NAMES]
    layers, segments = model._ssl.encode_text_strings(labels, segs=32)
    keys = F.normalize(model.omni5.grounding.encode_text_feats(layers, segments)[0].float(), dim=-1)
    stats = streams.load("wisdm", "train", root=DATA, device="cpu", verify=False).stats
    rows = {}
    for k in ["test", "watch"]:
        data = streams.load("wisdm", k, root=DATA, device="cpu", verify=False, stats=stats)
        metrics, emb, y = phone.evaluate_wisdm_split(sensor, keys, data, mean, std, dev)
        rows[k] = dict(
            metrics=metrics, embedding=ref.sha(emb), target=ref.sha(y), keys=ref.sha(keys.cpu().numpy())
        )
        print(k, metrics, flush=True)
    return rows


def standardize(src):
    # Equivalent train-only statistics, without decoding several GB of RGB.
    with np.load(src, allow_pickle=False) as d:
        rows = {}
        for k in ("state", "touch", "action"):
            if k in d.files:
                arr = d[k].astype(np.float32)
                rows[k] = (arr.mean(0), np.maximum(arr.std(0), 1.0e-3))
    return rows


def measure_contact(model):
    from . import omni_v6_fit_tactile as touch

    rows = {}
    tac = model.omni6.tactile
    for domain in ["shear", "soundact", "cria"]:
        stats = standardize(DATA / domain / "train.npz")
        for split in ["test", "novel_contact"] if domain == "cria" else ["test"]:
            src = DATA / domain / (split + ".npz")
            ds, _ = touch._load_contact_split(src, stats)
            h = hashlib.sha256()

            def digest(_, args, y):
                for k in sorted(y):
                    h.update(k.encode("utf-8"))
                    h.update(y[k].detach().to(torch.float32).contiguous().cpu().numpy().tobytes())

            hook = tac.register_forward_hook(digest)
            try:
                report, u, z = touch.evaluate_contact_split(
                    tac, model.omni6.sigreg, ds, torch.device("cuda"), n_eval=4096, seed=2026
                )
            finally:
                hook.remove()
            name = domain + "_" + split
            rows[name] = dict(metrics=report, output=h.hexdigest(), uncertainty=ref.sha(u), energy=ref.sha(z))
            print(name, report["n_windows"], report["state"]["h8"]["rmse"], flush=True)
            del ds
            gc.collect()
    return rows


@torch.inference_mode()
def run(mode):
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.22)
    ref.seed(45216)
    bundle = omni_v6.load(ref.MODEL, sha256=ref.WEIGHT, device="cuda", attach_ssl=True)
    net = bundle.model
    net._ssl.load_vision()
    if mode == "sensor":
        net._ssl.load_text()
    net.eval().requires_grad_(False)
    folder = ref.OUT.parent / "retention"
    folder.mkdir(exist_ok=True, parents=True)
    dst = folder / (mode + ".json")
    assert not dst.exists()

    def check():
        ref.seed(22546)
        return measure_sensors(net, bundle.info["meta"]) if mode == "sensor" else measure_contact(net)

    initial = frozen.checksum(net.state_dict())
    before = check()
    events = {}
    for t in ref.TASKS:
        bank = ref.Packed(t, "joint")
        _, x, g = bank.select(0, "standard")
        planner = robust.Continuation(net, "persist", k_samples=144, flow_samples=48)
        for j in range(10):
            torch.manual_seed(156812 + j)
            planner.plan(x, g, bank.axes)
        events[t] = planner.events
        assert len(planner.events) == 3
        print(t, [e["changed"] for e in planner.events], flush=True)
    after = check()
    state = frozen.checksum(net.state_dict())
    report = dict(
        code=file_digest(Path(__file__)),
        planner=file_digest(Path(robust.__file__)),
        model=ref.WEIGHT,
        mode=mode,
        evaluator=file_digest(
            Path(__file__).with_name(
                "omni_v5_fit_sensors.py" if mode == "sensor" else "omni_v6_fit_tactile.py"
            )
        ),
        initial=initial,
        final=state,
        events=events,
        before=before,
        after=after,
    )
    save_json(dst, report)
    assert before == after and initial == state
    print("same outputs and weights", mode, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["sensor", "contact"], required=True)
    run(**vars(p.parse_args()))
