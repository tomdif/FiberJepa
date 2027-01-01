"""Compare the common 512-dimensional semantic space with an unlabeled
training prior. Every vocabulary and source uses the same calibration bank,
score transformation and confidence threshold. Targets only enter grading.
"""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fiberjepa import omni_v6

from . import inertial_data, inertial_eval, streams
from . import omni_v5_fit_sensors as phone
from . import omni_v12_foundation_eval as ref
from . import omni_v12_media as media
from .omni_v12_cache import file_digest, save_json

RAW = Path("scratch/joint")
ROOT = ref.OUT.parent / "retention/prior"


def score(query, bank, keys):
    # Remove attraction to prompts that match many irrelevant inputs,
    # using a pooled prior isolated from all evaluation examples.
    x = query @ keys.T
    prior = bank @ keys.T
    center = prior.mean(0)
    deviation = prior.std(0)
    shrink = (deviation.square() + 0.08 * deviation.square().mean()).sqrt().clamp_min(1.0e-6)
    z = (x - center) / shrink
    baseline = x.topk(2, dim=1).values
    gap = baseline[:, 0] - baseline[:, 1]
    spread = x.std(1, unbiased=False).clamp_min(1.0e-6)
    uncertain = (gap < 0.60 * spread)[:, None]
    return dict(
        raw=x,
        center=x - center,
        normalized=z,
        gate=torch.where(uncertain, z, x),
        scrambled=torch.where(uncertain, (x - center.roll(1)) / shrink.roll(1), x),
    )


def sample(n, limit=2048):
    return np.linspace(0, n - 1, num=min(n, limit), dtype=int)


def transition(model, k, train):
    with np.load(media.CACHE / "lang_patches" / (k + ".npz"), allow_pickle=False) as z:
        a = z["p_cur"]
        b = z["p_fut"]
        ids = sample(len(a)) if train else np.arange(len(a))
        y = None if train else z["label"]
    out = []
    for i in range(0, len(ids), 64):
        x, g = [torch.from_numpy(s[ids[i : i + 64]]).cuda().float() for s in [a, b]]
        out.append(model.omni6.lang_goal.encode_transition(x, g))
    return torch.cat(out), y


def video(model, k, train):
    with np.load(media.CACHE / "vjepa2" / (k + ".npz"), allow_pickle=False) as z:
        a, b = z["v_past"], z["v_fut"]
        ids = sample(len(a)) if train else np.arange(len(a))
        va, vb = [model.omni6.video.encode_video(torch.from_numpy(s[ids]).cuda().float())[0] for s in (a, b)]
        return F.normalize(0.5 * (va + vb), dim=-1), None if train else z["label"]


def imu(bundle, ds, train):
    meta = bundle.info["meta"]
    avg, std = [
        torch.tensor(meta["sensor_" + k + "_8ch"], device="cuda", dtype=torch.float32).view(1, 1, 8)
        for k in ["mean", "std"]
    ]
    if train:
        rows = ds.rows.cpu().numpy()
        ix = rows[sample(len(rows))]
        data = ds.data["state"].cpu().numpy()[ix[:, None] + np.arange(-inertial_eval.HISTORY, 1)]
        y = None
    else:
        data, _, y = inertial_eval.inputs(ds, phone.evaluate.choose(ds))
    out = []
    for i in range(0, len(data), 512):
        x = torch.from_numpy(data[i : i + 512]).cuda().float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(
                bundle.model.omni5.sensor(phone._normalize_windows(phone._imu_to_8ch(x), avg, std)).float()
            )
    return torch.cat(out), y


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.18)
    ref.seed(45216)
    bundle = omni_v6.load(ref.MODEL, sha256=ref.WEIGHT, device="cuda", attach_ssl=True)
    net = bundle.model
    net._ssl.load_text()
    net.eval().requires_grad_(False)
    ROOT.mkdir(exist_ok=True)
    train = streams.load("wisdm", "train", root=RAW, device="cpu", verify=False)
    text = media.text(net, ref.read(RAW / "libero/labels.json"))
    dirs = media.text(net, media.WORDS)
    names = media.text(net, ["a person " + n for n in inertial_data.NAMES])
    candidates = {
        "video_train": video(net, "libero_train", True)[0],
        "visual_train": transition(net, "libero_train", True)[0],
        "direction_train": transition(net, "tworoom_train", True)[0],
        "imu_train": imu(bundle, train, True)[0],
    }
    bank = torch.cat(list(candidates.values()))
    assert bank.ndim == 2 and bank.shape[1] == 512
    print("Reference bank", bank.shape, flush=True)
    spec = dict(
        model=ref.WEIGHT,
        code=file_digest(Path(__file__)),
        media=file_digest(Path(media.__file__)),
        bank=ref.sha(bank.cpu().numpy()),
        inputs={k: len(v) for k, v in candidates.items()},
        primary="gate",
        purpose="One pooled reference distribution over unlabelled training features. No test-batch ranking or label-specific offset fitting. The gate applies only for a small top-two margin.",
    )
    plan = ROOT / "plan.json"
    if plan.exists():
        assert ref.read(plan) == spec
    else:
        save_json(plan, spec)

    def record(tag, keys, rows):
        q, y = rows
        scores = score(q, bank, keys)
        predictions = {k: x.argmax(1).cpu().numpy() for k, x in scores.items()}
        print(tag, len(y), {k: int((v == y).sum()) for k, v in predictions.items()}, flush=True)
        out = ROOT / (tag + ".json")
        result = dict(
            plan=file_digest(plan),
            values={k: v.tolist() for k, v in predictions.items()},
            labels=y.tolist(),
            classes=len(keys),
            input=ref.sha(q.cpu().numpy()),
            keys=ref.sha(keys.cpu().numpy()),
        )
        if out.exists():
            assert ref.read(out) == result
        else:
            save_json(out, result)

    for k in ["libero_test", "libero_new"]:
        record(k + "_motion", text, transition(net, k, False))
        record(k + "_video", text, video(net, k, False))
    record("tworoom_test", dirs, transition(net, "tworoom_test", False))
    for split in ["test", "watch"]:
        ds = streams.load("wisdm", split, root=RAW, device="cpu", stats=train.stats, verify=False)
        record("wisdm_" + split, names, imu(bundle, ds, False))


if __name__ == "__main__":
    run()
