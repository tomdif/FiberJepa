"""Replicate support scoring on time-disjoint samples of the recordings.
The original decision rule and bank are hash locked before new queries.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from fiberjepa import omni_v6

from . import evaluate, inertial_data, inertial_eval, intent, streams
from . import omni_v12_evidence as evidence
from . import omni_v12_foundation_eval as ref
from . import omni_v12_frames as frames
from . import omni_v12_media as media
from .omni_v12_cache import file_digest, save_json
from .omni_v12_prior import RAW, imu, transition, video

ROOT = ref.OUT.parent / "retention/recheck"
INPUTS = [
    ("libero_test", "libero/test", 402),
    ("libero_new", "libero/new_tasks", 403),
    ("tworoom_test", "tworoom/test", 502),
]


def disjoint(candidates, previous, span, seed):
    prev = np.sort(previous)
    index = np.searchsorted(prev, candidates)
    distance = np.minimum(
        abs(candidates - prev[np.maximum(0, index - 1)]),
        abs(candidates - prev[np.minimum(len(prev) - 1, index)]),
    )
    candidates = candidates[distance > span]
    rows = []
    for i in candidates:
        if not rows or i > rows[-1] + span:
            rows.append(i)
    rng = np.random.default_rng(seed)
    rows = np.array(rows, dtype=int)
    if len(rows) > 1024:
        rows = np.sort(rng.choice(rows, 1024, replace=False))
    assert len(rows) > 0
    return rows


def entry(rows, previous, ep, span):
    assert abs(rows[:, None] - previous).min() > span and np.diff(rows).min() > span
    return dict(rows=rows.tolist(), old=previous.tolist(), span=span, episodes=ep[rows].tolist())


def live(train, split):
    return streams.load("wisdm", split, root=RAW, device="cpu", stats=train.stats, verify=False)


def register(train):
    registry = {}
    clips = ref.read(frames.ROOT / "plan.json")["splits"]
    old = ref.read(frames.diag.OUT / "diagnose.json")
    for key, f, seed in INPUTS:
        with np.load(RAW / (f + ".npz")) as d:
            ep = d["episode"]
            st = d["step"]
            ok = np.flatnonzero((ep[16:] == ep[:-16]) & (st[16:] == st[:-16] + 16))
            if "label" not in d.files:
                x = d["state"].astype(np.float32)
                mag = np.linalg.norm(x[ok + 16, :2] - x[ok, :2], axis=1)
                ok = ok[mag >= max(float(np.percentile(mag, 35)), 1.0e-4)]
            ix = np.sort(np.random.default_rng(seed).choice(len(ok), 1024, replace=False))
            prev = ok[ix]
            rows = disjoint(ok, prev, 16, seed + 923)
            with np.load(media.CACHE / "lang_patches" / (key + ".npz")) as refset:
                assert np.array_equal(labels(d, prev), refset["label"])
            registry[key + ("_motion" if "label" in d.files else "")] = entry(rows, prev, ep, 16)
            if key in clips:
                registry[key + "_video"] = entry(
                    np.array(clips[key]["rows"]), np.array(old["video"][key]["rows"]), ep, 15
                )
    for k in ["test", "watch"]:
        ds = live(train, k)
        prev = evaluate.choose(ds)
        span = inertial_eval.HISTORY
        rows = disjoint(np.sort(ds.rows.cpu().numpy()), prev, span, 872621)
        registry["wisdm_" + k] = entry(rows, prev, ds.data["episode"].cpu().numpy(), span)
    print("nonoverlap", [(k, len(v["rows"])) for k, v in registry.items()], flush=True)
    return registry


def labels(d, rows):
    if "label" in d.files:
        return d["label"][rows]
    x = d["state"].astype(np.float32)
    return intent.direction(torch.from_numpy(x[rows + 16, :2] - x[rows, :2])).numpy()


def patches(net, path, idx):
    with np.load(RAW / (path + ".npz"), allow_pickle=False) as d:
        x = d["rgb"]
        y = labels(d, idx)
    blocks = []
    for i in range(0, len(idx), 32):
        r = idx[i : i + 32]
        _, tok = net._ssl.encode_rgb_world(torch.from_numpy(x[np.r_[r, r + 16]]))
        a, b = net.omni5.vision_disreg.encode_patches(tok).half().float().chunk(2)
        blocks.append(net.omni6.lang_goal.encode_transition(a, b))
    return torch.cat(blocks), y


def realclips(net, k, path, idx):
    with np.load(frames.FOLDER / (k + ".npz")) as d:
        assert np.array_equal(idx, d["rows"]) and str(d["plan"]) == file_digest(frames.ROOT / "plan.json")
        a, b = [
            net.omni6.video.encode_video(torch.from_numpy(d[key]).cuda().float())[0]
            for key in ["v_past", "v_fut"]
        ]
    with np.load(RAW / (path + ".npz")) as raw:
        y = raw["label"][idx + 7]
    return F.normalize(0.5 * (a + b), dim=-1), y


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.24)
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
    model_lock = ref.read(evidence.ROOT / "plan.json")
    assert model_lock["bank"] == ref.sha(bank.cpu().numpy()) and model_lock["code"] == file_digest(
        Path(evidence.__file__)
    )
    serial = register(train)
    spec = dict(
        parent=file_digest(evidence.ROOT / "plan.json"),
        rows=serial,
        model=ref.WEIGHT,
        code=file_digest(Path(__file__)),
        media=file_digest(Path(media.__file__)),
        bank=ref.sha(bank.cpu().numpy()),
        inputs={k: len(v) for k, v in candidates.items()},
        primary="strict",
        prior=file_digest(Path(__file__).with_name("omni_v12_prior.py")),
        purpose="Use training-only embedding support. Always test both the original and pooled vocabulary. Query metadata and correct labels do not enter the scoring function.",
    )
    plan = ROOT / "plan.json"
    if plan.exists():
        assert ref.read(plan) == spec
    else:
        save_json(plan, spec)

    allkeys = torch.cat([text, dirs, names])

    def record(tag, keys, rows):
        q, y = rows
        # Offset only for grading, never sent to ranking.
        offset = 0 if keys is text else len(text) if keys is dirs else len(text) + len(dirs)
        write(tag, keys, rows)
        write("mixed_" + tag, allkeys, (q, y + offset))

    def write(tag, keys, rows):
        q, y = rows
        scores, wins, nearest = evidence.measure(q, bank, keys)
        predictions = {k: x.argmax(1).cpu().numpy() for k, x in scores.items()}
        print(tag, len(y), {k: int((v == y).sum()) for k, v in predictions.items()}, flush=True)
        out = ROOT / (tag + ".json")
        result = dict(
            plan=file_digest(plan),
            values={k: v.tolist() for k, v in predictions.items()},
            labels=y.tolist(),
            classes=len(keys),
            counts=wins.tolist(),
            nn=nearest.tolist(),
            input=ref.sha(q.cpu().numpy()),
            keys=ref.sha(keys.cpu().numpy()),
        )
        if out.exists():
            assert ref.read(out) == result
        else:
            save_json(out, result)

    net._ssl.load_vision()

    def picks(tag):
        return np.array(serial[tag]["rows"])

    for k, src, seed in INPUTS:
        name = k + ("_motion" if k != "tworoom_test" else "")
        record(name, text if k != "tworoom_test" else dirs, patches(net, src, picks(name)))
        if k + "_video" in serial:
            record(k + "_video", text, realclips(net, k, src, picks(k + "_video")))
    for split in ["test", "watch"]:
        data = live(train, split)
        k = "wisdm_" + split
        with patch.object(evaluate, "choose", lambda _: picks(k)):
            record(k, names, imu(bundle, data, False))


if __name__ == "__main__":
    run()
