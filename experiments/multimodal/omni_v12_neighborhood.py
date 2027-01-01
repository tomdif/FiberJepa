"""Unlabelled neighbourhood consistency with a single vocabulary for every
query. On a deviation, check for local evidence that backs the incumbent
and require semantic support for its alternative. Display input modality
only to measure retention, never to condition the ranking.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from fiberjepa import omni_v6

from . import evaluate, inertial_data, streams
from . import omni_v12_evidence as evidence
from . import omni_v12_foundation_eval as ref
from . import omni_v12_media as media
from . import omni_v12_recheck as check
from .omni_v12_cache import file_digest, save_json
from .omni_v12_prior import RAW, imu, transition, video
from .omni_v12_recheck import INPUTS, live, patches, realclips

ROOT = ref.OUT.parent / "retention/neighborhood"


def neighborhood(query, bank, keys):
    raw = query @ keys.T
    top = raw.argmax(1)
    s = raw.std(1, keepdim=True, unbiased=False).clamp_min(1.0e-6)
    votes = bank @ keys.T
    values, index = votes.topk(2, dim=1)
    confident = (values[:, 0] - values[:, 1]) > 0.75 * votes.std(1, unbiased=False)
    wins = torch.bincount(index[confident, 0], minlength=len(keys))
    # A query is ambiguous only if it has no close match and its
    # top answer is disputed by the closest observations.
    affinity, near = (query @ bank.T).topk(24, dim=1)
    agree = (top[:, None] == index[near, 0]).float().mean(1, keepdim=True)
    deviation = affinity[:, :1] < 0.80
    unknown = (wins < 4).float()[None]
    plausible = raw > raw.mean(1, keepdim=True) + s
    lift = unknown * plausible * s * 1.65
    checked = deviation & (agree < 0.50)

    def choose(h, magnitude=1.0):
        return raw + h * lift * magnitude

    return (
        dict(
            raw=raw,
            neighbors=choose(checked),
            strong=choose(checked & (agree < 0.20)),
            veto=choose(checked, 0.65),
            close=choose(deviation),
            strict=choose(affinity[:, :1] < 0.55),
            permuted=raw + checked * lift.roll(1, 1),
        ),
        wins,
        affinity[:, 0],
        agree[:, 0],
    )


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
    serial = ref.read(check.ROOT / "plan.json")["rows"]
    checked = file_digest(check.ROOT / "plan.json")
    spec = dict(
        parent=file_digest(evidence.ROOT / "plan.json"),
        registered=checked,
        model=ref.WEIGHT,
        code=file_digest(Path(__file__)),
        media=file_digest(Path(media.__file__)),
        bank=ref.sha(bank.cpu().numpy()),
        inputs={k: len(v) for k, v in candidates.items()},
        primary="neighbors",
        prior=file_digest(Path(__file__).with_name("omni_v12_prior.py")),
        purpose="Use training-only embedding support. Always test both the original and pooled vocabulary. Query metadata and correct labels do not enter the scoring function.",
    )
    plan = ROOT / "plan.json"
    if plan.exists():
        assert ref.read(plan) == spec
    else:
        save_json(plan, spec)

    allkeys = torch.cat([text, dirs, names])

    mode = "initial"

    def record(tag, keys, rows):
        q, y = rows
        # Offset only for grading, never sent to ranking.
        offset = 0 if keys is text else len(text) if keys is dirs else len(text) + len(dirs)
        write(mode + "_" + tag, keys, rows)
        write(mode + "_mixed_" + tag, allkeys, (q, y + offset))

    def write(tag, keys, rows):
        q, y = rows
        scores, wins, nearest, agreement = neighborhood(q, bank, keys)
        predictions = {k: x.argmax(1).cpu().numpy() for k, x in scores.items()}
        print(tag, len(y), {k: int((v == y).sum()) for k, v in predictions.items()}, flush=True)
        out = ROOT / (tag + ".json")
        result = dict(
            plan=file_digest(plan),
            values={k: v.tolist() for k, v in predictions.items()},
            labels=y.tolist(),
            classes=len(keys),
            counts=wins.tolist(),
            agreement=agreement.tolist(),
            nn=nearest.tolist(),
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
        record("wisdm_" + split, names, imu(bundle, live(train, split), False))
    mode = "repeat"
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
