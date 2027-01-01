"""Does an unfamiliar query over-select words which the frozen model
already preferred? Estimate training support using only past unlabeled
embeddings. Compare every input both to its ordinary text bank and to
the entire 62-choice vocabulary. No query group, class or task to scorer.
"""

from pathlib import Path

import torch

from fiberjepa import omni_v6

from . import inertial_data, streams
from . import omni_v12_foundation_eval as ref
from . import omni_v12_media as media
from .omni_v12_cache import file_digest, save_json
from .omni_v12_prior import RAW, imu, transition, video

ROOT = ref.OUT.parent / "retention/evidence"


def measure(query, bank, keys):
    raw = query @ keys.T
    votes = bank @ keys.T
    # The per-word support is how many training observations strongly
    # selected it. This uses no training labels. A bank cross-model match
    # cannot provide evidence if its best text and runner-up barely differ.
    strength, top = votes.topk(2, dim=1)
    confident = (strength[:, 0] - strength[:, 1]) > 0.75 * votes.std(1, unbiased=False)
    wins = torch.bincount(top[confident, 0], minlength=len(keys))
    weak = (wins < 4).float()
    affinity = query @ bank.T
    nearest = affinity.amax(1, keepdim=True)
    scale = raw.std(1, unbiased=False, keepdim=True)
    # Preserve familiar decisions if a training representation is close.
    correction = weak[None] * scale * 1.65
    far = nearest < 0.70
    cautious = nearest < 0.55
    return (
        dict(
            raw=raw,
            boost=raw + correction,
            support=raw + far * correction,
            strict=raw + cautious * correction,
            shifted=raw + far * correction.roll(1, 1),
        ),
        wins,
        nearest[:, 0],
    )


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
        primary="support",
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
        scores, wins, nearest = measure(q, bank, keys)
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

    for k in ["libero_test", "libero_new"]:
        record(k + "_motion", text, transition(net, k, False))
        record(k + "_video", text, video(net, k, False))
    record("tworoom_test", dirs, transition(net, "tworoom_test", False))
    for split in ["test", "watch"]:
        ds = streams.load("wisdm", split, root=RAW, device="cpu", stats=train.stats, verify=False)
        record("wisdm_" + split, names, imu(bundle, ds, False))


if __name__ == "__main__":
    run()
