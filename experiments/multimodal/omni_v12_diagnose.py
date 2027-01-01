"""Reconstruct cached test rows, including episode membership, and compare
the original state-assisted video protocol to persistence and action controls.
Grade retrieval over all language keys and inspect ranking of unseen keys.
"""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fiberjepa import omni_v6

from . import omni_v12_foundation_eval as f
from . import omni_v12_media as media
from .omni_v12_cache import file_digest, save_json

JOINT = Path("scratch/joint")
OUT = f.OUT.parent / "retention"
VI = dict(
    libero_test=("libero", "test", 103),
    libero_new=("libero", "new_tasks", 104),
    cria_test=("cria", "test", 303),
    cria_novel=("cria", "novel_contact", 304),
    droid_test=("droid", "test", 203),
)


def sample(ds, seed, gap):
    ep = ds["episode"]
    st = ds["step"]
    rows = np.flatnonzero((ep[:-gap] == ep[gap:]) & ((st[gap:] - st[:-gap]) == gap))
    idx = np.sort(np.random.default_rng(seed).choice(rows, 1024, replace=False))
    return idx, ep[idx]


def get(source):
    with np.load(source, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def video(net, k):
    group, split, seed = VI[k]
    sp = media.CACHE / "vjepa2" / (k + ".npz")
    tr = media.CACHE / "vjepa2" / (group + "_train.npz")
    v = get(sp)
    raw = JOINT / group / (split + ".npz")
    with np.load(raw, allow_pickle=False) as d:
        i, ep = sample(d, seed, 15)
        if "label" in d.files:
            assert np.array_equal(d["label"][i + 7], v["label"])
        if "state" in d.files:
            x = d["state"]
            n = min(16, x.shape[1])
            assert np.allclose(x[i + 7, :n], v["st_cur"][:, :n]) and np.allclose(
                x[i + 15, :n], v["st_fut"][:, :n]
            )
        if "action" in d.files:
            a = d["action"]
            n = min(8, a.shape[-1])
            packed = a[i[:, None] + 7 + np.arange(8), :n].reshape(1024, 4, 2, n).mean(2)
            assert np.allclose(packed.clip(-1, 1), v["act_blk"][:, :, :n], atol=1.0e-6)
        else:
            assert not v["act_mask"].any()
    with np.load(tr, allow_pickle=False) as src:
        a, b = src["st_cur"], src["st_mask"]
    mu = np.zeros(16, dtype=np.float32)
    sd = np.ones_like(mu)
    for j, m in enumerate(b.T):
        if m.any():
            x = a[m > 0, j]
            mu[j] = x.mean()
            sd[j] = max(x.std(), 1.0e-3)
    s = torch.from_numpy(((v["st_cur"] - mu) / sd).clip(-6.0, 6.0) * v["st_mask"]).cuda()
    sm = torch.from_numpy(v["st_mask"]).cuda()
    u, am = [torch.from_numpy(v[n]).cuda() for n in ["act_blk", "act_mask"]]

    def project(key):
        _, z = net.encode_video(torch.from_numpy(v[key]).cuda().float())
        return F.layer_norm(z, (512,))

    z, g = project("v_past"), project("v_fut")

    def step(u, context=True):
        a, b, _ = net.step_video_twin(z, u, am, s if context else s * 0, sm if context else sm * 0)
        return F.layer_norm(0.5 * (a + b), (512,))

    y = step(u)
    blind = step(u, False)

    def mse(p):
        return (p - g).square().mean(-1)

    err = dict(
        assisted=mse(y),
        hold=mse(z),
        blind=mse(blind),
        wrong=mse(step(u.roll(1, 0))),
        reversed=mse(step(u.flip(1))),
        zero=mse(step(0 * u)),
        drift=(blind - z).square().mean(-1),
        assisted_drift=(y - z).square().mean(-1),
    )
    print(k, len(set(ep.tolist())), {name: round(float(x.mean()), 6) for name, x in err.items()}, flush=True)
    return dict(
        source=file_digest(sp),
        train=file_digest(tr),
        episodes=ep.tolist(),
        rows=i.tolist(),
        values={name: x.tolist() for name, x in err.items()},
    )


def rank(model, k, split, seed, keys):
    file = media.CACHE / "lang_patches" / (k + ".npz")
    v = get(file)
    src = JOINT / "libero" / (split + ".npz")
    with np.load(src, allow_pickle=False) as d:
        i, ep = sample(d, seed, 16)
        assert np.array_equal(d["label"][i], v["label"])
    with np.load(JOINT / "libero/train.npz", allow_pickle=False) as ds:
        seen = np.unique(ds["label"])
    labels = v["label"]
    assert len(seen) == 32 and keys.size(0) == 40
    assert (np.isin(labels, seen) == (split == "test")).all()
    logits = []
    for j in range(0, 1024, 64):
        x, g = [torch.from_numpy(v[tag][j : j + 64]).cuda().float() for tag in ["p_cur", "p_fut"]]
        z = model.omni6.lang_goal.encode_transition(x, g)
        logits.append((z @ keys.T).cpu().numpy())
    q = np.concatenate(logits)
    print(
        k,
        "first",
        int((q.argmax(1) == labels).sum()),
        "selected familiar",
        int(np.isin(q.argmax(1), seen).sum()),
        flush=True,
    )
    return dict(
        source=file_digest(file),
        episodes=ep.tolist(),
        rows=i.tolist(),
        seen=seen.tolist(),
        labels=labels.tolist(),
        scores=q.tolist(),
    )


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.14)
    f.seed(45216)
    model = omni_v6.load(f.MODEL, sha256=f.WEIGHT, device="cuda", attach_ssl=True).model
    model._ssl.load_text()
    model.eval().requires_grad_(False)
    keys = media.text(model, f.read(JOINT / "libero/labels.json"))
    out = OUT / "diagnose.json"
    assert not out.exists()
    save_json(
        out,
        dict(
            model=f.WEIGHT,
            code=file_digest(Path(__file__)),
            media=file_digest(Path(media.__file__)),
            video={k: video(model.omni6.video, k) for k in VI},
            language={
                k: rank(model, k, s, seed, keys)
                for k, s, seed in [("libero_test", "test", 402), ("libero_new", "new_tasks", 403)]
            },
        ),
    )


if __name__ == "__main__":
    run()
