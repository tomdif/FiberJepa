"""Evaluate frozen video readouts on remaining development episodes.

One deterministic 16-frame pair per entire recording. Registry is written
before opening the frames. No overlap of episode IDs within each source
with train or previous reports. Test a second camera when provided.
"""

import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from fiberjepa import omni_v6

from . import omni_v12_boundary as b
from . import omni_v12_foundation_eval as f
from . import omni_v12_halves as h
from . import omni_v12_slope as slope
from .omni_v12_cache import file_digest, save_json

ROOT = b.ROOT.parent / "episodes"
FOLDER = Path("scratch/v12_video_episode")
DOMAINS = ["libero", "cria", "droid"]


def select(ep, st):
    # All episodes count once, irrespective of movement or labels.
    ok = np.flatnonzero((ep[:-15] == ep[15:]) & (st[15:] - st[:-15] == 15))
    ids = np.unique(ep)
    rows = []
    for i in ids:
        pool = ok[ep[ok] == i]
        digest = hashlib.sha256(f"episode-v1-{int(i)}".encode()).digest()
        rows.append(pool[int.from_bytes(digest[:8], "little") % len(pool)])
    return np.array(rows), ids


def register():
    out = ROOT / "plan.json"
    info = {}
    for k in DOMAINS:
        directory = h.JOINT / k
        with np.load(directory / "dev.npz", allow_pickle=False) as data:
            rows, ids = select(data["episode"], data["step"])
            views = ["rgb"] + (["wrist"] if "wrist" in data.files else [])
            commanded = "action" in data.files
        exclusions = {}
        for fn in sorted(directory.glob("*.npz")):
            if fn.stem == "dev":
                continue
            with np.load(fn, allow_pickle=False) as data:
                others = np.unique(data["episode"])
            assert not len(np.intersect1d(ids, others))
            exclusions[fn.stem] = others.tolist()
        assert "train" in exclusions and "test" in exclusions
        info[k] = dict(
            source=file_digest(directory / "dev.npz"),
            rows=rows.tolist(),
            ids=ids.tolist(),
            views=views,
            commanded=commanded,
            excluded=exclusions,
        )
    bp = b.ROOT / "plan.json"
    assert f.read(bp)["code"] == file_digest(Path(b.__file__))
    cfg = dict(
        code=file_digest(Path(__file__)),
        parent=f.WEIGHT,
        readout=file_digest(bp),
        sources=info,
        primary="both",
        reference="hold",
        endpoints="Percent change in MSE from copy. Non-inferiority also checked against frozen blind forecast. Per-episode intervals by camera, paired sign-reversal and zero controls. Retrieval among the entire camera batch. DROID has no recorded command. Report membership changes. No tuning.",
    )
    if out.exists():
        assert f.read(out) == cfg
    else:
        save_json(out, cfg)
    print("registered", file_digest(out), flush=True)
    return (
        info,
        file_digest(out),
        {k: torch.tensor(v, device="cuda") for k, v in f.read(bp)["weights"].items()},
    )


def encode(backbone, net, rgb, rows):
    def full(ids):
        frames = torch.from_numpy(rgb[ids[:, None] + np.arange(8)])
        a = backbone.encode_clips(frames)
        return torch.stack([z.mean(1) for z in a.chunk(16, dim=1)], 1).half().cpu().numpy()

    past = full(rows)
    halves = h.pair(backbone, net, h.split_observed(rgb, rows))[0]
    target = full(rows + 8)
    return past, halves, target


def extract(backbone, net, k, cam, selection, lock):
    path = FOLDER / (k + "_" + cam + ".npz")
    if not path.exists():
        ids = np.array(selection["rows"])
        with np.load(h.JOINT / k / "dev.npz", allow_pickle=False) as data:
            rgb = data[cam]
            assert rgb.dtype == np.uint8 and rgb.shape[-1] == 3
            u = np.zeros((len(ids), 4, 8), np.float32)
            m = np.zeros((len(ids), 8), np.float32)
            if "action" in data.files:
                act = data["action"]
                dim = min(8, act.shape[1])
                cmd = act[ids[:, None] + 7 + np.arange(8), :dim]
                u[:, :, :dim] = cmd.reshape(len(ids), 4, 2, dim).mean(2).clip(-1, 1)
                m[:, :dim] = 1
        packs = [encode(backbone, net, rgb, ids[j : j + 16]) for j in range(0, len(ids), 16)]
        va, clips, vb = [np.concatenate(x) for x in zip(*packs, strict=True)]
        tmp = path.with_suffix(".part.npz")
        np.savez(tmp, obs=va, clips=clips, goal=vb, u=u, m=m, lock=lock)
        tmp.replace(path)
    return path


def evaluate(net, fit, weights, path, lock):
    with np.load(path, allow_pickle=False) as pair:
        assert str(pair["lock"]) == lock
        past, clips, target, u, m = [
            torch.from_numpy(pair[k]).cuda().float() for k in ("obs", "clips", "goal", "u", "m")
        ]
    x = slope.features(net, past, u, m)
    z = x["latent"]
    preds = b.predict(x, fit, clips, weights)
    a, c, _ = net.step_video_twin(z, u, m, z.new_zeros((len(z), 16)), z.new_zeros((len(z), 16)))
    preds["blind"] = slope.norm((a + c) * 0.5)
    preds["last"] = clips[:, 1]
    # A simple alternative with the same frames and only one extra half call.
    preds["blend"] = slope.norm(z + 0.12 * (clips[:, 1] - z))
    y = slope.norm(net.encode_video(target)[1])
    errors = {k: (v - y).square().mean(1).tolist() for k, v in preds.items()}

    def ranks(pred):
        dist = torch.cdist(pred, y)
        return (1 + (dist < dist.diagonal()[:, None]).sum(1)).tolist()

    return errors, {k: ranks(v) for k, v in preds.items()}


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.17)
    f.seed(16259)
    ROOT.mkdir(parents=True, exist_ok=True)
    FOLDER.mkdir(exist_ok=True)
    spec, lock, c = register()
    net = omni_v6.load(f.MODEL, sha256=f.WEIGHT, device="cuda", attach_ssl=False).model.omni6.video.eval()
    fit = b.read_model()
    backbone = omni_v6.PureSSLVJepa2Backbone(omni_v6.VJEPA2_L_ID)
    for k, d in spec.items():
        for cam in d["views"]:
            dst = ROOT / (k + "_" + cam + ".json")
            if dst.exists():
                assert f.read(dst)["plan"] == lock
                continue
            start = time.monotonic()
            path = extract(backbone, net, k, cam, d, lock)
            scores, ranks = evaluate(net, fit, c, path, lock)
            save_json(
                dst,
                dict(
                    plan=lock,
                    sha=file_digest(path),
                    values=scores,
                    ranks=ranks,
                    elapsed=time.monotonic() - start,
                ),
            )
            print(
                k,
                cam,
                len(d["rows"]),
                {
                    x: round(float(100 * (1 - np.mean(v) / np.mean(scores["hold"]))), 3)
                    for x, v in scores.items()
                },
                "top",
                {x: ranks[x].count(1) for x in ["hold", "both", "blind"]},
                flush=True,
            )


if __name__ == "__main__":
    run()
