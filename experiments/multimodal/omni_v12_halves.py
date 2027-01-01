"""Two causal views of the observed video. No additional frames.

A contextual transformer can move information across its temporal boundary
before pooling. Re-encode the first and last four *observed* frames as
independent clips. Cache two small summaries and a signed raw difference.
"""

from pathlib import Path

import numpy as np
import torch

from fiberjepa import omni_v6

from . import omni_v12_diagnose as diag
from . import omni_v12_forecast as forecast
from . import omni_v12_foundation_eval as f
from .omni_v12_cache import file_digest, save_json

ROOT = diag.OUT / "halves"
FOLDER = Path("scratch/v12_half_views")
JOINT = diag.JOINT


def train_indices(episode, step, seed):
    i = np.flatnonzero((episode[15:] == episode[:-15]) & (step[15:] - step[:-15] == 15))
    return np.sort(np.random.default_rng(seed).choice(i, 4096, replace=False))


def indices():
    new = f.read(diag.OUT / "new_clips/plan.json")
    old = f.read(diag.OUT / "diagnose.json")
    for j, k in enumerate(forecast.SOURCES):
        raw = JOINT / k.split("_")[0] / "train.npz"
        with np.load(raw, allow_pickle=False) as d:
            ep = d["episode"]
            st = d["step"]
            rows = train_indices(ep, st, 101 + 100 * j)
            with np.load(diag.media.CACHE / "vjepa2" / (k + ".npz"), allow_pickle=False) as a:
                assert np.allclose(a["st_cur"][:, 0], d["state"][rows + 7, 0])
        yield k, raw, rows, ep[rows], 0
    for k, (domain, split, _) in diag.VI.items():
        raw = JOINT / domain / (split + ".npz")
        a = old["video"][k]
        b = new["splits"][k]
        rows = np.array(a["rows"] + b["rows"])
        with np.load(raw, allow_pickle=False) as d:
            ep = d["episode"]
            assert ep[rows].tolist() == a["episodes"] + b["episodes"]
            assert np.array_equal(ep[rows], ep[rows + 15])
        yield k, raw, rows, ep[rows], len(a["rows"])


def split_observed(rgb, ids):
    clips = rgb[ids[:, None] + np.arange(8)]
    return torch.from_numpy(clips).reshape(-1, 4, *rgb.shape[1:])


def pair(backbone, net, frames):
    hidden = backbone.encode_clips(frames)
    assert hidden.shape[1:] == (512, 1024)
    raw = torch.stack([s.mean(1) for s in hidden.chunk(8, dim=1)], 1).half().float()
    z = forecast.norm(net.encode_video(raw)[1]).reshape(-1, 2, 512)
    p = raw.mean(1).reshape(-1, 2, 1024)
    return z.cpu().numpy(), (p[:, 1] - p[:, 0]).cpu().numpy()


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.15)
    f.seed(941527)
    ROOT.mkdir(parents=True, exist_ok=True)
    FOLDER.mkdir(exist_ok=True)
    files = [diag.OUT / x for x in ("diagnose.json", "new_clips/plan.json", "slope/plan.json")]
    plan = dict(
        encoder=omni_v6.VJEPA2_L_ID,
        parent=f.WEIGHT,
        inputs=[file_digest(x) for x in files],
        code=file_digest(Path(__file__)),
        definition="Two independently contextualized four-frame halves of each eight-frame observation. No new past observations and no target frames. Labels and proprioception excluded.",
    )
    dest = ROOT / "plan.json"
    if dest.exists():
        assert f.read(dest) == plan
    else:
        save_json(dest, plan)
    lock = file_digest(dest)
    net = omni_v6.load(f.MODEL, sha256=f.WEIGHT, device="cuda", attach_ssl=False).model.omni6.video.eval()
    backbone = omni_v6.PureSSLVJepa2Backbone(omni_v6.VJEPA2_L_ID)
    for k, src, ids, ep, first in indices():
        rec = ROOT / (k + ".json")
        dst = FOLDER / (k + ".npz")
        if rec.exists():
            old = f.read(rec)
            assert old["plan"] == lock and file_digest(dst) == old["sha"]
            continue
        assert not dst.exists()
        with np.load(src, allow_pickle=False) as archive:
            rgb = archive["rgb"]
        print("encode", k, len(ids), flush=True)
        values = [pair(backbone, net, split_observed(rgb, ids[i : i + 16])) for i in range(0, len(ids), 16)]
        del rgb
        latent, raw = [np.concatenate(v) for v in zip(*values, strict=True)]
        assert latent.shape == (len(ids), 2, 512) and raw.shape == (len(ids), 1024)
        temp = dst.with_suffix(".part.npz")
        np.savez(temp, z=latent, delta=raw, rows=ids, episode=ep, plan=lock)
        temp.replace(dst)
        save_json(
            rec, dict(plan=lock, sha=file_digest(dst), rows=ids.tolist(), episode=ep.tolist(), first=first)
        )
        print("saved", k, dst.stat().st_size, flush=True)


if __name__ == "__main__":
    run()
