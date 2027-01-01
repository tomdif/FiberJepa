"""Restore temporal information suppressed by symmetric pooling. Fit one
action-conditioned displacement map on three training corpora. Use no
state or task index. The direction lives in the tangent space of the same
normalized latent scored by the release. No changes to encoder or other heads.
"""

from pathlib import Path

import numpy as np
import torch

from fiberjepa import omni_v6

from . import omni_v12_forecast as forecast
from . import omni_v12_foundation_eval as f
from . import omni_v12_frames as frames
from . import omni_v12_media as media
from .omni_v12_cache import file_digest, save_json

ROOT = forecast.ROOT / "slope"
WEIGHTS = Path("scratch/v12_slope_weights")
RIDGE = [0.0002, 0.001, 0.005, 0.025, 0.125, 0.625, 3.125]
MODES = {
    "kinetic": ["outer", "inner", "difference", "commands"],
    "silent": ["outer", "inner", "difference"],
    "static": ["latent", "mean", "commands"],
    "joint": ["outer", "inner", "difference", "commands", "latent", "mean"],
}
norm = forecast.norm


def tangent(z, r):
    return r - (z * r).sum(-1, keepdim=True) * z / z.square().sum(-1, keepdim=True).clamp_min(1.0e-7)


def features(net, tokens, commands, mask):
    # No future tokens, states or labels. Keep order through antisymmetric
    # differences of the first and last quarters and the inner two.
    def encode(x):
        return norm(net.encode_video(x)[1])

    x = tokens.reshape(len(tokens), 4, 4, -1)
    p, q, r, s = encode(x.flatten(0, 1)).reshape(len(tokens), 4, -1).unbind(1)
    u = (commands * mask[:, None]).flatten(1)
    return dict(
        latent=encode(tokens),
        outer=s - p,
        inner=r - q,
        difference=x[:, 3].mean(1) - x[:, 0].mean(1),
        mean=tokens.mean(1),
        commands=u,
    )


def concatenate(xs):
    return {k: torch.cat([x[k] for x in xs]) for k in xs[0]}


def get(net, source, rep=False):
    path = frames.FOLDER / (source + ".npz") if rep else media.CACHE / "vjepa2" / (source + ".npz")
    with np.load(path, allow_pickle=False) as archive:
        a, b, u, m = [
            torch.from_numpy(archive[k]).cuda().float() for k in ("v_past", "v_fut", "act_blk", "act_mask")
        ]
    inputs = concatenate(
        [features(net, x, y, t) for x, y, t in zip(a.split(128), u.split(128), m.split(128), strict=True)]
    )
    inputs["target"] = norm(net.encode_video(b)[1])
    return inputs


def geometry(x, names, valid):
    stats = {}
    for k in names:
        data = x[k][valid]
        # Zero motion must stay zero in odd input channels.
        mu = data.mean(0) if k in ["latent", "mean"] else torch.zeros_like(data[0])
        scale = (data - mu).square().sum(1).mean().sqrt().clamp_min(1.0e-5)
        stats[k] = (mu, scale)
    return stats


def design(x, stats):
    return torch.cat([(x[k] - mu) / sd for k, (mu, sd) in stats.items()], -1)


def solve(x, train, mode, penalties):
    stats = geometry(x, MODES[mode], train)
    h = design(x, stats)[train]
    z = x["latent"][train]
    y = tangent(z, x["target"][train] - z)
    A = h.T @ h
    b = h.T @ y
    eye = torch.eye(len(A), device=A.device)
    for p in penalties:
        # Ridge in coordinates normalized by block RMS.
        ch = torch.linalg.cholesky(A + eye * (p * len(h)))
        yield dict(stats=stats, weight=torch.cholesky_solve(b, ch), ridge=p)


def predict(x, fit):
    z = x["latent"]
    change = design(x, fit["stats"]) @ fit["weight"]
    return norm(z + tangent(z, change))


def save(fit, mode):
    WEIGHTS.mkdir(exist_ok=True)
    file = WEIGHTS / (mode + ".pt")
    cpu = dict(
        stats={k: (m.cpu(), s.cpu()) for k, (m, s) in fit["stats"].items()},
        weight=fit["weight"].cpu(),
        ridge=fit["ridge"],
    )
    if file.exists():
        old = torch.load(file, weights_only=True)
        assert old["ridge"] == fit["ridge"] and torch.equal(old["weight"], cpu["weight"])
    else:
        temp = file.with_suffix(".part.pt")
        torch.save(cpu, temp)
        temp.replace(file)
    return file_digest(file)


def train(net):
    raw = []
    valid = []
    held = []
    details = {}
    for j, k in enumerate(forecast.SOURCES):
        data = get(net, k)
        raw.append(data)
        archive = frames.diag.JOINT / k.split("_")[0] / "train.npz"
        with np.load(archive, allow_pickle=False) as z:
            ep = z["episode"]
            st = z["step"]
            row = np.flatnonzero((ep[:-15] == ep[15:]) & (st[15:] - st[:-15] == 15))
            r = np.sort(np.random.default_rng(101 + j * 100).choice(row, 4096, replace=False))
            labels = ep[r]
        # Audit only. No states used in prediction, fitting or selection.
        src = media.CACHE / "vjepa2" / (k + ".npz")
        with np.load(src, allow_pickle=False) as cached, np.load(archive, allow_pickle=False) as z:
            assert np.allclose(z["state"][r + 7, 0], cached["st_cur"][:, 0])
        unique = np.unique(labels)
        ids = np.random.default_rng(42331 + j).permutation(unique)[: len(unique) // 5]
        check = np.isin(labels, ids)
        assert set(labels[check]).isdisjoint(labels[~check])
        valid.append(np.flatnonzero(~check) + 4096 * j)
        held.append(torch.tensor(np.flatnonzero(check) + 4096 * j, device="cuda"))
        details[k] = dict(
            episodes=len(unique), held=len(ids), validation=int(check.sum()), sha=file_digest(src)
        )
    x = concatenate(raw)
    train = torch.tensor(np.concatenate(valid), device="cuda")
    result = {}
    models = {}
    delta = x["target"] - x["latent"]
    none = delta.square().mean(1)
    for mode in MODES:
        scores = []
        for c in solve(x, train, mode, RIDGE):
            err = (predict(x, c) - x["target"]).square().mean(1)
            scores.append([float(err[ix].mean() / none[ix].mean()) for ix in held])
        # One choice for all inputs, worst training source first.
        winner = int(np.argmin(np.max(scores, axis=1) + 0.1 * np.mean(scores, axis=1)))
        p = RIDGE[winner]
        fit = next(solve(x, torch.arange(len(none), device="cuda"), mode, [p]))
        result[mode] = dict(ratios=scores, choice=p, sha=save(fit, mode), params=fit["weight"].numel())
        models[mode] = fit
        print("fit", mode, p, np.round(scores[winner], 6), flush=True)
    spec = dict(
        code=file_digest(Path(__file__)),
        parent=f.WEIGHT,
        parent_code=file_digest(Path(forecast.__file__)),
        subsets=details,
        models=result,
        penalties=RIDGE,
        primary="kinetic",
        purpose="One readout per comparison. All fitting and coefficient choices use only training examples. Five original video panels and the other windows are development data now. No refit of the original checkpoint or other heads.",
    )
    file = ROOT / "plan.json"
    if file.exists():
        assert f.read(file) == spec
    else:
        save_json(file, spec)
    return models, file_digest(file)


def assess(models, x):
    target = x["target"]
    errors = {k: (predict(x, w) - target).square().mean(-1) for k, w in models.items()}
    w = models["kinetic"]
    flipped = {k: (-v if k in ["outer", "inner", "difference"] else v) for k, v in x.items()}
    cases = dict(
        hold=x["latent"],
        backwards=predict(flipped, w),
        shuffled=predict(dict(x, commands=x["commands"].roll(len(target) // 2, 0)), w),
        passive=predict(dict(x, commands=x["commands"] * 0), w),
    )
    errors.update({k: (v - target).square().mean(-1) for k, v in cases.items()})
    return {k: v.tolist() for k, v in errors.items()}


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.16)
    f.seed(561270)
    net = omni_v6.load(f.MODEL, sha256=f.WEIGHT, device="cuda", attach_ssl=False).model.omni6.video.eval()
    ROOT.mkdir(exist_ok=True, parents=True)
    models, lock = train(net)
    for rep, source in [(False, "old"), (True, "separate")]:
        for k in media.VI:
            target = ROOT / (source + "_" + k + ".json")
            if target.exists():
                assert f.read(target)["plan"] == lock
                continue
            path = frames.FOLDER / (k + ".npz") if rep else media.CACHE / "vjepa2" / (k + ".npz")
            scores = assess(models, get(net, k, rep))
            save_json(target, dict(plan=lock, source=file_digest(path), values=scores))
            print(
                source,
                k,
                {t: round(100 * (1 - np.mean(v) / np.mean(scores["hold"])), 3) for t, v in scores.items()},
                flush=True,
            )


if __name__ == "__main__":
    run()
