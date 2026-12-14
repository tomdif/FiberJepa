"""Check the frozen encoders and reconstruct all alignment statistics without raw data."""

from __future__ import annotations

import argparse
import json

import numpy as np

from . import independent_align as al
from . import tables
from .download import digest
from .robot_data import ensure

exp = al.exp
fit = al.fit
OUT = tables.FOLDER / "independent"
DRAWS = 20000
SEED = 17923541


def effective_rank(values):
    """Exponential Shannon entropy of normalized covariance eigenvalues."""
    ensure(values.ndim == 1 and values.min() > -1e-10 and values.max() > 0, "Invalid spectrum")
    p = values[values > 0]
    p = p / p.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def recall(counts, k):
    """Expected hits, including ties with any number of strictly higher scores."""
    higher, equal = counts[..., 0], counts[..., 1]
    ensure(k > 0 and higher.min() >= 0 and equal.min() >= 1, "Invalid rank or cutoff")
    return ((k - higher) / equal).clip(0, 1)


def estimates(cosine, rank):
    return dict(
        cosine=float(cosine.mean()),
        point_rmse=float(np.sqrt(max(0, 2 - 2 * cosine.mean()))),
        forward1=float(recall(rank, 1)[:, 0].mean()),
        forward10=float(recall(rank, 10)[:, 0].mean()),
        backward1=float(recall(rank, 1)[:, 1].mean()),
        backward10=float(recall(rank, 10)[:, 1].mean()),
    )


def load_pair(a, b):
    key = a + "__" + b
    data = {}
    checks = {}
    for part in exp.PARTS:
        path = al.DEST / part / (key + ".npz")
        with np.load(path, allow_pickle=False) as f:
            data[part] = dict(f)
        checks[part] = digest(path)
        ensure(all(np.isfinite(x).all() for x in data[part].values()), "Invalid scores")
    spec = dict(left=a, right=b, lock=digest(exp.LOCK), conditions=list(al.VIEWS), results=checks)
    ensure(json.loads((al.DEST / (key + ".json")).read_text()) == spec, "Changed score file")
    p = data.pop("dev")
    maps = p["matrices"]
    d = fit.CFG.latent
    m = exp.SIZES["dev"]
    ensure(maps.shape == (4, d, d) and p["means"].shape == (2, d), "Changed map size")
    np.testing.assert_allclose(maps, al.maps(p["cross"], p["shuffled"]), atol=1e-8, rtol=0)
    eye = np.tile(np.eye(d), (len(maps), 1, 1))
    np.testing.assert_allclose(maps @ maps.transpose(0, 2, 1), eye, atol=1e-12, rtol=0)
    ensure(np.linalg.det(maps[1]) > 0, "Improper rotation")
    development = np.einsum("kij,ij->k", maps, p["cross"]) / m
    np.testing.assert_allclose(development, p["development"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        development[0], np.linalg.svd(p["cross"], compute_uv=False).sum() / m, atol=1e-12, rtol=0
    )
    for part, results in data.items():
        n = exp.SIZES[part]
        rank = results["rank"]
        cos = results["cosine"]
        ensure(
            rank.shape == (len(al.VIEWS), n, 2, 2)
            and rank.dtype.kind in "iu"
            and rank.sum(-1).max() <= n
            and cos.shape == rank.shape[:2]
            and np.abs(cos).max() <= 1 + 1e-10
            and results["spectrum"].shape == (2, d)
            and results["distance"].shape == (5,),
            "Invalid gallery",
        )
    return dict(det=round(float(np.linalg.det(maps[0]))), development=development.tolist()), data


def bootstrap(values, seed=SEED, draws=DRAWS):
    """Each row contains every contrast for a scene, after averaging fits."""
    ensure(values.ndim == 2 and len(values) > 0, "Missing contrasts")
    g = np.random.default_rng(seed)
    n = len(values)
    out = []
    for i in range(0, draws, 128):
        indices = g.integers(n, size=(min(128, draws - i), n))
        out.append(values[indices].mean(1))
    return np.quantile(np.concatenate(out), [0.025, 0.975], axis=0).T


def contrasts(raw, seed):
    def curve(a, b, v="orthogonal"):
        rows = [raw[f"{a}_{s}__{b}_{s}"][al.VIEWS.index(v)] for s in fit.SEEDS]
        return np.stack(rows)

    paired = {}
    for a, b, x, y in (
        ("text", "rgb", "text_same", "rgb"),
        ("audio", "rgb", "audio_same", "rgb"),
        ("text", "audio", "text_same", "audio_same"),
        ("text", "audio", "text_same", "audio"),
        ("text", "audio", "text", "audio_same"),
    ):
        paired[f"{a}_{b}_minus_{x}_{y}"] = curve(a, b) - curve(x, y)
    for a, b in (("text", "rgb"), ("audio", "rgb"), ("text", "audio")):
        paired[f"{a}_{b}_minus_shuffled"] = curve(a, b) - curve(a, b, "shuffled")
    values = np.stack([v.mean(0) for v in paired.values()], 1)
    intervals = bootstrap(values, seed)
    return {
        k: dict(mean=float(v.mean()), per_seed=v.mean(1).tolist(), ci95=c.tolist())
        for (k, v), c in zip(paired.items(), intervals, strict=True)
    }


def run(write=False):
    spec = exp.verify()
    params = {}
    for name in spec["fits"]:
        d = json.loads((fit.ROOT / "train" / (name + ".json")).read_text())
        params[name] = {k: d[k] for k in ("parameters", "active_parameters", "observations")}
    rows = []
    stats = {}
    raw = {part: {} for part in exp.PARTS[1:]}
    for a, b in al.comparisons():
        key = a + "__" + b
        info, data = load_pair(a, b)
        stats[key] = info
        for part, r in data.items():
            n = exp.SIZES[part]
            raw[part][key] = r["cosine"]
            er = [effective_rank(x) for x in r["spectrum"]]
            geom = al.shape(r["distance"], n)
            stats[key][part] = dict(**geom, effective_rank=er)
            for j, view in enumerate(al.VIEWS):
                rows.append(
                    dict(
                        gallery=part,
                        left=a,
                        right=b,
                        view=view,
                        scenes=n,
                        **estimates(r["cosine"][j], r["rank"][j]),
                    )
                )
    summaries = []
    for part in raw:
        for left, right in (*al.PAIRS, *[(k, k) for k in fit.KINDS]):
            group = [
                q
                for q in rows
                if q["left"].rsplit("_", 1)[0] == left
                and q["right"].rsplit("_", 1)[0] == right
                and q["gallery"] == part
            ]
            v = [q for q in group if q["view"] == "orthogonal"]
            ensure(len(v) == len(fit.SEEDS), "Incomplete seeds")
            g = [stats[q["left"] + "__" + q["right"]][part] for q in v]
            avg = {k: float(np.mean([q[k] for q in v])) for k in v[0] if isinstance(v[0][k], float)}
            controls = {
                k: float(np.mean([q["cosine"] for q in group if q["view"] == k]))
                for k in al.VIEWS[1:]
            }
            shape = {k: float(np.mean([s[k] for s in g])) for k in ("pearson", "distance_rmse")}
            summaries.append(
                dict(
                    gallery=part,
                    left=left,
                    right=right,
                    **avg,
                    **controls,
                    **shape,
                    rank_left=float(np.mean([s["effective_rank"][0] for s in g])),
                    rank_right=float(np.mean([s["effective_rank"][1] for s in g])),
                )
            )
    paired = {part: contrasts(t, SEED + i) for i, (part, t) in enumerate(raw.items())}
    result = dict(
        lock=digest(exp.LOCK),
        parameters=params,
        seeds=fit.SEEDS,
        sizes=exp.SIZES,
        views=al.VIEWS,
        bootstrap_seed=SEED,
        draws=DRAWS,
        contrasts=paired,
        alignment=stats,
    )
    tables.setfile(OUT / "summary.csv", tables.csv_text(summaries), write)
    tables.setfile(OUT / "conditions.csv", tables.csv_text(rows), write)
    tables.setfile(OUT / "geometry.json", result, write)
    for part in raw:
        print(part, "text to RGB", paired[part]["text_rgb_minus_text_same_rgb"])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    run(p.parse_args().write)
