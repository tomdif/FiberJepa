"""Frozen comparison on held-out DROID sites using one camera only."""

from pathlib import Path

import numpy as np
import torch

from .omni_v12_droid_arc import dataset_index, path, score
from .omni_v12_droid_minimax import Contact
from .omni_v12_droid_opposite import PANEL, RESULT, SEEDS, SITES, STAGE, TRAIN, lock
from .omni_v12_droid_path_cache import CACHE, OUT, digest, load, save


def freeze():
    cfg = lock()
    sha = {}
    for k in [*cfg["variants"], "mean_all"]:
        for seed in SEEDS:
            f = (STAGE if k == "mean_all" else RESULT) / k / f"fit_{seed}.pt"
            r = load(f.with_suffix(".json"))
            if k != "mean_all":
                assert r["protocol"] == digest(RESULT / "plan.json")
            assert r["weights"] == digest(f)
            sha[f"{k}_{seed}"] = r["weights"]
    record = dict(source=digest(Path(__file__)), protocol=digest(RESULT / "plan.json"), weights=sha)
    file = RESULT / "frozen.json"
    if file.exists():
        assert load(file) == record
    else:
        save(file, record)
    return record


def panel():
    dataset_index(TRAIN + [28, 29] + PANEL)
    inputs = []
    y = []
    ids = []
    loc = []
    for n in PANEL:
        f = CACHE / f"grasp/{n:02}.npz"
        receipt = load(STAGE / f"triplets_{n:02}.json")
        assert receipt["frames"] == digest(f) and receipt["manifest"] == digest(OUT / f"cache_{n:02}.json")
        rows = receipt["rows"]
        ok = [j for j, (_, sid, i, site, _) in enumerate(rows) if i == 0 and site in SITES]
        if ok:
            ids.extend(rows[j][1] for j in ok)
            loc.extend(rows[j][3] for j in ok)
            with np.load(f) as data:
                inputs.append(data["rgb"][ok][:, [0, -1]])
                y.append(data["actions"][ok])
    assert len(ids) == len(set(ids))
    return np.concatenate(inputs), np.concatenate(y), ids, np.array(loc)


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    cfg = freeze()
    x, gt, ids, loc = panel()
    assert x.shape[1] == 2
    out = RESULT / "eval"
    rows = out / "clips.json"
    save(
        rows,
        dict(
            records=ids,
            gt=gt[..., :3].tolist(),
            sites=loc.tolist(),
            weights=digest(RESULT / "frozen.json"),
            inputs={str(n): digest(STAGE / f"triplets_{n:02}.json") for n in PANEL},
        ),
    )
    print("sites", np.unique(loc, return_counts=True))
    for key, sha in cfg["weights"].items():
        k, s = key.rsplit("_", 1)
        f = (STAGE if k == "mean_all" else RESULT) / k / f"fit_{s}.pt"
        assert digest(f) == sha
        model = Contact()
        model.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        model.eval().to("cuda", memory_format=torch.channels_last)
        u, c = [
            torch.cat(o).cpu().numpy()
            for o in zip(*(model(chunk.cuda())[:2] for chunk in torch.as_tensor(x).split(96)))
        ]
        a = path(c, u)
        values, radii = score(a, gt)
        assert np.isfinite(values).all()
        summary = {
            str(site): float(values[loc == site].mean()) for site in SITES if (loc == site).sum() >= 50
        }
        save(
            out / f"{key}.json",
            dict(
                clips=digest(rows),
                weights=sha,
                actions=a[..., :3].tolist(),
                scores=values.tolist(),
                means=summary,
            ),
        )
        print(
            key,
            {k: round(v * 100, 2) for k, v in summary.items()},
            round(100 * np.mean(list(summary.values())), 2),
            flush=True,
        )


if __name__ == "__main__":
    run()
