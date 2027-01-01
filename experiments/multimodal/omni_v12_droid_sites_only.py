"""Evaluate all eligible left views of previously unused DROID shards at sites excluded from training.
Each recording contributes one hash-selected window. Report movement-stratified
Fréchet skill along with absolute distance, including near-stationary cases.
A second endpoint-only test uses the predeclared closure event.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_droid_contest as previous
from .omni_v12_droid_arc import SEEDS, Arc, T, dataset_index, diff, path, read_video, score
from .omni_v12_droid_grasp_cache import EXTRA, STAGE, split_sites
from .omni_v12_droid_path_cache import CACHE, OUT, SHARDS, digest, load, save
from .omni_v12_droid_stationary import MODES, RESULT, Anchored

HOLD = [17, 36]
PANELS = ["random", "center"]
EVAL = RESULT / "held"


def lock():
    d = load(RESULT / "plan.json")
    assert d["modes"] == MODES and d["steps"] == 8500 and d["seeds"] == SEEDS
    dataset_index(SHARDS + EXTRA + [9, 10, 11, 24, 25, 26, 28, 29, 13, 48] + HOLD)
    sites, _ = split_sites()
    learned = {sites[sid] for _, role, sid, _, _ in dataset_index(SHARDS) if role == "train"}
    test = {sid: sites[sid] for _, _, sid, cam, _ in dataset_index(HOLD) if not cam}
    excluded = {sid: site for sid, site in test.items() if site in learned}
    test = {sid: site for sid, site in test.items() if site not in learned}
    assert set(test.values()) == {4, 10} and set(excluded.values()) == {11}
    assert set(test.values()).isdisjoint(learned)
    cfg = dict(
        initial=digest(previous.RESULT / "plan.json"),
        sites=test,
        dropped=excluded,
        learned=sorted(learned),
        models=digest(RESULT / "plan.json"),
        source=digest(Path(__file__)),
        hold=HOLD,
        panels=PANELS,
        cache={str(n): digest(OUT / f"cache_{n:02}.json") for n in HOLD},
        centers={str(n): digest(STAGE / f"triplets_{n:02}.json") for n in HOLD},
        primary=d["primary"],
    )
    f = EVAL / "plan.json"
    if f.exists():
        assert load(f) == cfg
    else:
        save(f, cfg)
    return cfg


def panel(name):
    eligible = load(EVAL / "plan.json")["sites"]
    images = []
    gt = []
    ident = []
    starts = []
    if name == "random":
        for row in dataset_index(HOLD):
            n, _, sid, i, k = row
            if i != 0 or sid not in eligible:
                continue
            x, p = read_video(row)
            j = int(sid[8:16], 16) % (k - T)
            images.append(x[[j, j + T]])
            gt.append(diff(p[j : j + T + 1]))
            ident.append(sid)
            starts.append(j)
    elif name == "center":
        for n in HOLD:
            meta = load(STAGE / f"triplets_{n:02}.json")
            raw = CACHE / f"grasp/{n:02}.npz"
            assert digest(raw) == meta["frames"] and meta["manifest"] == digest(OUT / f"cache_{n:02}.json")
            with np.load(raw) as f:
                x = f["rgb"]
                y = f["actions"]
            for j, (_, sid, cam, _, t) in enumerate(meta["rows"]):
                if cam != 0 or sid not in eligible:
                    continue
                images.append(x[j, [0, 2]])
                gt.append(y[j])
                ident.append(sid)
                starts.append(t - 18)
    else:
        raise ValueError(name)
    assert len(ident) == len(set(ident)) and len(ident) > 500
    return torch.from_numpy(np.stack(images)), np.stack(gt), ident, starts


def persist(name, y, ids, starts):
    f = EVAL / name / "clips.json"
    obj = dict(ids=ids, starts=starts, gt=y[..., :3].tolist(), plan=digest(EVAL / "plan.json"))
    if f.exists():
        assert load(f) == obj
    else:
        save(f, obj)
    return digest(f)


@torch.inference_mode()
def run(fit):
    torch.set_num_threads(1)
    lock()
    if fit == 0:
        return
    for name in PANELS:
        x, y, ids, starts = panel(name)
        proof = persist(name, y, ids, starts)
        for mode in [*MODES, "inverse", "ordinary", "contest"]:
            f = (RESULT if mode in MODES else previous.RESULT) / mode / f"s{fit}_8500.pt"
            params = load(f.with_suffix(".json"))
            assert params["weights"] == digest(f) and params["seed"] == fit and params["step"] == 8500
            model = Anchored() if mode in MODES else Arc()
            model.load_state_dict(torch.load(f, map_location="cpu", weights_only=True)["state"])
            model.eval().to("cuda", memory_format=torch.channels_last)
            c, u = [torch.cat(v).cpu().numpy() for v in zip(*(model(t.cuda()) for t in x.split(128)))]
            a = path(c, u)
            values, radii = score(a, y)
            target = EVAL / name / f"{mode}_{fit}.json"
            active = radii >= 0.08
            rec = dict(
                weights=params["weights"],
                proof=proof,
                actions=a[..., :3].tolist(),
                scores=[float(v) if np.isfinite(v) else None for v in values],
                active=int(active.sum()),
                metric=float(values[active].mean()),
                levels=radii.tolist(),
            )
            if target.exists():
                assert load(target) == rec
            else:
                save(target, rec)
            print(
                name,
                mode,
                fit,
                len(ids),
                rec["active"],
                round(rec["metric"] * 100, 3),
                round(np.nanmean(values) * 100, 2),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fit", choices=[0] + SEEDS, type=int, default=0)
    run(**vars(p.parse_args()))
