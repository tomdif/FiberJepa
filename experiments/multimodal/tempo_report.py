"""Regenerate the registered results from the action, video and readout archives."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiberjepa import request, tempo

from ..packing import analysis as stats
from ..packing import protocol as p
from . import tempo_capture as data
from . import tempo_forecasts as pred
from . import tempo_lock as lock
from . import tempo_rate as rate
from . import tempo_request as lang
from . import tempo_scoring as score
from . import tempo_sensors as sensors
from . import tempo_words as words

OUT = Path("benchmarks/multimodal/scores/tempo")
HIDDEN = [1, 5]
BASE = "detail_video_local"
MODES = [
    ("corrected", BASE, "sum"),
    ("no_correction", "video_local", "sum"),
    ("no_example", BASE, "plain"),
    ("swap_style", BASE, "reverse"),
    ("specified", BASE, "specified"),
    ("say_both", BASE, "direct"),
    ("one_field_each", BASE, "fields"),
    ("wrist", "detail_wrist_local", "sum"),
    ("coordinates", "xyz", "sum"),
    ("pixels", "pixels", "sum"),
    ("shared_pixels", "simple_pixels", "sum"),
    ("only_pixels", "pixels_pixels", "sum"),
    ("pooled", "joint_video", "sum"),
]


def rnd(x):
    return round(float(x), 6)


def pct(x):
    return rnd(100 * np.mean(x))


def movements(split):
    records = []
    measures = []
    for j, seed in enumerate(data.seeds()[split]):
        d = sensors.verify(split, j)
        a = score.motions(d)
        measures.append(a)
        for i, code in enumerate(d["code"]):
            records.append(
                dict(
                    split=split,
                    number=j,
                    seed=seed,
                    code=int(code),
                    **{k: rnd(x[i]) for k, x in a.items()},
                )
            )
    vals = {k: np.stack([x[k] for x in measures]) for k in measures[0]}
    summary = dict(
        n=len(records),
        commands=len(records) * (data.WARM + data.STEPS),
        frames=len(records) * (data.STEPS + 1),
        within_5mm=int((vals["endpoint"] <= 5).sum()),
        max_end_mm=rnd(vals["endpoint"].max()),
        max_initial_mm=rnd(vals["start"].max()),
        means={k: x.mean(0).round(6).tolist() for k, x in vals.items()},
    )
    if split in ("new", "turn"):
        x = vals["rms"]
        s = vals["peak"]
        summary.update(
            smoother=(x[:, ::2] > x[:, 1::2]).sum(0).tolist(),
            peak_increased=(s[:, ::2] < s[:, 1::2]).sum(0).tolist(),
            monotone=np.all(np.diff(vals["midpoint"][:, ::2], axis=1) < 0, axis=1).sum().item(),
        )
    return vals, records, summary


def recognize(split, outputs, truth, frame):
    rows = []
    codes = np.array(data.SPLITS[split][-1])
    measured = outputs["xyz"][0]
    np.testing.assert_allclose(
        tempo.moments(measured)[..., 0], truth["midpoint"], atol=1e-10, rtol=0
    )
    result = {}
    for name, w in outputs.items():
        xy = frame.encode(tempo.moments(w))
        chosen = frame.choice(xy)
        hits = chosen == codes
        result[name] = hits
        for s, z, i, t in zip(rate.SEEDS, chosen, xy, w, strict=True):
            for j, y in enumerate(codes):
                err = np.abs((t[:, j] - measured[:, j]).cumsum(axis=-1))
                row = dict(
                    split=split,
                    system=name,
                    seed=s,
                    target=int(y),
                    starts=len(z),
                    right=int((z[:, j] == y).sum()),
                    mean_pace=rnd(i[:, j, 0].mean()),
                    mean_smooth=rnd(i[:, j, 1].mean()),
                    mean_progress_error=rnd(err.mean()),
                )
                row.update(
                    {f"chose_{k}": int(n) for k, n in enumerate(np.bincount(z[:, j], minlength=6))}
                )
                rows.append(row)
    table = {
        k: dict(all=pct(h), per_fit=h.sum((1, 2)).tolist(), profile_pct=[pct(i) for i in h.T])
        for k, h in result.items()
    }
    if split != "check":
        for k, h in result.items():
            table[k].update(
                missing=pct(h[:, :, HIDDEN]), missing_counts=h[:, :, HIDDEN].sum((1, 2)).tolist()
            )
        diff = (result[BASE].astype(float) - result["video_local"])[:, :, HIDDEN]
        table["correction_gain_missing"] = score.interval(diff.mean((0, 2)))
    return rows, table


def language(split, outputs, frame):
    prompts, voices = words.words(split)
    y = np.array([k for _, k in prompts])
    rows, table = [], {}
    chosen = {a: request.edits(b, frame) for a, b in outputs.items()}
    for name, z in chosen.items():
        for i, seed in enumerate(rate.SEEDS):
            for j, v in enumerate(["text", *[f"{a}@{b}" for a, b in voices]]):
                for label in np.unique(y):
                    x = z[i, j, y == label]
                    row = dict(
                        split=split,
                        arm=name,
                        seed=seed,
                        rendering=v,
                        target=int(label),
                        n=len(x),
                        right=int((x == label).sum()),
                    )
                    row.update(
                        {f"chose_{k}": int(n) for k, n in enumerate(np.bincount(x, minlength=7))}
                    )
                    rows.append(row)
        table[name] = {}
        for m, k in (("speech", slice(1, None)), ("writing", slice(0, 1))):
            a = z[:, k, :]
            good = a == y
            move = y != 6
            hold = np.isin(y, HIDDEN)
            table[name][m] = dict(
                all=pct(good),
                each=[pct(x) for x in good],
                correct=good.sum((1, 2)).tolist(),
                n_per_seed=good[0].size,
                declined=pct(good[..., ~move]),
                refused_motion=pct(a[..., move] == 6),
                motion=pct(good[..., move]),
                missing=pct(good[..., hold]) if np.any(hold) else None,
                missing_per_seed=good[..., hold].sum((1, 2)).tolist(),
                seen_motion=pct(good[..., ~hold & move]),
                profiles={str(i): pct(good[..., y == i]) for i in np.unique(y)},
            )
    if split == "paired":
        fields = {}
        for k, x in chosen.items():
            good = (x == y).astype(float).reshape(3, 5, 24, 4, 7)
            for view, t in (("speech", good[:, 1:]), ("writing", good[:, :1])):
                fields[k, view, "missing"] = t[..., HIDDEN].mean((0, 1, 3, 4))
                fields[k, view, "all"] = t.mean((0, 1, 3, 4))
        changes = {}
        for view, mono in (("speech", "voice"), ("writing", "text")):
            for m in ("missing", "all"):
                for a, b in (
                    ("separate", "complete"),
                    ("complete", "complete_" + mono),
                    ("separate", mono),
                    ("complete", "complete_local"),
                    ("separate", "separate_local"),
                    ("complete", "complete_memory"),
                    ("separate", "separate_memory"),
                ):
                    changes[f"{view}_{m}_{a}_minus_{b}"] = score.interval(
                        fields[a, view, m] - fields[b, view, m]
                    )
        table["gaps"] = changes
    return rows, table


def crossing(motion, phrases, end, frame):
    rows, means = [], {}
    main = {}
    paired = []
    for split, other in (("turn", "new"), ("new", "turn")):
        coordinates = {k: frame.encode(tempo.moments(v)) for k, v in motion[split].items()}
        endpoint = end[other]["endpoint"]
        for arm in ("complete", "separate"):
            for medium, logits in [
                ("speech", phrases[arm][:, 1:]),
                ("writing", phrases[arm][:, :1]),
            ]:
                for condition, key, op in MODES:
                    mode = []
                    for s, z, w in zip(rate.SEEDS, logits, coordinates[key], strict=True):
                        scores = score.episode(frame, z, w, endpoint, rule=op)
                        mode.append(scores["solved"])
                        rows.append(
                            dict(
                                donor=split,
                                recipient=other,
                                arm=arm,
                                cue=medium,
                                method=condition,
                                seed=s,
                                **{k: pct(x) for k, x in scores.items()},
                            )
                        )
                    table = np.stack(mode).mean(0)
                    name = "/".join([split, arm, medium, condition])
                    means[name] = pct(table)
                    if split == "turn" and arm == "complete" and medium == "speech":
                        main[condition] = table
    primary = score.interval(main["corrected"] - main["no_correction"])
    for j in range(128):
        for family in range(24):
            paired.append(
                dict(arm_pair=j, family=family, **{k: rnd(x[j, family]) for k, x in main.items()})
            )
    diffs = {k: score.interval(main["corrected"] - main[k]) for k in main if k != "corrected"}
    return rows, paired, dict(primary=primary, comparisons=diffs, percent=means)


def report(write=False):
    torch.set_num_threads(1)
    info = dict(
        registration=lock.verify(),
        answers={part: p.digest(pred.ROOT / f"{part}.npz") for part in pred.FILES},
        motions={},
        recognition={},
        requests={},
    )
    waves = set()
    for split in words.SPLITS:
        words.read(split, local=False)
        recorded = json.loads((words.ROOT / f"{split}.json").read_text())["waveforms"]
        p.check(
            not waves.intersection(recorded) and len(recorded) == len(set(recorded)),
            "Duplicate audio",
        )
        waves.update(recorded)
    frame = lang.reference()
    info["centers"] = frame.centers.round(9).tolist()
    info["proposals"] = frame.proposals.round(9).tolist()
    metrics = {}
    motions = {}
    rows = dict(reaches=[], recognition=[], language=[])
    for split in ("teach", "check", "new", "turn"):
        z, records, table = movements(split)
        metrics[split] = z
        rows["reaches"].extend(records)
        info["motions"][split] = table
        if split == "teach":
            continue
        signals = pred.answers("check_movement" if split == "check" else split)
        motions[split] = signals
        records, summary = recognize(split, signals, z, frame)
        rows["recognition"].extend(records)
        info["recognition"][split] = summary
    for split in ("check", "previous", "paired"):
        output = pred.answers(split)
        records, table = language(split, output, frame)
        rows["language"].extend(records)
        info["requests"][split] = table
    rows["compositions"], rows["cells"], info["crossing"] = crossing(
        motions, pred.answers("paired"), metrics, frame
    )
    print("primary", info["crossing"]["primary"])
    print("speech", info["requests"]["paired"]["gaps"]["speech_missing_separate_minus_complete"])
    for k, r in rows.items():
        dest = OUT / f"{k}.csv"
        stats.save(dest, stats.csv_text(r), write)
        info.setdefault("reports", {})[k] = p.digest(dest)
    stats.save(OUT / "summary.json", info, write)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--write", action="store_true")
    report(**vars(q.parse_args()))
