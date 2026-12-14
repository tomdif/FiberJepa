"""Recompute the multi-source comparisons from individual, checksum-bound predictions."""

from __future__ import annotations

import numpy as np

from . import (
    audit,
    development,
    evaluate,
    evidence,
    protocol,
    speech_control,
    speech_world,
    streams,
)
from .download import digest
from .robot_data import ensure


def rooms(name, split, model):
    meta, scores = audit.intervention("voice", name, split, model)
    path = audit.ROOT / "rooms" / (split + ".npz")
    ensure(meta["world"] == digest(path), "Wrong room rendering or trajectories")
    data = audit.arrays(path)
    evidence.exact(data, scores, ("cross", "label"))
    programs = speech_world.programs()
    for j, (axis, sign, start, doors, seed, permutation) in enumerate(speech_world.design(split)):
        labels = axis * 2 + np.arange(2)
        expected = start[None] + speech_world.DISTANCE * speech_world.AXES[labels]
        ensure(data["seed"][j] == seed, "Unexpected seed")
        for k, v in dict(
            state=start,
            doors=doors,
            label=labels,
            plan=programs[permutation],
            goal=expected,
            cross=speech_world.AXES[labels, axis] == sign,
        ).items():
            ensure(np.array_equal(v, data[k][j]), "Changed room " + k)
    distance = np.linalg.norm(
        data["trajectory"][:, :, None, :, -1, :] - data["goal"][:, None, :, None, :], axis=-1
    )
    valid = distance < speech_world.RADIUS
    ensure(np.array_equal(valid, data["hit"]), "Wrong spatial score")
    for k in speech_control.METHODS:
        selection = scores[k + "_choice"]
        hit = np.take_along_axis(valid, selection[..., None], axis=-1)[..., 0]
        ensure(np.array_equal(hit, scores[k]), "Wrong reported outcomes " + k)
    n = len(valid)
    ensure(
        n == speech_world.COUNT[split] == meta["groups"]
        and meta["decisions"] == 4 * n
        and meta["clips"] == 2 * n
        and meta["speakers"] == len(np.unique(scores["speaker"])),
        "Voice counts",
    )
    ensure(
        np.array_equal(scores["recognized"][:, 0], scores["recognized"][:, 1])
        and scores["recognized"][:, 0].sum() == meta["recognized"],
        "Spoken recognition",
    )
    for key, axis in (("without_camera_choice", 1), ("without_voice_choice", 2)):
        ensure(np.all(np.diff(scores[key], axis=axis) == 0), "Intervention leak")
    keep = protocol.designs()[split]["first_new_start"]
    sample = {k: v[keep] for k, v in scores.items()}
    return dict(
        **meta, unique_start=dict(groups=len(keep), stats=speech_control.summary(sample))
    ), scores


def numeric_controls(split):
    file = audit.ROOT / "contact" / (split + ".npz")
    m, d = audit.checked(file)
    ensure(
        m["train"] == audit.pack_hash("cria", "train")
        and m["data"] == audit.pack_hash("cria", split)
        and m["params"] == digest(file.parent / "passive.npz")
        and m["split"] == split,
        "Passive fit",
    )
    ensure(
        len(np.unique(d["row"])) == m["examples"] and len(np.unique(d["cluster"])) == m["episodes"],
        "Control origins",
    )
    audit.close(m["metrics"], evaluate.public_metrics(d))
    for k in ("setpoint", "last_command", "passive"):
        ensure(np.array_equal(d[k + "_cm"], d[k + "_by_horizon"][:, -1]), "Setpoint alignment")
    return m, d


def metrics(name, model, domain, split):
    m, d = audit.panel(name, domain, split, model)
    vectors, recall = audit.panel(name, domain, split, model, section="recall")
    evidence.exact(d, recall)
    if domain != "speech":
        k = recall["within_row"]
        ensure(
            np.array_equal(d["cluster"][k], recall["within_cluster"])
            and len(np.unique(k)) == len(k),
            "Recall gallery",
        )
    row = dict(predictions=m, embedding=vectors)
    if domain in streams.ROBOT:
        regression, z = audit.specialist(domain, split)
        evidence.exact(d, z)
        row["regression"] = regression
        if domain == "cria":
            c, ctrl = numeric_controls(split)
            evidence.exact(d, ctrl)
            row["controls"] = c
        if domain == "shear":
            ensure(
                np.allclose(z["cart_truth"], d["cart_truth"], rtol=5e-6, atol=0.0001),
                "Different pad positions",
            )
            for mode in ("all", "net", "passive", "blindforce"):
                ensure(
                    evidence.order(d, mode).mean() == m["metrics"][mode + "_cart_order"],
                    "Order score",
                )
    return row


def sheet(name, model, split, domains, *, phone=True):
    extra = split == "extra"
    section = {}
    for source in domains:
        part = split
        if extra:
            pair = [k for k, v in evaluate.SETS.items() if v == source]
            if not pair:
                continue
            part = pair[0]
        section[source] = metrics(name, model, source, part)
    result = dict(model=model, panel=section)
    if not extra:
        result["voice"] = rooms(name, split, model)[0]
        if "soundact" in domains:
            m, d = audit.intervention("synchrony", name, split, model)
            ensure(
                len(d["row"])
                == audit.record(streams.DATA / "soundact" / "index.json")[split]["windows"],
                "All-window panel",
            )
            result["synchrony"] = dict(record=m, episodes=development.paired_audio(d))
            result["early"] = audit.intervention("listening", name, split, model)[0]
    if phone:
        part = "watch" if extra else split
        meta, x = evidence.wearable(name, part, "wisdm" in domains)
        result["phone"] = meta
        if "wisdm" in domains:
            # Accelerated primary panels and separate CPU controls use the
            # same physical measurements. Last-bit arithmetic may differ.
            d = audit.panel(name, "wisdm", part, model)[1]
            evidence.exact(d, x, ("row", "cluster", "label"))
            result["device_disagreement"] = int((d["prediction"] != x["model_prediction"]).sum())
    return result


def compact(sheet):
    panel = sheet["panel"]
    values = {name: item["predictions"]["metrics"] for name, item in panel.items()}
    out = {}
    for name, v in values.items():
        if "all_cm" in v:
            out[name + "_cm"] = v["all_cm"]
        if name == "cria":
            out["passive_cm"] = v["passive_cm"]
            out["force"] = v["all_touch"][-1]
        if name == "shear":
            out.update(order=v["all_cart_order"], cart_mm=v["all_cart"])
        if name in ("speech", "libero"):
            out[name] = v["rank_top1"]
        if name == "libero":
            out["libero_40"] = v["open_rank_top1"]
    if "voice" in sheet:
        m = sheet["voice"]
        out.update(
            voice=m["stats"]["voice"]["total"] / m["decisions"],
            both=m["stats"]["voice"]["both"] / m["groups"],
            four=m["stats"]["voice"]["all_four"] / m["groups"],
        )
    if "synchrony" in sheet:
        a = sheet["synchrony"]["episodes"]
        out["recordings_cm"] = a["full"]["cm"]
        out["muted_cm"] = a["silent"]["cm"]
    if "phone" in sheet:
        p = sheet["phone"]["metrics"]
        out.update(activity=p["model_prediction"], motion=p["model_error"][-1])
    return out
