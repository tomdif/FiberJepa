"""Check task-specific controller timings and the shared long-task comparison."""

from __future__ import annotations

import csv
import hashlib

from .catalog import OUT, ROOT, measured, read, require

TASK_NAMES = {"cube": "Cube", "pusht": "PushT", "fourroom": "FourRoom", "ant": "AntMaze"}
DISPLAY = {
    "lewm": "LeWM (H-JEPA release)",
    "fiber": "Fiber specialist",
    "clasp5": "Fiber Clasp5",
    "hjepa_l4": "H-JEPA L4",
    "hjepa_l2": "H-JEPA L2",
    "hjepa_l3": "H-JEPA L3",
    "unified": "Unified",
    "held_frame": "Unified, held frame",
    "graph": "Unified graph",
    "held_graph": "Unified graph, held frame",
}


def standard_push():
    """Repeat both sides under the same timing conditions."""
    path = OUT / "covered.json"
    d = read(path)
    expected = read(ROOT / "latency/pusht.json")
    require(
        d["offset"] == d["horizon"] == 25
        and d["task"] == "pusht"
        and d["threads"] == 2
        and d["precision"] == "highest"
        and not d["initial_history"],
        "PushT settings",
    )
    require(
        [r["row"] for r in d["records"]] == [r["row"] for r in expected["records"]]
        and len(d["records"]) == d["samples"] == 50,
        "Starts",
    )
    meta = d["models"]["covered"]
    require(
        meta["n"] == 256
        and meta["iters"] == 12
        and meta["schedule"] == [25]
        and meta["commit"] == 25
        and meta["rank"] == 64
        and meta["sweep"]
        and meta["risk"] == meta["rate"] == 1.0,
        "Native coverage search",
    )
    scores = read(ROOT / "standard/summary.json")["native"]["tasks"]["pusht"]["methods"]
    origins = read(ROOT / "standard/sources.json")
    for k, title, rule in (("covered", "Fiber Covered", "fiber"), ("lewm", "LeWM repeat", "lewm")):
        info = d["models"][k]
        stem = "covered_s0" if rule == "fiber" else k
        require(
            info["ckpt"]
            == origins[f"results/native/pusht/{stem}_d25_b50_n50_e42.json"]["checkpoint_sha256"],
            "Unmatched fit",
        )
        score = scores[rule]
        yield measured(
            suite="Standard",
            task="PushT",
            model=title,
            device="A100",
            parameters=info["parameters"],
            unit="25-command plan",
            threads=d["threads"],
            times=[row["calls"][k]["ms"] for row in d["records"]],
            source=path,
            baseline=d["summary"][k],
            warmups=d["warmup"],
            score=f"{score['solved']} / {score['attempts']}",
            batch=d["batch"],
            seed=info["seed"],
        )


def validate(d, task, pairs):
    require(
        d["task"] == task
        and d["warmup"] == 5
        and d["precision"] == "highest"
        and d["threads"] == 2
        and d["opencv"] == 1
        and d["batch"] == 1
        and "A100" in d["gpu"],
        "Benchmark environment",
    )
    require(len(d["records"]) == len(pairs) == 50, "Missing starts")
    for i, (raw, ref) in enumerate(zip(d["records"], pairs, strict=True)):
        require(
            raw["index"] == i and all(len(bytes.fromhex(raw[k])) == 32 for k in ("pixels", "goal")),
            "Input hashes",
        )
        if "episode" in raw:
            require(
                raw["episode"] == int(ref["source_episode"]) and raw["step"] == int(ref["start"]),
                "Mismatched task pair",
            )
        require(
            all(len(bytes.fromhex(c["action"])) == 32 for c in raw["calls"].values()),
            "Action hashes",
        )


def collect(d, path, task, k, meta, interval):
    return measured(
        suite="H-JEPA tasks",
        task=TASK_NAMES[task],
        model=DISPLAY[k],
        device="A100" if meta["device"] == "cuda" else "CPU on A100 host",
        parameters=meta["parameters"],
        unit=f"Fresh {interval}-command block",
        threads=d["threads"],
        times=[r["calls"][k]["ms"] for r in d["records"]],
        source=path,
        warmups=d["warmup"],
        batch=d["batch"],
        seed=meta["fit"],
    )


def specialist():
    refs = ROOT / "hjepa"
    metadata = read(refs / "reference-runs.json")
    weights = read(refs / "native.json")
    with (refs / "reference-first.csv").open() as f:
        cases = list(csv.DictReader(f))
    for task in TASK_NAMES:
        path = OUT / f"first-{task}.json"
        d = read(path)
        validate(d, task, [r for r in cases if r["task"] == task])
        require(d["n"] == 50 and d["commit"] == 10, "Repeated plan clock")
        for k, fit in d["parameters"].items():
            known = weights[task]["0"]["policy"]
            if k in ("fiber", "clasp5"):
                require(
                    fit["fit"] == 0
                    and fit["object"] == known["ckpt"]
                    and fit["parameters"] == known["parameters"],
                    "Specialist fit",
                )
            else:
                release = metadata[f"references/{task}/{k}/seed42.json"]["release"]
                require(
                    fit["fit"] == 42
                    and fit["object"] == release["checkpoint"]
                    and all(fit[p] == release[p] for p in ("parameters", "revision", "normalizer")),
                    "Reference object",
                )
                require(all(r["calls"][k]["solves"] >= 1 for r in d["records"]), "Fresh solves")
            yield collect(d, path, task, k, fit, 10)


def shared():
    policy = read(ROOT / "shared/transfer/lock.json")["study"]["policies"]["0"]["unified"]
    with (ROOT / "hjepa/reference-first.csv").open() as f:
        cases = list(csv.DictReader(f))
    for task in ("cube", "pusht", "fourroom"):
        path = OUT / f"unified-{task}.json"
        d = read(path)
        validate(d, task, [r for r in cases if r["task"] == task])
        require(d["policy"] == policy, "Unified configuration")
        original = read(OUT / f"first-{task}.json")
        require(
            d["torch"] == original["torch"] and d["gpu"] == original["gpu"],
            "Different reference environment",
        )
        for row, ref in zip(d["records"], original["records"], strict=True):
            require(
                all(row[k] == ref[k] for k in ("index", "pixels", "goal")),
                "Different reference images",
            )
            calls = row["calls"]
            require(len({v["action"] for v in calls.values()}) == 1, "First command")
            for a, b in (("unified", "graph"), ("held_frame", "held_graph")):
                require(calls[a]["block"] == calls[b]["block"], "Changed block")
        for k, n in (("unified", 5), ("graph", 5), ("held_frame", 10), ("held_graph", 10)):
            require(all(r["calls"][k]["commit"] == n for r in d["records"]), "Feedback")
            yield collect(d, path, task, k, {**policy, "fit": 0}, n)


def sparse():
    archive = ROOT / "shared/interval/lock.json"
    expected = read(archive)["study"]["policies"]["0"]["selected"]

    with (ROOT / "hjepa/reference-first.csv").open() as f:
        cases = list(csv.DictReader(f))
    for task in ("cube", "pusht", "fourroom"):
        path = OUT / "sparse" / (task + ".json")
        d = read(path)
        ref = read(OUT / f"unified-{task}.json")
        validate(d, task, [r for r in cases if r["task"] == task])
        require(
            d["policy"] == expected
            and d["fit"] == 0
            and d["lock"] == hashlib.sha256(archive.read_bytes()).hexdigest(),
            "Ten-command policy",
        )
        require(d["gpu"] == ref["gpu"] and d["torch"] == ref["torch"], "Hardware and runtime")
        for row, q in zip(d["records"], ref["records"], strict=True):
            require(all(row[z] == q[z] for z in ("pixels", "goal", "index")), "Timer inputs")
            a = row["calls"]
            require(
                set(a) == {"eager", "graph"} and a["eager"]["full"] == a["graph"]["full"],
                "Ten-action output",
            )
            require(
                all(
                    v["action"] == q["calls"]["unified"]["action"]
                    and v["first5"] == q["calls"]["unified"]["block"]
                    for v in a.values()
                ),
                "Prefix",
            )
        for k, label in (
            ("eager", "Unified, ten commands"),
            ("graph", "Unified graph, ten commands"),
        ):
            yield measured(
                suite="H-JEPA tasks",
                task=TASK_NAMES[task],
                model=label,
                device="A100",
                parameters=expected["parameters"],
                unit="Fresh 10-command block",
                threads=d["threads"],
                times=[r["calls"][k]["ns"] / 1e6 for r in d["records"]],
                source=path,
                warmups=d["warmup"],
                batch=d["batch"],
                seed=d["fit"],
            )


def section(rows):
    content = [
        "## Longer public H-JEPA tasks",
        "",
        "Each row times a **new first plan** at 50 public starts, after five warm-ups. No subsequent buffer reads are counted. The observation and goal bytes match across the corresponding rows. Each GPU call waits for a host answer. The label gives the number of commands before another image is allowed. Unified with a held frame prepares ten commands in two internal calls using the same image. The [ten-command option](../shared/interval/README.md) uses a single plan and estimates the missing intermediate observation. Its [timer and equivalence checks](sparse/summary.json) exclude graph setup.",
        "",
        "The specialists and reference solvers ran in rotating order. Combined and Unified v2 ran [together](joint/README.md#initial-plans-on-public-images) in a separate session on the same camera inputs. Unified ran separately on the same A100 with the same simulator fork. The Ant and FourRoom specialists use CPU. Unified accepts up to five actuator coordinates, which excludes the eight-actuator Ant. The Ant reference additionally uses body observations.",
        "",
        "| Task | Controller | Device | Block | Parameters | FP32 MiB | Median ms | p95 ms |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in TASK_NAMES.values():
        for r in rows:
            if r["suite"] not in ("H-JEPA tasks", "Joint first plan") or r["task"] != name:
                continue
            size = f"{r['parameters']:,} | {r['fp32_mib']:.2f} | {r['median_ms']:.2f} | {r['p95_ms']:.2f}"
            block = r["timed_unit"].split()[1].split("-")[0]
            content.append(
                f"| {name} | [{r['model']}](../../{r['source']}) | {r['device']} | {block} | {size} |"
            )
    content.extend(
        [
            "",
            "[Task scores and weights](../hjepa/README.md) · [Native reference timer](../../experiments/performance/first.py) · [Unified timer](../../experiments/performance/observed.py)",
            "",
            "The long-task LeWM models are the flat baselines supplied with H-JEPA. Standard LeWM tasks use other checkpoints and planners. These numbers are for the named implementations, including search. They are independent of how quickly a rollout reaches its goal.",
            "",
        ]
    )
    return content
