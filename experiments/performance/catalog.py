"""Build size and latency rows from individual, batch-one controller calls."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

ROOT = Path("benchmarks")
OUT = ROOT / "performance"
NAMES = {"tworoom": "TwoRoom", "reacher": "Reacher", "cube": "Cube", "pusht": "PushT"}
DISPLAY = {
    "native": "Tempo, traced",
    "brake_trace": "Tempo, traced with brake skips",
    "brake_eager": "Tempo, eager with brake skips",
    "cpu_1_tempo": "Tempo, eager",
    "cpu_1_contour": "Contour",
    "cpu_1_legacy": "Aligned original",
    "cuda_1_tempo": "Tempo, CUDA graph",
    "cuda_1_contour": "Contour, CUDA graph",
    "cuda_1_legacy": "Aligned original, CUDA graph",
}
BEGIN = "<!-- size-latency:start -->"
END = "<!-- size-latency:end -->"


def read(path):
    return json.loads(Path(path).read_text())


def require(test, msg):
    if not test:
        raise ValueError(msg)


def measured(
    *,
    suite,
    task,
    model,
    device,
    parameters,
    unit,
    threads,
    times,
    source,
    baseline=None,
    warmups=0,
    score="",
    batch=1,
    seed=0,
):
    v = np.asarray(times, dtype=np.float64).ravel()
    require(len(v) >= 10 and np.isfinite(v).all() and v.min() > 0, "Invalid call times")
    require(isinstance(parameters, int) and parameters >= 0, "Parameter count")
    require(batch == 1, "Keep throughput separate")
    med, p95 = np.quantile(v, [0.5, 0.95])
    if baseline is not None:
        for name, key in ((med, "median_ms"), (p95, "p95_ms")):
            require(abs(baseline[key] - name) < 0.000051, "Timing summary differs from raw calls")
    path = Path(source)
    return dict(
        suite=suite,
        task=task,
        model=model,
        score=score,
        parameters=parameters,
        fp32_mib=round(4 * parameters / 2**20, 4),
        device=device,
        threads=threads,
        batch=batch,
        timed_unit=unit,
        median_ms=round(float(med), 6),
        p95_ms=round(float(p95), 6),
        mean_ms=round(float(v.mean()), 6),
        max_ms=round(float(v.max()), 6),
        calls=len(v),
        warmup_calls=warmups,
        fit=seed,
        source=str(path),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def standard():
    scores = read(ROOT / "standard/summary.json")["native"]["tasks"]
    origins = read(ROOT / "standard/sources.json")
    with (ROOT / "standard/native.csv").open() as f:
        native = list(csv.DictReader(f))
    for task, label in NAMES.items():
        path = ROOT / "latency" / f"{task}.json"
        d = read(path)
        require(
            d["task"] == task and d["offset"] == d["horizon"] == 25 and not d["initial_history"],
            "Plan settings",
        )
        ids = [int(r["row"]) for r in native if r["task"] == task]
        require([row["row"] for row in d["records"]] == ids and len(ids) == 50, "Different starts")
        for arm, spec in d["models"].items():
            name = {
                "lewm": "LeWM",
                "bridge": "Fiber Bridge",
                "fiber_no_projection": "Fiber without projection",
                "fiber": "Fiber" if task != "pusht" else "Fiber initial",
            }[arm]
            score = ""
            # The native PushT column uses Covered. Both earlier timers have a
            # different policy even where individual weight digests coincide.
            if arm == "lewm" or (arm == "fiber" and task != "pusht"):
                record = scores[task]["methods"][arm]
                score = f"{record['solved']} / {record['attempts']}"
                prefix = "lewm" if arm == "lewm" else "fiber_s0"
                ref = origins[f"results/native/{task}/{prefix}_d25_b50_n50_e42.json"]
                require(ref["checkpoint_sha256"] == spec["ckpt"], "Wrong weights")
            yield measured(
                suite="Standard",
                task=label,
                model=name,
                device="A100" if spec["device"] == "cuda" else "CPU on A100 host",
                parameters=spec["parameters"],
                unit="25-command plan",
                threads=d["threads"],
                times=[row["calls"][arm]["ms"] for row in d["records"]],
                source=path,
                baseline=d["summary"][arm],
                warmups=d["warmup"],
                score=score,
                batch=d["batch"],
                seed=spec["seed"],
            )


def feedback():
    folder = ROOT / "tempo/latency"
    default = read(folder / "cpu_1_tempo.json")
    for f, label in DISPLAY.items():
        path = folder / f"{f}.json"
        item = read(path)
        require(item["streams"] == default["streams"], "Different frame streams")
        require(len(item["episodes"]) == 120 and item["warmups"] == 2, "Unexpected panel")
        times = np.array([v["act_us"] for v in item["episodes"]]) / 1000
        require(times.shape == (120, 25), "Unexpected feedback calls")
        yield measured(
            suite="Transfer",
            task="RGB feedback",
            model=label,
            device=item["device"],
            parameters=item.get("parameters", default["parameters"]),
            unit="1 command",
            threads=item["threads"],
            times=times,
            source=path,
            baseline=item["summary"],
            warmups=50,
            batch=item.get("batch", 1),
            seed=item.get("seed", default["seed"]),
        )


def records():
    from . import combined, joint, joint_first, multitask, native

    return [
        *feedback(),
        *standard(),
        *native.standard_push(),
        *native.specialist(),
        *native.shared(),
        *native.sparse(),
        *multitask.audited(),
        *combined.audited(),
        *joint.audited(),
        *joint_first.audited(),
    ]


def csv_table(rows):
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()


def number(r):
    return f"{r['parameters']:,} | {r['fp32_mib']:.2f} | {r['median_ms']:.2f} | {r['p95_ms']:.2f}"


def digest_table(rows, prefix):
    text = [
        "## Model size and planning latency",
        "",
        f"[Optional search skipping]({prefix}performance/bounded/README.md) reduced median first-call time on the M3 Max CPU to 7.23 ms on Cube and 7.56 ms on Reacher. It changed 13 first-hit times in 1,050 paired checks, with no change in success. It provided no speedup on PushT.",
        "",
        "Times are for one input at a time after warm-up. The 95th percentile (p95) shows how long the slower calls took. FP32 size counts four bytes per parameter. Runtime memory also includes activations, search buffers and other state.",
        "",
        "| Task and controller | Device | Output per call | Parameters | FP32 MiB | Median ms | p95 ms |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    selected = [
        r
        for r in rows
        if r["suite"] == "One policy"
        and r["task"] == "PushT"
        and r["timed_unit"] == "First plan"
        and (
            (
                r["model"] in ("Unified graph", "INTACT E5 Direct", "Shared graph")
                and r["device"] == "A100"
            )
            or (r["model"] == "Unified graph" and r["device"] == "RTX PRO 6000")
            or (r["model"] == "Unified" and r["device"] == "Apple M3 Max")
        )
    ]
    for r in selected:
        url = prefix + r["source"].removeprefix("benchmarks/")
        text.append(
            f"| [PushT · {r['model']}]({url}) | {r['device']} | 25-command plan | {number(r)} |"
        )
    for r in rows:
        if r["task"] == "PushT" and r["model"] in (
            "Unified graph, ten commands",
            "H-JEPA L2",
            "LeWM (H-JEPA release)",
        ):
            url = prefix + r["source"].removeprefix("benchmarks/")
            text.append(
                f"| [PushT · {r['model']}]({url}) | {r['device']} | {r['timed_unit']} | {number(r)} |"
            )
        if r["model"] not in (
            "Tempo, traced",
            "Tempo, CUDA graph",
            "Tempo, traced with brake skips",
            "Contour",
            "Fiber",
            "Fiber Covered",
            "LeWM repeat",
            "LeWM",
        ):
            continue
        if r["model"] == "LeWM" and r["task"] != "Cube":
            continue
        title = r["model"] if r["suite"] == "Transfer" else r["task"] + " · " + r["model"]
        url = prefix + r["source"].removeprefix("benchmarks/")
        text.append(f"| [{title}]({url}) | {r['device']} | {r['timed_unit']} | {number(r)} |")
    text += [
        "",
        f"[Results by model and device]({prefix}performance/README.md) · [Download timing summary]({prefix}performance/calls.csv)",
        "",
        f"For the 25-command plans, Unified, Shared and E5 reobserve after five commands. The [longer public tasks]({prefix}shared/interval/README.md) use ten-command blocks for the matched comparisons. Graph times exclude setup. Covered and the LeWM repeat are a separate standard PushT comparison. Tempo and Contour return a single command. A plan time cannot be divided by its length to estimate feedback latency.",
    ]
    return "\n".join(text)


def table(rows):
    from . import combined, joint, multitask, native

    text = [
        "# Results, parameter counts and latency",
        "",
        "**Unified uses one checkpoint across all four tasks.** The earlier specialists use separate networks. Every measurement times one input after warm-up, including transfer of the answer back to host memory. Click a controller for its raw timings.",
        "",
        "[All benchmark results](../README.md) · [CSV with exact counts and timing sources](calls.csv) · [Rebuild this page](../../experiments/performance/catalog.py)",
        "",
        "**Multimodal model timing.** The [4,998,714-parameter network](../multimodal/timing.md#shared-predictors) predicted the result of one camera-guided plan in 2.84 ms on one M3 Max CPU thread. The [5,244,250-parameter motor system](../multimodal/timing.md#motor-forecasts) evaluated 64 alternatives in 3.02 ms from one set of robot readings. These times measure forecasts. The [complete eight-command controller](../packing/kinetic.md#eight-action-planner-latency) also chooses an object and constructs actions.",
        "",
        *multitask.timing_section(rows),
        *joint.section(rows),
        *combined.section(rows),
        *native.section(rows),
        "## One fresh image to one pushing command",
        "",
        "The controller receives the goal at reset. Each timed call processes a new RGB frame, estimates the pose, decides how to move and returns one command. Each method gets the same 120 streams after two full streams for warm-up. CPU rows use an Apple M3 Max. CUDA graphs run on an RTX PRO 6000 Blackwell Server Edition. A skipped search still includes the observation and brake command. In the traced run 1,425 of 3,000 frames qualified for a skip.",
        "",
        "| Controller | Device | CPU threads | Parameters | FP32 MiB | Median ms | p95 ms | Calls |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        if r["suite"] == "Transfer":
            text.append(
                f"| [{r['model']}](../../{r['source']}) | {r['device']} | {r['threads']} | {number(r)} | {r['calls']:,} |"
            )
    text += [
        "",
        "[Timing protocol, command parity and worst calls](../tempo/latency/README.md) · [Transfer success](../contour/README.md) · [Push-T Pro results](../tempo-pro/README.md)",
        "",
        "Two traced calls with skips exceeded the 100 ms window for a 10 Hz control loop. The maximum was 143.59 ms. The stream replay measures compute. Its prerecorded future observations are independent of the issued actions, so success is evaluated separately in closed loop.",
        "",
        "## Standard visual control",
        "",
        "Each call takes a current and goal image and returns a complete 25-command plan. The first call starts without action history. We timed the same 50 starts per environment once per policy after five warm-ups, rotating model order. The host has an NVIDIA A100-SXM4-80GB and uses two PyTorch CPU threads. CPU rows do not use the accelerator. Each A100 call is synchronized.",
        "",
        "| Task and controller | Native successes | Device | Parameters | FP32 MiB | Median ms | p95 ms |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        if r["suite"] == "Standard":
            mark = r["score"] or "—"
            text.append(
                f"| [{r['task']} · {r['model']}](../../{r['source']}) | {mark} | {r['device']} | {number(r)} |"
            )
    text += [
        "",
        "[Native results](../standard/README.md) · [Timing protocol](../latency/README.md) · [Raw episode outcomes](../standard/native.csv)",
        "",
        "Fiber success counts combine three fits on the same 50 starts, with timing for fit 0. LeWM has one checkpoint per task. The command budget for success is 50. A dash marks a timing control without this exact native score. The current native PushT controller is Covered. We timed Covered and the LeWM repeat together with alternating order. The earlier timers for other PushT methods are separate sessions.",
        "",
        "## Reading the measurements",
        "",
        "Parameter counts refer to one deployed model configuration. The FP32 estimate is the parameter count times four divided by 1,048,576. Checkpoint files can contain additional arrays and metadata. Neither file size nor working memory is measured by this estimate.",
        "",
        "Timing excludes model loading, image acquisition, simulator steps, rendering, file I/O and robot communication. Search budgets differ across systems. Compare matching task, hardware and output lengths. The [H-JEPA evaluations](../hjepa/README.md) use the same weights for Unified and separate weights for the specialists and released planners.",
        "",
        "Run `python -m experiments.performance.catalog` from the repository root to recalculate the displayed figures and check the CSV against the per-call records.",
    ]
    return "\n".join(text) + "\n"


def update(path, value, write):
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)
    else:
        require(path.read_text() == value, f"Out of date {path}")


def main(write=False):
    rows = records()
    update(OUT / "calls.csv", csv_table(rows), write)
    update(OUT / "README.md", table(rows), write)
    for file, before, prefix in (
        (Path("README.md"), "## Standard visual control", "benchmarks/"),
        (ROOT / "README.md", "| Experiment | Inputs and task", ""),
    ):
        s = file.read_text()
        if BEGIN not in s:
            require(write and s.count(before) == 1, "Missing table marker")
            s = s.replace(before, f"{BEGIN}\n{END}\n\n" + before)
        require(s.count(BEGIN) == s.count(END) == 1, "Ambiguous table markers")
        content = (
            s.split(BEGIN)[0]
            + BEGIN
            + "\n"
            + digest_table(rows, prefix)
            + "\n"
            + END
            + s.split(END)[1]
        )
        update(file, content, write)
    print(f"Verified {len(rows)} timing rows, {sum(r['calls'] for r in rows):,} batch-one calls")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    main(**vars(cli.parse_args()))
