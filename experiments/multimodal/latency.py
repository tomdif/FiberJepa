"""Measure eager FP32 inference, scene reuse and fixed-origin history scaling.

No environment, image decoder or training loader is in the loop. CPU and
GPU use the same deterministic inputs and public model interface. Time
through device completion, including validation in that interface.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import (
    Query,
    Signal,
    SpeechFeatures,
    encode_text,
    load_checkpoint,
    predict_batch,
)

from . import streams
from .robot_data import ensure

MODELS = (
    "joint_micro",
    "joint_small",
    "joint_base",
    "unified_s0",
    "unified_micro42",
    "unified_s42",
    "unified_base42",
    "unified_large42",
)
HARDWARE = {"apple": "Apple M3 Max", "rtx": "RTX PRO 6000", "a100": "A100"}
WORK = ("motion", "speech", "all", "mixed", "camera", "reuse8", "reuse64", "reencode64", "reuse512")
LENGTHS = (64, 1024, 16384, 65536)
TRIALS = 100
WARMUP = 10
CHUNK = 256
CONTEXT_RUNS = 5
TOL = 1e-4
FOLDER = Path("benchmarks/multimodal/latency")
ROOT = Path("models/multimodal")


def sha(x):
    z = x.detach().cpu().contiguous().numpy()
    return hashlib.sha256(str((z.dtype, z.shape)).encode() + z.tobytes()).hexdigest()


def flatten(output):
    if isinstance(output, torch.Tensor):
        return output.reshape(-1)
    return torch.cat([flatten(t) for t in output])


def equivalent(x, y, threshold=TOL):
    x, y = flatten(x), flatten(y)
    ensure(x.shape == y.shape, "Different result shapes")
    maximum = float((x.float() - y.float()).abs().max())
    ensure(np.isfinite(maximum) and maximum <= threshold, f"Parity failure {maximum}")
    return maximum


def levels(generator, shape):
    """Exactly representable binary fractions across CPU instruction sets."""
    return (
        torch.from_numpy(generator.integers(-16384, 16384, shape, dtype=np.int32)).float() / 16384
    )


def inputs(model):
    device = model.encoder.prior.device
    seed = np.random.default_rng(459015)
    source = {}

    def feature(k, shape, dtype=torch.float32):
        if dtype == torch.uint8:
            x = torch.from_numpy(seed.integers(0, 256, (1, *shape), dtype=np.uint8))
        else:
            x = levels(seed, (1, *shape))
        source[k] = sha(x)
        return x.to(device)

    state = Signal(feature("state", (3, 8)))
    touch = Signal(feature("touch", (3, 6)))
    action = Signal(feature("action", (2, 8)), times=torch.tensor([-2, -1], device=device))
    rgb = Signal(
        feature("rgb", (2, 64, 64, 3), torch.uint8), times=torch.tensor([-2, 0], device=device)
    )
    wrist = Signal(feature("wrist", (2, 64, 64, 3), torch.uint8), times=rgb.times)
    audio = Signal(feature("audio", (2, 64, 64, 2), torch.uint8), times=rgb.times)
    text = Signal.now(encode_text(["move left"], device=device))
    imu = Signal(feature("imu", (64, 6)))
    pcm = feature("pcm", (16000,))
    commands = feature("plan", (8, 8))
    plans = feature("candidates", (512, 8, 2))
    names = json.loads((streams.DATA / "speech" / "labels.json").read_text())
    tokens = encode_text(names, device=device)
    source["words"] = sha(tokens)
    source["text"] = sha(text.values)
    targets = model.target({"text": Signal.now(tokens)})
    frontend = SpeechFeatures().to(device)
    all_inputs = dict(
        state=state, touch=touch, action=action, rgb=rgb, wrist=wrist, audio=audio, text=text
    )
    camera = {"rgb": Signal.now(rgb.values[:, -1]), "state": Signal.now(state.values[:, -1, :2])}
    query = [("state", 8)]
    targets_all = [
        ("state", 1),
        ("state", 4),
        ("state", 8),
        ("touch", 8),
        ("rgb", 8),
        ("wrist", 8),
        ("audio", 8),
        ("text", 0),
    ]
    imu_query = [("state", 1), ("state", 4), ("state", 8), ("text", 0)]

    def speech():
        clip = Signal.now(frontend(pcm))
        return model({"audio": clip}, [("text", 0)]).latent[:, 0] @ targets.T

    def reuse(n):
        return model.candidates(model.observe(camera), query, plans[:, :n], chunk_size=64)

    def repeated():
        history = {k: Signal(v.values.expand(64, *v.values.shape[1:])) for k, v in camera.items()}
        return model(history, query, plans[0, :64])

    unrelated = [
        Query({"state": imu}, imu_query),
        Query({"audio": Signal.now(frontend(pcm))}, [("text", 0)]),
        Query({"text": text}, [("audio", 0)]),
        Query(
            {"rgb": rgb, "state": state, "touch": touch, "action": action},
            [("touch", 8), ("state", 8)],
            commands,
        ),
        Query({"state": state, "wrist": wrist, "audio": audio}, [("state", 4), ("audio", 8)]),
        Query(camera, query, plans[:, 0]),
    ]
    cases = dict(
        motion=lambda: model({"state": imu}, imu_query),
        speech=speech,
        all=lambda: model(all_inputs, targets_all, commands),
        mixed=lambda: predict_batch(model, unrelated),
        camera=lambda: model(camera, query, plans[:, 0]),
        reuse8=lambda: reuse(8),
        reuse64=lambda: reuse(64),
        reencode64=repeated,
        reuse512=lambda: reuse(512),
    )
    ensure(tuple(cases) == WORK, "Workload list")
    return cases, source


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(call, device):
    synchronize(device)
    start = time.perf_counter_ns()
    answer = call()
    synchronize(device)
    elapsed = time.perf_counter_ns() - start
    return elapsed, answer


def moments(ns):
    x = np.asarray(ns, dtype=float) / 1e6
    ensure(len(x) > 0 and np.isfinite(x).all() and (x > 0).all(), "Invalid times")
    return dict(median=float(np.median(x)), p95=float(np.quantile(x, 0.95)), mean=float(np.mean(x)))


def cost(call, device):
    """Extra live PyTorch allocation, excluding the model and persistent fixtures."""
    if device.type != "cuda":
        return None
    synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    out = call()
    synchronize(device)
    added = torch.cuda.max_memory_allocated(device) - baseline
    del out
    return added


def calls(cases, device, trials=TRIALS, warm=WARMUP):
    refs = {k: flatten(fn()).clone() for k, fn in cases.items()}
    gap = equivalent(refs["reuse64"], refs["reencode64"])
    result = {k: dict(ns=[], sha256=sha(r), max_error=0.0) for k, r in refs.items()}
    rng = np.random.default_rng(86272)
    for i in range(-warm, trials):
        for k in rng.permutation(list(cases)):
            ns, out = timed(cases[k], device)
            if i >= 0:
                row = result[k]
                row["ns"].append(ns)
                row["max_error"] = max(row["max_error"], equivalent(out, refs[k]))
            del out
    for k, v in result.items():
        v.update(added_bytes=cost(cases[k], device), ms=moments(v["ns"]))
    return dict(reuse_error=gap, results=result)


def histories(model, lengths=LENGTHS, chunk=CHUNK, runs=CONTEXT_RUNS):
    device = model.encoder.prior.device
    rows = []
    storage = levels(np.random.default_rng(50154), (1, max(lengths), 6))
    times = torch.arange(1 - max(lengths), 1, dtype=torch.float32)
    for n in lengths:
        x, t = storage[:, -n:], times[-n:]

        def sample(i, j):
            return {"state": Signal(x[:, i:j].to(device), times=t[i:j].to(device))}

        def dense():
            memory = model.observe(sample(0, n))
            return model.predict(memory, [("state", 8), ("text", 0)])

        def stream():
            blocks = (sample(i, i + chunk) for i in range(0, n, chunk))
            memory = model.observe_stream(blocks)
            return model.predict(memory, [("state", 8), ("text", 0)])

        refs = [dense(), stream()]
        gap = equivalent(*refs)
        items = dict(length=n, input=sha(x), max_difference=gap)
        for func, ref in zip((dense, stream), refs, strict=True):
            ns = []
            for _ in range(runs):
                duration, out = timed(func, device)
                equivalent(out, ref)
                ns.append(duration)
                del out
            items[func.__name__] = dict(
                ns=ns, ms=moments(ns), sha256=sha(flatten(ref)), added_bytes=cost(func, device)
            )
        rows.append(items)
        print(
            "history", n, gap, *(items[k]["added_bytes"] for k in ("dense", "stream")), flush=True
        )
    return rows


def hardware(device):
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if platform.system() == "Darwin":
        return subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    return platform.processor() or platform.machine()


@torch.inference_mode()
def measure(path, host, device, out, smoke):
    device = torch.device(device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    name = hardware(device)
    if not smoke:
        ensure(path.stem in MODELS and HARDWARE[host] in name, "Hardware or checkpoint mismatch")
    pack = load_checkpoint(path, device=device)
    model = pack.model
    report = dict(
        host=host,
        hardware=name,
        device=device.type,
        torch=str(torch.__version__),
        numpy=np.__version__,
        cuda=torch.version.cuda,
        threads=torch.get_num_threads(),
        model=path.stem,
        sha256=pack.info["sha256"],
        parameters=pack.info["count"],
        smoke=smoke,
        code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        parameter_bytes=sum(p.numel() * p.element_size() for p in model.parameters()),
        buffers=sum(b.numel() * b.element_size() for b in model.buffers()),
        precision="FP32",
        warm=1 if smoke else WARMUP,
        trials=2 if smoke else TRIALS,
        chunk=CHUNK,
    )
    dest = out / host / (path.stem + ".json")
    ensure(not dest.exists(), "Use a fresh output directory")
    cases, data = inputs(model)
    report["inputs"] = data
    report.update(calls(cases, device, report["trials"], report["warm"]))
    print(
        name,
        path.stem,
        {k: round(r["ms"]["median"], 3) for k, r in report["results"].items()},
        flush=True,
    )
    del cases
    if path.stem == "unified_s0" or smoke:
        report["history"] = histories(
            model, lengths=(64, 513) if smoke else LENGTHS, runs=1 if smoke else CONTEXT_RUNS
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x") as f:
        f.write(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", choices=HARDWARE, required=True)
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--out", type=Path, default=FOLDER)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    ensure(not a.smoke or a.out != FOLDER, "Use a separate smoke output directory")
    for model in a.models:
        measure(
            ROOT / (model + ".pt"), a.host, "cpu" if a.host == "apple" else "cuda", a.out, a.smoke
        )
