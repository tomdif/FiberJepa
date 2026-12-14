"""Run the same frozen compass on independent door trials and 16-way choices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, encode_text, load_checkpoint

from . import compass, interchange, parity_eval, turn_eval
from . import transfer_world as world
from .download import digest
from .robot_data import ensure, store
from .train import setup
from .transfer_world import ROOT

LOCK = Path("benchmarks/multimodal/frozen/compass_transfer.json")
KINDS = ("speech", "text", "program")
RULES = ("arc", "fixed", "rounded", "physical", "lookup", "none")
DOOR = (*parity_eval.RULES, "none", "target_audio", "target_text", "physical")


def verify(write=False):
    parity_eval.verify()
    with (
        np.load(ROOT / "doors.npz", allow_pickle=False) as w,
        np.load(ROOT / "circle.npz", allow_pickle=False) as c,
    ):
        world.check(w, c)
    meta = dict(
        parent=digest(parity_eval.LOCK),
        code=digest(Path(__file__)),
        world=digest(world.__file__),
        inputs={key: digest(ROOT / (key + ".npz")) for key in ("doors", "circle")},
    )
    if write:
        ensure(not LOCK.exists() and not (ROOT / "out").exists(), "Evaluation already started")
        LOCK.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    ensure(json.loads(LOCK.read_text()) == meta, "Study or inputs changed")


def clips(ds):
    old = turn_eval.turn_world.COUNT
    labels = np.broadcast_to(np.arange(4), (old + world.COUNT, 4))
    ids, subjects = turn_eval.speech_control.clips(ds, labels, turn_eval.turn_world.SPEECH_SEED)
    with np.load(turn_eval.ROOT / "out" / (compass.NAMES[0] + ".npz"), allow_pickle=False) as f:
        np.testing.assert_array_equal(ids[:old], f["rows"])
    ensure(len(np.unique(ids)) == ids.size, "Reused direction recording")
    row = ids[old:]
    target = ds.classes[ds.data["label"].long()].cpu().numpy()[row]
    np.testing.assert_array_equal(
        target, np.broadcast_to([ds.labels.index(k) for k in compass.WORDS], row.shape)
    )
    _, anon = np.unique(subjects[old:], return_inverse=True)
    return row, anon.reshape(row.shape).astype(np.int32)


def rotate(v, directions):
    """For row vectors [B,2] return a copy for each angle, [B,T,2]."""
    x, y = v[:, 0:1], v[:, 1:2]
    a, b = directions.T
    return torch.stack((x * a - y * b, x * b + y * a), -1)


def interpolate(c, h, directions, flip=True):
    z = c.encode(h)
    d = rotate(z[:, :2], directions)
    parity = z[:, None, 2:3].expand(-1, len(directions), -1)
    if flip:
        factor = directions[:, 0] ** 2 - directions[:, 1] ** 2
        parity = parity * factor[None, :, None]
    changed = torch.cat((d, parity), -1)
    return h[:, None] + (changed - z[:, None]) @ c.frame.T


def read(net, scene, program):
    q = []

    def remember(module, inputs, out):
        q.append(out[:, 0])

    handle = net.finish.register_forward_hook(remember)
    try:
        result = net.predict(scene, [("state", 8)], plan=program)
    finally:
        handle.remove()
    _, coeff = net.action(
        program,
        torch.tensor([8], device=program.device),
        None,
        None,
        aggregate_only=False,
        check=True,
    )
    return q[0], result.values[:, 0, :2], coeff


def decode(model, scene, states, current, coeff):
    y = model.numeric(states).float()
    if model.response is not None:
        c = None if coeff is None else coeff.expand(-1, states.shape[1], -1)
        y = y + model.response(states, scene.trace, c)
    ensure(model.refiner is None, "Unexpected correction")
    return (current[:, None] + y[..., :2]) - current[:, None]


def circle_query(pack, scene, current, input_pair, c, centers, coeff=None):
    h, absolute = input_pair
    m = pack.model
    d = h.device
    directions = torch.tensor(world.headings(), device=d)
    nearest = ((torch.arange(len(directions), device=d) + 2) // 4 * 4) % len(directions)
    edited = [
        interpolate(c, h, directions),
        interpolate(c, h, directions, False),
        interpolate(c, h, directions[nearest]),
    ]
    values = decode(m, scene, torch.cat(edited, 1), current, coeff)
    observed = absolute - current
    torch.testing.assert_close(values[:, 0], observed, atol=6.0e-6, rtol=1.0e-5)
    std = current.new_tensor(pack.calibration["tworoom"].stats["state"][1][:2])
    physical = rotate(observed * std, directions) / std
    # A closed-vocabulary comparison with named centers. No code lookup in interpolate().
    k = (c.encode(h)[:, None] - c.encode(centers)[None]).square().sum(-1).argmin(-1)
    guessed = rotate(directions[torch.tensor(world.INDEX, device=d)[k]], directions) / std
    unchanged = observed[:, None].expand_as(physical)
    return torch.stack((*values.chunk(3, dim=1), physical, guessed, unchanged), dim=2)


@torch.inference_mode()
def collect(pack, ds, ids, w, sl, axis, factors, centers, door):
    m = pack.model
    d = ds.device
    state = pack.calibration["tworoom"].normalize("state", torch.tensor(w["state"][sl], device=d))
    rgb = torch.tensor(w["images"][sl], device=d)
    plan = torch.tensor(w["plan"][sl], device=d)
    if door:
        rgb = rgb.flatten(0, 1)
        state = state.repeat_interleave(2, 0)
        plan = plan.repeat_interleave(2, 0)
    n = len(state)
    env = m.observe({"rgb": Signal.now(rgb), "state": Signal.now(state)})
    program = m.candidates(env, [("state", 8)], plan).values[:, :, 0, :2] - state[:, None]
    views = rgb.repeat_interleave(4, 0)
    current = state.repeat_interleave(4, 0)
    scene = m.observe({"state": Signal.now(current), "rgb": Signal.now(views)})
    audio = ds.data["audio"][torch.as_tensor(ids[sl], device=d)].flatten(0, 1)
    cue = (
        m.predict(m.observe({"audio": Signal.now(audio)}), [("text", 0)])
        .latent[:, 0]
        .reshape(-1, 4, m.config.latent)
    )
    if door:
        cue = cue.repeat_interleave(2, 0)
    word = m.target({"text": Signal.now(encode_text(compass.WORDS, device=d))})
    h, v = interchange.predictions(m, scene, cue.flatten(0, 1))
    t, y = interchange.predictions(m, scene, word.repeat(n, 1))
    c = axis["cycle"]
    result = {}
    if door:
        blocks = []
        for step, order in zip(turn_eval.STEPS, turn_eval.ORDER, strict=True):
            ix = torch.tensor(order, device=d)

            def target(q):
                return q.reshape(n, 4, -1).index_select(1, ix).flatten(0, 1)

            hs = parity_eval.transform(h, target(t), step, axis, factors)
            effects = interchange.decode(m, scene, hs, current)
            controls = torch.stack(
                (
                    v - current,
                    target(v) - current,
                    target(y) - current,
                    turn_eval.rotate2(v - current, step),
                ),
                1,
            )
            blocks.append(torch.cat((effects, controls), 1).reshape(n, 4, len(DOOR), 2))
        result["door"] = torch.stack(blocks, 1)
        result["paths"] = program
        result["door_code"] = c.encode(torch.stack((h, t), 1)).view(n, 4, 2, 3)
    else:
        # A fixed original straight command in each cardinal direction. Never pass its rotated counterpart.
        straight = torch.as_tensor(world.room.AXES, device=d).repeat(n, 1)
        source = straight[:, None].expand(-1, 8, -1)
        u, endpoint, coeff = read(m, scene, source)
        outputs = [
            circle_query(pack, scene, current, q, c, centers, coef)
            for q, coef in (((h, v), None), ((t, y), None), ((u, endpoint), coeff))
        ]
        result["ring"] = torch.stack(outputs, 1).reshape(n, 4, len(KINDS), 16, len(RULES), 2)
        result["candidates"] = program
        result["ring_code"] = c.encode(torch.stack((h, t, u), 1)).reshape(n, 4, 3, 3)
    return {k: v.cpu().numpy() for k, v in result.items()}


def test_model(name, ds, ids, speakers, w, ring):
    d = ds.device
    m = load_checkpoint(Path("models/multimodal") / (name + ".pt"), device=d)
    basis, maps = parity_eval.load_frames(name, d)
    with np.load(parity_eval.ROOT / "axes" / (name + ".npz"), allow_pickle=False) as f:
        centers = torch.tensor(f["centers"], device=d, dtype=torch.float32)
    batches = []
    for i in range(0, len(ids), 16):
        sl = slice(i, i + 16)
        row = collect(m, ds, ids, w, sl, basis, maps, centers, True)
        row.update(collect(m, ds, ids, ring, sl, basis, maps, centers, False))
        batches.append(row)
    result = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
    path = ROOT / "out" / (name + ".npz")
    store(
        path,
        rows=ids,
        speaker=speakers,
        scale=np.array(m.calibration["tworoom"].stats["state"][1]),
        **result,
    )
    info = dict(
        model=m.info["sha256"],
        data=ds.sha256,
        file=digest(path),
        lock=digest(LOCK),
        conditions=RULES,
        doors=DOOR,
        kinds=KINDS,
        torch=str(torch.__version__),
    )
    path.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    print(name, info["file"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--eval", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    verify(a.write)
    if a.eval:
        device = torch.device(a.device)
        setup(device, 0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        ds = turn_eval.streams.load("speech", "dev", device=device, stats={})
        ids, speakers = clips(ds)
        with (
            np.load(ROOT / "doors.npz", allow_pickle=False) as w,
            np.load(ROOT / "circle.npz", allow_pickle=False) as r,
        ):
            doors, ring = dict(w), dict(r)
        for model in compass.NAMES:
            test_model(model, ds, ids, speakers, doors, ring)
