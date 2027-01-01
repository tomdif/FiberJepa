"""Check whether the direct inverse uses the requested image on 25 groups.

Only images three and four, block three and image ten are available to
the policy. A control switches to another recording's final image. The
one-step response test comes after these predictions and uses other
commands from the same recording as distractors.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_chord_direct as method
from . import omni_v12_sequence_eval as reference
from .omni_v12_cache import file_digest, save_json

f = reference.f
OUT = reference.OUT.parent / "chord_transfer"
WIDTH = 24


def run_batch(head, kind, images, other, previous, mask):
    encode = lambda x: head.encoder(torch.from_numpy(x).cuda())
    n = len(images)
    before = encode(images[:, 3].copy())
    now = encode(images[:, 4].copy())
    goal = encode(images[:, 10].copy())
    decoy = encode(other)
    answers = {}
    for available in [1.0, 0.0]:
        valid = now.new_full((n, 1), available)
        for tag, target in [("goal", goal), ("wrong", decoy), ("same", now)]:
            name = tag if available else tag + "_empty"
            answers[name] = head(before, now, target, previous, mask, valid, kind)
        if kind == "chord":
            for k in ("muted", "inverted"):
                answers[k if available else k + "_empty"] = head(before, now, goal, previous, mask, valid, k)
    if kind == "chord":
        answers["route"] = head.path(now, goal, mask)
        answers["decoy_route"] = head.path(now, decoy, mask)
    return answers


def forecast(head, images, u, mask):
    n = len(u)
    zz = head.encoder(torch.from_numpy(images[:, 3:].copy().reshape(-1, 112, 112, 3)).cuda()).reshape(
        n, 8, -1
    )
    current = zz[:, 1:7].flatten(0, 1)
    available = current.new_ones((n * 6, 1))
    _, b, J = head.local(
        zz[:, :6].flatten(0, 1), current, u[:, 3:9].flatten(0, 1), mask.repeat_interleave(6, 0), available
    )
    repeat = lambda x: x.repeat_interleave(6, 0)
    actual = u[:, 4:10]
    all_actions = actual[:, None].expand(-1, 6, -1, -1, -1).reshape(n * 36, 4, 8)
    measure = method.policy.advance(repeat(current), repeat(b), repeat(J), all_actions)
    target = zz[:, 2:8]
    return (measure.view(n, 6, 6, -1) - target[:, :, None]).square().mean(-1)


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.1)
    cv2.setNumThreads(1)
    f.seed(8435)
    models, weights = method.load()
    groups = reference.files()
    parent = reference.OUT / "plan.json"
    assert f.read(parent)["groups"] == list(groups) and f.read(parent)["code"] == file_digest(
        Path(reference.__file__)
    )
    book = dict(
        code=file_digest(Path(__file__)),
        direct=file_digest(Path(method.__file__)),
        policy=file_digest(Path(method.policy.__file__)),
        reader=file_digest(parent),
        fit=file_digest(method.FITS / "plan.json"),
        weights=weights,
        groups=list(groups),
        width=WIDTH,
        criterion="All 25 existing panels. Primary RMSE for command block four conditioned on observed images three and four, final image ten and the previous executed block. Compare visual moments, matched plain, earlier innovation, masked or inverted route, same image, wrong goal cyclically shifted by one episode, repeat last command and hold entire block. Also test without history. Evaluate four path moments against zero and with unrelated goals. The actual moment labels are computed only after the predictions. Report within-episode identification with history as a separate diagnostic. One fit, paired recording confidence intervals, session clusters on BridgeData. Complete all groups before comparison. These are known recording panels, not real-world success.",
    )
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
    if path.exists():
        assert f.read(path) == book
    else:
        save_json(path, book)
    lock = file_digest(path)
    print("sealed", lock, flush=True)
    for group, spec in groups.items():
        dest = OUT / (group + ".json")
        if dest.exists():
            assert f.read(dest)["plan"] == lock
            continue
        tic = time.monotonic()
        x, u, ids, hashes = reference.get(*spec)
        rows = []
        d = u.shape[-1]
        for i in range(0, len(x), WIDTH):
            a = x[i : i + WIDTH]
            n = len(a)
            tensor = np.stack([method.resize(rgb) for rgb in a])
            assert [
                f.sha(np.stack([cv2.resize(y, (224, 224), interpolation=cv2.INTER_LINEAR) for y in rgb]))
                for rgb in a
            ] == hashes[i : i + n]
            other = method.resize(x[(np.arange(i, i + n) + 1) % len(x), 10])
            cmd = torch.from_numpy(u[i : i + n].copy()).to("cuda", dtype=torch.float).clamp(-1, 1)
            cmd = torch.nn.functional.pad(cmd, (0, 8 - d))
            mask = cmd.new_zeros(n, 8)
            mask[:, :d] = 1.0
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                guesses = {k: run_batch(net, k, tensor, other, cmd[:, 3], mask) for k, net in models.items()}
                losses = {k: forecast(net, tensor, cmd, mask) for k, net in models.items()}
            six = cmd.new_full((n,), 6, dtype=torch.int64)
            truth = method.policy.moments(torch.nn.functional.pad(cmd[:, 4:10], (0, 0, 0, 0, 0, 2)), six)
            for r in range(n):
                q = i + r
                rows.append(
                    dict(
                        i=q,
                        id=ids[q],
                        images=hashes[q],
                        wrong=(q + 1) % len(x),
                        previous=cmd[r, 3, :, :d].tolist(),
                        target=cmd[r, 4, :, :d].tolist(),
                        truth=truth[r, :, :d].tolist(),
                        commands={
                            k: {m: g[r, :, :d].tolist() for m, g in pred.items()}
                            for k, pred in guesses.items()
                        },
                        errors={k: e[r].tolist() for k, e in losses.items()},
                    )
                )
        save_json(dest, dict(plan=lock, group=group, rows=rows, seconds=time.monotonic() - tic))
        print(group, len(rows), round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    run()
