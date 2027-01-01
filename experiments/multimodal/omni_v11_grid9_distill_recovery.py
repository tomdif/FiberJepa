"""Single-head ablation for the motion-routed Grid9 recovery experiment.

A frozen v10 policy supplies action distributions on ordinary replay and a frozen
v11 policy on windows with >=2 motion events. Evaluation uses one v11 student.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .omni_v11_grid9_controls import _load_grid9_splits, atomic_pt, build_train_rgb_event_index, sha
from .omni_v11_grid9_imagined_dagger import RelationalGrid9Policy, eval_rel_policy_panel
from .omni_v11_grid9_recovery import PANELS, OrdinaryPolicy, base_model, read_pt, write_report


def window_pools(events):
    ordinary = []
    rich = []
    for key, index in events.items():
        marked = {e for e, _, _ in index["event_starts"]}
        ordinary.extend((key, e, t, 1) for e, t in index["all_starts"] if e not in marked)
        rich.extend((key, e, t, gap) for e, t, gap in index["event_starts"])
    if not ordinary or not rich:
        raise ValueError("Both types of replay windows are required")
    return ordinary, rich


def replay_batch(splits, pools, rng, hist, size):
    if size % 2:
        raise ValueError("Use an even batch size")
    frames = np.empty((size, hist + 1, 72, 72, 3), dtype=np.uint8)
    controls = np.zeros((size, hist - 1, 2), dtype=np.float32)
    for which, pool in enumerate(pools):
        for j, i in enumerate(rng.integers(len(pool), size=size // 2)):
            slot = which * (size // 2) + j
            key, e, t, minimum = pool[i]
            sp = splits[key]
            off = int(sp["ep_off"][e])
            end = off + t
            goal = end + int(rng.integers(minimum, 9))
            if t < hist - 1 or goal >= off + int(sp["ep_len"][e]):
                raise ValueError("Replay window crosses an episode boundary")
            if rng.random() < 0.2:
                frames[slot, :hist] = sp["pixels"][end]
            else:
                frames[slot, :hist] = sp["pixels"][end - hist + 1 : end + 1]
                controls[slot] = sp["action"][end - hist + 1 : end]
            frames[slot, -1] = sp["pixels"][goal]
    return torch.from_numpy(frames), torch.from_numpy(controls)


def distill(ordinary, rel, splits, pools, device, seed, steps=1500, size=96):
    rng = np.random.default_rng(seed + 5501)
    torch.manual_seed(seed + 5501)
    student = copy.deepcopy(rel).eval()
    params = []
    for name, t in student.named_parameters():
        # Only parameters contributing to the discrete policy receive gradients.
        train = name.startswith(("base.sys1_conv.", "base.sys1_cat_head.", "ctx_proj.", "rel_head."))
        t.requires_grad_(train)
        if train:
            params.append(t)
    optim = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=steps, eta_min=5e-6)
    hist = rel.base.hist_len
    temperature = 2.0
    matches = torch.zeros(2, device=device)
    half = size // 2
    for step in range(1, steps + 1):
        frames, act = replay_batch(splits, pools, rng, hist, size)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            patch = rel.base.encoder(frames.flatten(0, 1).to(device)).unflatten(0, (size, hist + 1)).float()
            cur, goal = patch[:, -2], patch[:, -1]
            hc = rel.base.encode_history(patch[:, :hist], act.to(device)).float()
            _, a = ordinary.forward_logits(cur[:half], goal[:half], hc[:half])
            _, b = rel.forward_logits(cur[half:], goal[half:], hc[half:])
            target = torch.cat((a.float(), b.float()))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, prediction = student.forward_logits(cur, goal, hc)
        loss = temperature**2 * F.kl_div(
            F.log_softmax(prediction.float() / temperature, -1),
            F.softmax(target / temperature, -1),
            reduction="batchmean",
        )
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optim.step()
        sched.step()
        matches += (prediction.detach().argmax(-1) == target.argmax(-1)).view(2, half).float().mean(1)
        if step % 500 == 0 or step == steps:
            print(
                seed,
                step,
                "KL",
                float(loss.detach()),
                "teacher agreement",
                (matches / step).tolist(),
                flush=True,
            )
    if not math.isfinite(loss.item()) or any(
        not torch.equal(p, q)
        for p, q in zip(student.parameters(), rel.parameters(), strict=True)
        if not p.requires_grad
    ):
        raise RuntimeError("Failed frozen model or finite loss check")
    return student, dict(
        steps=steps,
        batch_size=size,
        temperature=temperature,
        train_teacher_agreement=(matches / steps).tolist(),
        frozen_exact=True,
        final_kl=loss.item(),
    )


def evaluate(a, s, dev, splits, pools):
    folder = a.models / "grid9_recovery"
    receipt = json.loads((a.out / f"recovery_s{s}.json").read_text())["metadata"]
    src = folder / f"control_s{s}.pt"
    new = a.models / f"fiber_v11_grid9_rel_dagger_s{s}.pt"
    if sha(src) != receipt["ordinary"] or sha(new) != receipt["relational"]:
        raise ValueError(f"Mismatched teacher hashes for {s}")
    dest = folder / f"distilled_s{s}.pt"
    result_path = a.out / f"distilled_s{s}.json"
    meta = dict(teachers=receipt, source_sha256=sha(Path(__file__)), seed=s)
    ck = read_pt(new)
    n = ck["n_slots"]
    if not dest.exists():
        rel = RelationalGrid9Policy(base_model(n))
        rel.load_state_dict(ck["state"])
        ordinary = copy.deepcopy(rel.base)
        ordinary.load_state_dict(ordinary.state_dict() | read_pt(src)["heads"])
        model, info = distill(
            OrdinaryPolicy(ordinary).to(dev).eval(), rel.to(dev).eval(), splits, pools, dev, s
        )
        atomic_pt(dest, dict(metadata=meta, n_slots=n, state=model.state_dict(), train=info))
    student = read_pt(dest)
    if student["metadata"] != meta:
        raise RuntimeError("Incompatible cached student")
    model = RelationalGrid9Policy(base_model(n))
    model.load_state_dict(student["state"])
    model = model.eval().to(dev)
    report = dict(metadata=meta, ckpt_sha256=sha(dest), complete=False, train=student["train"], results={})
    for name, opts in PANELS.items():
        r = eval_rel_policy_panel(model, a.clean, dev, budget=25, **opts)
        report["results"][name] = r
        write_report(result_path, report)
        print(s, name, "mean, L3", r["mean_success_rate"], r["l3_success_rate"], flush=True)
    report["complete"] = True
    write_report(result_path, report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clean", type=Path, default=Path("/root/CleanJepa"))
    p.add_argument("--models", type=Path, default=Path("models/multimodal"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 42, 3072])
    a = p.parse_args()
    lock = (a.out / ".student.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.18, dev.index)
    splits = _load_grid9_splits(a.clean / "data_grid9")
    pools = window_pools(build_train_rgb_event_index(splits))
    print("Training pool sizes", [len(p) for p in pools], flush=True)
    for s in a.seeds:
        evaluate(a, s, dev, splits, pools)
    print("Completed single-head distillation ablation", flush=True)


if __name__ == "__main__":
    main()
