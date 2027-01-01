"""Joint energy and distance-only training on identical frozen inputs."""

import copy
import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_energy as model
from . import omni_v12_paired_direct as source
from .omni_v12_cache import file_digest, save_json

replay = source.fit.parent
OUT = replay.OUT.parent / "energy_fit"
read = replay.read
SEED = 42
INIT = 932854
STEPS = 2000


def hash_state(module):
    h = hashlib.sha256()
    for k, v in module.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.23)
    source.configure(SEED)
    teachers, hashes = source.load()
    net = teachers["chord"]
    frozen = hash_state(net)
    assert not any(p.requires_grad for p in net.parameters())
    data, sizes, index = replay.replay()
    book = read(replay.OUT / "plan.json")
    assert book["inputs"] == index and book["groups"] == sizes
    torch.manual_seed(INIT)
    first = model.Head()
    initial = hash_state(first)
    heads = {k: copy.deepcopy(first).cuda() for k in model.MODES}
    assert all(hash_state(v) == initial for v in heads.values())
    params = sum(p.numel() for p in first.parameters())
    OUT.mkdir(exist_ok=True, parents=True)
    plan = OUT / "plan.json"
    spec = dict(
        code=file_digest(Path(__file__)),
        model=file_digest(Path(model.__file__)),
        paired=file_digest(Path(source.__file__)),
        loader=file_digest(Path(replay.__file__)),
        joint=file_digest(Path(source.policy.__file__)),
        inputs=file_digest(replay.OUT / "plan.json"),
        parent=file_digest(source.FITS / "plan.json"),
        seed=SEED,
        teacher=hashes["chord"],
        frozen=frozen,
        initial=initial,
        init=INIT,
        updates=STEPS,
        params=params,
        sources=replay.SOURCES,
        sizes=sizes,
        batch=replay.BATCH,
        modes=model.MODES,
        atoms=model.N,
        criterion="Frozen Chord trained across nine sources. Train two heads from identical initialization on identical input tensors for 2000 updates. Each predicts eight candidate command paths around the unmodified actor using the same scale. Minimize mean distance alone or energy score with RMS displacement over all active components. No extra replay interactions. Check energy score on 25 recorded groups, including decoy goals and missing history. Compare unchanged Chord, mean of the distance control, mean, medoid and highest density member of energy fit. Check native control by 50 and 25 without omitting any methods. No capability losses allowed. Single-seed exploratory fit.",
    )
    if plan.exists():
        assert read(plan) == spec
    else:
        save_json(plan, spec)
    h = file_digest(plan)
    print("sealed", h, params, flush=True)
    if (OUT / "fit.json").exists():
        z = read(OUT / "fit.json")
        assert z["plan"] == h and z["sha"] == file_digest(OUT / "heads.pt")
        return
    size = torch.tensor(sizes, device="cuda")
    starts = size.cumsum(0) - size
    optim = {
        k: torch.optim.AdamW(v.parameters(), lr=0.0004, weight_decay=0.02, fused=True)
        for k, v in heads.items()
    }
    sched = {
        k: torch.optim.lr_scheduler.CosineAnnealingLR(v, STEPS, eta_min=0.000025) for k, v in optim.items()
    }
    trace = []
    states = []
    tic = time.monotonic()
    for step in range(1, STEPS + 1):
        obs, previous, future, mask, visible, horizon = replay.draw(*data, starts, size)
        n = len(obs)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x = obs[:, [0, 1, 3]].flatten(0, 1)
            before, now, goal = net.encoder(x).float().reshape(n, 3, model.D).unbind(1)
            features = model.features(net, before, now, goal, previous, mask, visible)
        record = []
        for k, head in heads.items():
            opt = optim[k]
            opt.zero_grad(set_to_none=True)
            # Compute scores and head in float32, including pairwise norms.
            u = head(*features)
            fit, spread = model.parts(u, future[:, 0], mask)
            score = fit - spread
            loss = (score if k == "energy" else fit).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            sched[k].step()
            if step == 1 or step % 250 == 0:
                record.extend([float(y.detach().mean()) for y in (fit, spread, score)])
        if record:
            row = [step, *record, time.monotonic() - tic]
            assert np.isfinite(row).all()
            trace.append(row)
            states.append(hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest())
            print("step", step, *[round(v, 5) for v in row[1:]], flush=True)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - tic
    assert hash_state(net) == frozen
    dest = OUT / "heads.pt"
    tmp = dest.with_suffix(".part.pt")
    assert not dest.exists()
    torch.save(dict(plan=h, seed=SEED, state={k: head.cpu().state_dict() for k, head in heads.items()}), tmp)
    tmp.rename(dest)
    save_json(
        OUT / "fit.json",
        dict(
            plan=h,
            sha=file_digest(dest),
            states=states,
            frozen=frozen,
            trace=trace,
            seconds=elapsed,
            peak=torch.cuda.max_memory_allocated(),
        ),
    )
    print("verified", round(elapsed, 1), flush=True)


if __name__ == "__main__":
    run()
