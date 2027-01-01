"""Test a goal-only action path estimate with matched training views."""

import time
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_chord_net as policy
from . import omni_v12_coherence as covariance
from . import omni_v12_coverage as coverage
from . import omni_v12_response_fit as reference
from . import omni_v12_scope_cache as registry
from .omni_v12_cache import file_digest, save_json

OUT = registry.OUT.parent / "chord_fit"
read = registry.read
SOURCES = [[t] for t in registry.ORIGINAL] + [
    ["droid1", "droid2"],
    ["fourroom"],
    ["ant"],
    ["libero_rgb", "libero_wrist"],
    ["cria_rgb"],
]
STEPS = 3000
BATCH = 72
SEED = 42

load = coverage.load
draw = coverage.draw


def fit(data, sizes, mode, lock):
    size = torch.tensor(sizes, device="cuda")
    starts = size.cumsum(0) - size
    torch.manual_seed(SEED)
    model = policy.Model().to(device="cuda", memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00045, fused=True, weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=0.00003)
    tic = time.monotonic()
    events = []
    for step in range(1, STEPS + 1):
        batch = draw(*data, starts, size, BATCH)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, parts = policy.loss(model, *batch, len(sizes), mode)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        scheduler.step()
        if step == 1 or step % 250 == 0:
            row = [step, float(loss.detach()), *parts.tolist(), time.monotonic() - tic]
            assert np.isfinite(row).all()
            print(mode, *[round(v, 5) for v in row], flush=True)
            events.append(row)
        if step in (1000, STEPS):
            dest = OUT / f"{mode}_{step}.pt"
            record = dest.with_suffix(".json")
            if record.exists():
                assert read(record)["plan"] == lock and read(record)["sha"] == file_digest(dest)
                continue
            assert not dest.exists()
            state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            temp = dest.with_suffix(".tmp")
            torch.save(dict(plan=lock, seed=SEED, mode=mode, step=step, state=state), temp)
            temp.rename(dest)
            save_json(
                record,
                dict(
                    plan=lock,
                    mode=mode,
                    step=step,
                    sha=file_digest(dest),
                    events=events,
                    params=sum(x.numel() for x in model.parameters()),
                    peak=torch.cuda.max_memory_allocated(),
                ),
            )


def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.33)
    assert (reference.BATCH, reference.SEED, reference.STEPS, reference.SOURCES) == (
        BATCH,
        SEED,
        STEPS,
        SOURCES,
    )
    data, sizes, index = load()
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
    book = dict(
        coverage=file_digest(Path(coverage.__file__)),
        prior=file_digest(Path(policy.prior.__file__)),
        visual=file_digest(Path(policy.visual.__file__)),
        reference=file_digest(Path(reference.__file__)),
        original=file_digest(reference.OUT / "plan.json"),
        code=file_digest(Path(__file__)),
        parent=file_digest(registry.OUT / "plan.json"),
        policy=file_digest(Path(policy.__file__)),
        encoder=file_digest(Path(policy.core.__file__)),
        covariance=file_digest(Path(covariance.__file__)),
        sources=SOURCES,
        groups=sizes,
        inputs=index,
        modes=policy.MODES,
        seed=SEED,
        steps=STEPS,
        batch=BATCH,
        criterion="Test a purely visual low-frequency command estimate over variable horizons. Chord and plain use a paired initialization, training windows, history-only prior, update budget and all nine sources. Plain keeps path estimates and their supervision at zero weight. Use the final 3000 updates for primary success at commands 25 and 50 and recorded RMSE across 25 groups. Contrast with the earlier innovation fit to diagnose time coverage and mask the route at inference to test whether it is necessary. No promotion on losses. Step 1000 is diagnostic only.",
    )
    if path.exists():
        assert read(path) == book
    else:
        save_json(path, book)
    lock = file_digest(path)
    print("sealed", lock, sizes, flush=True)
    for mode in policy.MODES:
        final = OUT / f"{mode}_{STEPS}.json"
        if final.exists():
            assert read(final)["plan"] == lock and read(final)["sha"] == file_digest(final.with_suffix(".pt"))
        else:
            fit(data, sizes, mode, lock)


if __name__ == "__main__":
    run()
