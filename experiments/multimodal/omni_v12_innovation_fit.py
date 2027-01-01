"""Train the same masked visual inverse in a conditional command frame."""

import time
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_coherence as covariance
from . import omni_v12_innovation_net as policy
from . import omni_v12_response_fit as reference
from . import omni_v12_scope_cache as registry
from .omni_v12_cache import file_digest, save_json

OUT = registry.OUT.parent / "innovation_fit"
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

load = reference.load
draw = reference.draw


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
        batch = draw(*data, starts, size)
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
    torch.cuda.set_per_process_memory_fraction(0.24)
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
        criterion="Pilot 3000 updates with the same visual kernel and sample schedule as the 3000-step blind control. Learn a history-only action prior by Laplace likelihood. The image network outputs a correction in units of twice the predicted scale. Primary comparison against blind on direct control by command 25 and 50 in all four simulators and on block four action RMSE with prior context in all 25 panels. Diagnose the correction against command history alone, unscaled corrections, repeated last command, absent context and incorrect goals. All variants use the same weights across tasks. No promotion if any regressions.",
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
