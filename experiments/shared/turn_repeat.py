"""Replan on the public images after the same six reset choices used for fixed actions."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .challenge import digest
from .interval_lock import lock as old
from .interval_test import public
from .transcript import FITS, ROOT, check, emit, read, sha
from .transfer import receipt, setup
from .transfer_lock import lock
from .turn_methods import PUBLIC, make
from .turn_public import config
from .turn_reset import ALTERNATIVES, REPORT, reset

OUT = ROOT / "turn-repeat"


def params(frozen, key, data, j, s, k):
    return dict(
        **config(frozen, key, data, "pusht", s, k),
        reset_seed=ALTERNATIVES[j],
        audit=digest(REPORT),
        reset_code=digest("experiments/shared/turn_reset.py"),
    )


def verify(db, records):
    from .horizon import BATCH, pool, validate

    with pool("pusht") as envs:
        for i, (c, r) in enumerate(zip(db.cases, records, strict=True)):
            check(
                r["row"] == db.rows[i] and all(r[t] == c[t] for t in ("episode", "start")), "Task"
            )
            env = envs[i % BATCH]
            db.configure(env, int(r["row"]), 75, 42 + i)
            for j, u in enumerate(validate(r, 90, 2), 1):
                _, _, done, stop, _ = env.step(u.astype(float))
                check(not stop and done == (j == r["first_hit"]), "First hit")


@torch.inference_mode()
def run(seeds, dest, verify_only):
    from fiber.evaluate import save_result

    from .horizon import Images

    setup()
    frozen, key = old(True)
    data, _ = lock()
    audit = read(REPORT)

    class Cases(Images):
        def configure(self, env, row, d, seed):
            i, m = divmod(row, self.offset + 1)
            check(m == 0 and self.offset == d and seed == 42 + i, "Identity")
            reset(env, self.cases[i], self.prior, i)
            r = audit["poses"][i]["alternatives"][self.variant]
            check(
                sha(env._get_obs().tobytes()) == r["state"]
                and sha(env.render().tobytes()) == r["image"],
                "Start",
            )

    db = Cases("pusht")
    for s in seeds:
        for k in PUBLIC:
            for j, prior in enumerate(ALTERNATIVES):
                db.variant, db.prior = j, prior
                cfg = params(frozen, key, data, j, s, k)
                path = dest / str(j) / str(s) / (k + ".json")
                proof = path.with_suffix(".verified.json")
                if not path.exists():
                    check(not verify_only and not proof.exists(), "Missing file")
                    actor = make(k, s, "cuda")
                    check(actor.meta == cfg["policy"], "Clock")
                    records = public(actor, db, cfg)
                    check(not path.exists(), "Duplicate")
                    save_result(path, dict(config=cfg, records=records))
                    del actor
                obj = read(path)
                check(obj["config"] == cfg, "Settings")
                verify(db, obj["records"])
                emit(
                    proof,
                    receipt(path, key, obj["records"]),
                    not verify_only and not proof.exists(),
                )
                print("Replayed", s, k, j, len(obj["records"]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds", type=int, choices=FITS, nargs="+", default=FITS)
    cli.add_argument("--verify-only", action="store_true")
    cli.add_argument("--dest", type=Path, default=OUT)
    run(**vars(cli.parse_args()))
