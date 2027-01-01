"""Post-hoc matched ablations on the joint planning panel. No new test-set claims."""

import argparse
import fcntl
from pathlib import Path
from types import SimpleNamespace

import torch

from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read, stamp
from .omni_v12_egress import ExitPolicy
from .omni_v12_egress_confirm import FOLDER as ORIGINAL
from .omni_v12_egress_confirm import sources
from .omni_v12_evaluate import restore_start, run_episode, summarize
from .omni_v12_impulse import ROOT
from .omni_v12_orbit_fits import DATA, OUT, SEEDS, check

ARMS = ("no_inverse", "no_contact")
FOLDER = ROOT / "factors"


class Distant(torch.nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core

    def forward(self, x):
        return self.core(x) * 0.0


class NoPrior(ExitPolicy):
    def guess(self, z, hist):
        return super().guess(z, hist) * 0.0


def policy(arm, seed):
    cls = NoPrior if arm == "no_inverse" else ExitPolicy
    m = cls(seed, "both", 7, 192, 4)
    if arm == "no_contact":
        m.impulse.net = Distant(m.impulse.net)
    return m, m.proof


def compare(a):
    import cv2

    from fiber.data import Archive
    from fiber.evaluate import close_env, make_env

    from .omni_v10_clear_lewm_strict import _configure_pair, _import_clear_lewm

    check()
    lock = read(OUT / "weights.json")
    assert lock["protocol"] == file_digest(OUT / "plan.json") and len(lock["fits"]) == 6
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    idx = read(DATA / "index.json")
    parts = _import_clear_lewm(Path("scratch/CLEAR-LeWM"))
    src = Path("scratch/CLEAR-LeWM/manifests/v0.9/pusht/strict-seed0-n100.json")
    assert file_digest(src) == idx["manifest_digests"][src.name]
    ref = parts[1].load_manifest(src)
    db = Archive("pusht", root=Path("/root/jepa-lab/data"))
    mode = parts[2].PROTOCOLS["moderate"]
    folder = FOLDER
    folder.mkdir(exist_ok=True, parents=True)
    guard = (folder / f".{a.kind}_{a.fit}").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        fp = ref["dataset"]["fingerprint"]
        inspect = parts[0].file_sha256 if fp["kind"] == "file-sha256" else parts[0].metadata_fingerprint
        assert inspect(db.path) == fp["value"]

        original = read(ORIGINAL / "plan.json")
        assert original["sources"] == sources() and original["data"] == file_digest(DATA / "index.json")
        path = folder / "plan.json"
        spec = dict(
            original,
            arms=list(ARMS),
            parent=file_digest(ORIGINAL / "plan.json"),
            factor=file_digest(Path(__file__)),
            primary="Exploratory cross goal ablation. Suppress inverse action proposals or learned contact residuals separately.",
        )
        if a.kind == "lock":
            if path.exists():
                assert read(path) == spec
            else:
                save_json(path, spec)
            return
        assert spec == read(path)
        spec = read(path)
        assert spec["sources"] == sources() and spec["data"] == file_digest(DATA / "index.json")
        assert spec["orbit"] == file_digest(OUT / "weights.json") and a.fit in SEEDS
        strict = parts[2].protocol_from_dict(ref["protocol"], strict=True)
        actor, sha = policy(a.kind, a.fit)
        assert all(spec["weights"][str(a.fit)][k] == v for k, v in sha.items())
        dest = folder / f"{a.kind}_s{a.fit}"
        dest.mkdir(exist_ok=True, parents=True)
        totals = {}
        for group in ("cross",):
            env = make_env("pusht")
            try:
                shim = SimpleNamespace(envs=SimpleNamespace(envs=[SimpleNamespace(unwrapped=env)]))
                parts[3]._install_task_success(shim, "pusht", strict if group == "short" else mode)
                scores = []
                for j, row in enumerate(spec["groups"][group]):
                    f = dest / f"{group}_{j:03}.json"
                    key = j + dict(short=0, cross=550000, h75=551000)[group]
                    if f.exists():
                        r = read(f)
                    else:
                        view, goal, identity = restore_start(db, env, row, key, dest, _configure_pair)
                        r = run_episode(view, env, goal, actor, spec["budget"][group], "pusht")
                        r.update(
                            pair=row,
                            identity=identity,
                            seed=key,
                            sha=sha,
                            fit=a.fit,
                            kind=a.kind,
                            plan=file_digest(path),
                            trace=getattr(actor, "trace", []),
                        )
                        save_json(f, r)
                    assert (
                        r["plan"] == file_digest(path)
                        and r["pair"] == row
                        and r["sha"] == sha
                        and r["seed"] == key
                    )
                    scores.append(r)
                totals[group] = summarize(scores)
                print(stamp(), a.kind, a.fit, group, totals[group], flush=True)
            finally:
                close_env(env)
        save_json(dest / "results.json", totals)
    finally:
        db.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["lock", *ARMS], required=True)
    p.add_argument("--fit", type=int, choices=SEEDS)
    compare(p.parse_args())
