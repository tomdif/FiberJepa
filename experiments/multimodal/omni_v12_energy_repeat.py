"""Independently fit the same pair of heads to two other frozen joint fits."""

import argparse
from pathlib import Path

from . import omni_v12_energy_fit as fit
from . import omni_v12_energy_policy as actor
from .omni_v12_cache import file_digest, save_json

SEEDS = {42: 932854, 3072: 932855, 3073: 932856}
OUT = fit.OUT.parent / "energy_repeat"
FIRST = fit.OUT


def configure(seed):
    assert seed in SEEDS
    fit.SEED = actor.SEED = seed
    fit.INIT = SEEDS[seed]
    fit.OUT = actor.FITS = FIRST if seed == 42 else OUT / str(seed)
    return fit.OUT


def load(seed):
    folder = configure(seed)
    p = fit.read(folder / "plan.json")
    assert p["init"] == SEEDS[seed] and p["parent"] == file_digest(
        fit.source.fit.OUT / str(seed) / "plan.json"
    )
    return actor.load()


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=[3072, 3073], required=True)
    seed = parser.parse_args().seed
    spec = dict(
        launcher=file_digest(Path(__file__)),
        original=file_digest(FIRST / "plan.json"),
        seeds=SEEDS,
        fit=file_digest(Path(fit.__file__)),
        policy=file_digest(Path(actor.__file__)),
        criterion="Reuse the 42 pilot and fit 3072 and 3073 separately on the matched replay with identical schedules. Test each frozen actor and the projected distribution on the disjoint three-camera panel, LIBERO and CRIA, preserving all deterministic commands. No seed selection. Prespecified robust alternative splits mass equally between the original point and the projected distribution. Compare to identical point weighting with the frozen history prior as a scale reference.",
    )
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
    if path.exists():
        assert fit.read(path) == {**spec, "seeds": {str(k): v for k, v in SEEDS.items()}}
    else:
        save_json(path, spec)
    configure(seed)
    fit.run()
    print("tested", seed, load(seed)[1], flush=True)


if __name__ == "__main__":
    run()
