"""Exercise the locked, shared v6 recovery logic between real recordings."""

import argparse
import importlib.util
from pathlib import Path

import torch

from fiberjepa import omni_v6

from . import omni_v12_custody as frozen
from . import omni_v12_foundation_eval as f
from . import omni_v12_media as media
from . import omni_v12_retain as old
from . import omni_v12_tempo as method
from .omni_v12_cache import file_digest, save_json


def canonical():
    source = f.BASE / "experiments/multimodal/omni_v6_eval_and_unify.py"
    assert file_digest(source) == "2c89d35e043bd30dce9ef4d07818edcbd4df2729ff9890b95d356099806be5f6"
    spec = importlib.util.spec_from_file_location("experiments.multimodal.v6_canonical", source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def measure(model):
    labels = Path("scratch/joint/libero/labels.json")
    videos = {k: media.video(model, media.CACHE / "vjepa2" / f"{k}.npz") for k in media.VI}
    lib = media.text(model, f.read(labels))
    directions = media.text(model, media.WORDS)
    pairs = {
        k: media.goals(
            model, media.CACHE / "lang_patches" / f"{k}.npz", directions if k == "tworoom_test" else lib
        )
        for k in media.LANG
    }
    return dict(video=videos, language=pairs)


@torch.inference_mode()
def test(mode):
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.225)
    f.seed(45216)
    method.release = canonical()
    folder = f.OUT.parent / "retention/tempo"
    folder.mkdir(exist_ok=True, parents=True)
    dst = folder / (mode + ".json")
    assert not dst.exists()
    bundle = omni_v6.load(f.MODEL, sha256=f.WEIGHT, device="cuda", attach_ssl=True)
    model = bundle.model
    model._ssl.load_vision()
    if mode != "contact":
        model._ssl.load_text()
    model.eval().requires_grad_(False)

    def check():
        f.seed(22546)
        if mode == "sensor":
            return old.measure_sensors(model, bundle.info["meta"])
        if mode == "contact":
            return old.measure_contact(model)
        return measure(model)

    before = frozen.checksum(model.state_dict())
    a = check()
    print("scored first pass", mode, flush=True)
    events = {}
    for task in f.TASKS:
        bank = f.Packed(task, "joint")
        planner = method.Reactive(model, "split")
        _, x, g = bank.select(0, "standard")
        for j in range(10):
            torch.manual_seed(156812 + j)
            planner.plan(x, g, bank.axes)
        events[task] = planner.events
        assert [e["step"] for e in planner.events] == [28, 32, 36]
        print(task, [e["choice"] for e in planner.events], flush=True)
    b = check()
    after = frozen.checksum(model.state_dict())
    sources = {
        k: file_digest(Path(v.__file__))
        for k, v in dict(
            tempo=method, release=method.release, media=media, retain=old, foundation_eval=f, custody=frozen
        ).items()
    }
    save_json(
        dst,
        dict(
            code=file_digest(Path(__file__)),
            sources=sources,
            model=f.WEIGHT,
            mode=mode,
            initial=before,
            final=after,
            before=a,
            after=b,
            events=events,
        ),
    )
    assert any(e["choice"] for row in events.values() for e in row)
    assert a == b and before == after
    print("Identical", mode, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["sensor", "contact", "media"], required=True)
    test(p.parse_args().mode)
