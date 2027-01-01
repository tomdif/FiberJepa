"""Can an inverse prediction disambiguate a forward JEPA trajectory?

Archive estimates from both endpoint orders at a 16-command separation,
and from a past endpoint as far away in time. No action history enters
the inverse estimate. Compare exact candidate sets with the forward study.
"""

import base64
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_paired_direct as actor
from . import omni_v12_sequence_eval as seq
from .omni_v12_cache import file_digest, save_json

OUT = seq.OUT.parent / "path_match"
SEEDS = [42, 3072, 3073]
read = seq.f.read
WIDTH = 24


def load():
    models = {}
    weights = {}
    for seed in SEEDS:
        actor.configure(seed)
        m, h = actor.load()
        for name, net in m.items():
            key = f"{name}_{seed}"
            models[key] = net
            weights[key] = h[name]
    assert len(models) == 9
    return models, weights


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.14)
    cv2.setNumThreads(1)
    models, weights = load()
    groups = seq.files()
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
    spec = dict(
        code=file_digest(Path(__file__)),
        actor=file_digest(Path(actor.__file__)),
        encoder=file_digest(Path(actor.policy.__file__)),
        parent=file_digest(seq.OUT / "plan.json"),
        reader=file_digest(Path(seq.__file__)),
        seeds=SEEDS,
        weights=weights,
        groups=list(groups),
        width=WIDTH,
        modes=["forward", "backward", "stationary", "past"],
        criterion="Same six 16-command alternatives per query and same 25 panels as forward sequence recognition. Visual endpoints only, no previous command. Primary inverse score is squared error of the four action cosine moments in their trained convention from the unmodified Chord models. Compare to the past target, no motion and zero coefficients. A bidirectional estimate averages with the reversed prediction with signs (-,+,-,+), testing the hypothesis of reversible commands. Also evaluate an equal within-bank standardized cost sum with the original forward JEPA. Test the paired replay and branch-trained models without choosing among seeds. Evaluate all panels before drawing conclusions. Recorded recognition only.",
    )
    if path.exists():
        assert read(path) == spec
    else:
        save_json(path, spec)
    lk = file_digest(path)
    for name, info in groups.items():
        dest = OUT / (name + ".json")
        if dest.exists():
            assert read(dest)["plan"] == lk
            continue
        tic = time.monotonic()
        x, u, ids, hashes = seq.get(*info)
        source = seq.OUT / (name + ".json")
        prev = read(source)
        assert prev["plan"] == spec["parent"] and prev["group"] == name
        assert [r["id"] for r in prev["rows"]] == ids and [r["images"] for r in prev["rows"]] == hashes
        assert [r["choices"] for r in prev["rows"]] == seq.options(len(x)).tolist()
        d = u.shape[-1]
        answers = []
        for i in range(0, len(x), WIDTH):
            batch = x[i : i + WIDTH]
            assert [
                seq.f.sha(np.stack([cv2.resize(y, (224, 224), interpolation=cv2.INTER_LINEAR) for y in rgb]))
                for rgb in batch
            ] == hashes[i : i + len(batch)]
            selected = np.stack([actor.source.resize(rgb[[0, 4, 8]]) for rgb in batch])
            images = torch.from_numpy(selected.reshape(-1, 112, 112, 3)).cuda()
            mask = torch.zeros(len(batch), 8, device=images.device)
            mask[:, :d] = 1
            bank = []
            for net in models.values():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    before, now, after = net.encoder(images).float().reshape(len(batch), 3, -1).unbind(1)
                    p = torch.stack(
                        [
                            net.path(a, b, mask)
                            for a, b in [(now, after), (after, now), (now, now), (now, before)]
                        ],
                        1,
                    )
                assert not p[:, :, :, d:].count_nonzero()
                bank.append(p[..., :d])
            answers.append(torch.stack(bank, 1).cpu())
        a = torch.cat(answers).numpy().astype("<f4")
        assert np.isfinite(a).all() and abs(a).max() <= 1.0 and a.shape == (len(x), 9, 4, 4, d)
        save_json(
            dest,
            dict(
                plan=lk,
                name=name,
                ref=file_digest(source),
                shape=a.shape,
                cmd=u[:, 4:8].tolist(),
                pred=base64.b64encode(a.tobytes()).decode("ascii"),
                seconds=time.monotonic() - tic,
            ),
        )
        print(name, len(x), round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    run()
