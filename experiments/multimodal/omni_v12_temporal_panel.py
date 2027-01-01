"""Score short visual predictions and goal-conditioned commands on all 25 panels."""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from . import omni_v12_sequence_eval as seq
from . import omni_v12_temporal_eval as policy
from .omni_v12_cache import file_digest, save_json
from .omni_v12_way_panel import encode, evaluate

guide = policy.guide
fits = policy.fitcode.FITS
read = seq.f.read
OUT = seq.OUT.parent / "temporal_panel"


@torch.inference_mode()
def run(mode):
    OUT = seq.OUT.parent / "temporal_panel" / mode
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.10)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sources = seq.files()
    models = {}
    hashes = {}
    for fit in fits:
        model, digest, _ = policy.load_net(fit, mode)
        models[fit] = model.cuda().eval()
        hashes[str(fit)] = digest
    OUT.mkdir(exist_ok=True, parents=True)
    p = seq.OUT / "plan.json"
    assert read(p)["groups"] == list(sources) and len(sources) == 25
    spec = dict(
        code=file_digest(Path(__file__)),
        policy=file_digest(Path(policy.__file__)),
        mode=mode,
        parent=file_digest(Path(policy.way.__file__)),
        scores=file_digest(Path(__file__).with_name("omni_v12_way_panel.py")),
        guide=file_digest(Path(guide.__file__)),
        source=file_digest(Path(seq.__file__)),
        panels=file_digest(p),
        models=hashes,
        groups=list(sources),
        kinds=guide.KINDS,
        criterion="Direct versus the matching previously fitted direct policy is primary. Hold images and actions fixed across the three shared fits. For each episode supply five past commands and a target image 24 commands ahead. Measure error over the first three commands, compare to repeating the last one, the direct branch and hiding the goal. Also compare inverse six-way accuracy, forecast-based six-way action discrimination and accuracy of the intermediate latent against staying still and linear interpolation. Include every panel and the ten Bridge recording sessions. Do not infer physical task success. Retention required on previously effective recordings and in simulation.",
    )
    dest = OUT / "plan.json"
    if not dest.exists():
        save_json(dest, spec)
    assert read(dest) == dict(spec, kinds=list(guide.KINDS))
    lock = file_digest(dest)
    for name, info in sources.items():
        dst = OUT / (name + ".json")
        if dst.exists():
            assert read(dst)["plan"] == lock
            continue
        x, u, ids, hashes = seq.get(*info)
        path = seq.OUT / (name + ".json")
        ref = read(path)
        n = len(ids)
        opts = seq.options(n)
        assert [r["choices"] for r in ref["rows"]] == opts.tolist()
        assert [(r["id"], r["images"]) for r in ref["rows"]] == list(zip(ids, hashes, strict=True))
        assert ref["plan"] == spec["panels"]
        raw = torch.tensor(u, device="cuda").float().flatten(1, 2)
        d = raw.shape[-1]
        commands = F.pad(raw.clamp(-1, 1), (0, 8 - d))
        mask = commands.new_zeros(n, 1, 8)
        mask[:, :, :d] = 1
        past = commands[:, 11:16].contiguous()
        real = commands[:, 16:20].contiguous()
        rgb = np.stack(
            [[cv2.resize(a, (112, 112), interpolation=cv2.INTER_AREA) for a in row[[4, 5, 10]]] for row in x]
        )
        pixels = torch.tensor(rgb, device="cuda")
        menu = torch.tensor(opts, device="cuda")
        res = []
        for fit, net in models.items():
            result = evaluate(net, pixels, past, mask, real, menu)
            res.append([encode(q) for q in result])
        save_json(
            dst,
            dict(
                name=name,
                plan=lock,
                ref=file_digest(path),
                n=n,
                axes=d,
                ids=ids,
                pixels=seq.f.sha(rgb),
                raw=encode(raw[:, 11:20]),
                outputs=res,
            ),
        )
        print(name, n, d, flush=True)


if __name__ == "__main__":
    for mode in policy.training.MODES:
        run(mode)
