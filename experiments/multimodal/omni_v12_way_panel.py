"""Score short visual predictions and goal-conditioned commands on all 25 panels."""

import base64
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from . import omni_v12_sequence_eval as seq
from . import omni_v12_way_eval as policy
from .omni_v12_cache import file_digest, save_json

guide = policy.guide
fits = policy.fitcode.FITS
read = seq.f.read
OUT = seq.OUT.parent / "way_panel"


def encode(x):
    a = x.detach().cpu().contiguous().numpy().astype("<f4")
    assert np.isfinite(a).all()
    return dict(shape=list(a.shape), data=base64.b64encode(a.tobytes()).decode("ascii"))


def evaluate(net, images, previous, mask, real, opts):
    z, b, g = net.encoder(images.flatten(0, 1)).unflatten(0, (-1, 3)).unbind(1)
    commands = []
    why = []
    for k in guide.KINDS:
        act, info = guide.select(net, z, z if k == "self" else g, previous, mask, k)
        commands.append(act)
        if info is not None:
            why.append(info[0])
    # b is used only to score. None of the visual policies have access to it.
    predicted = net.next_state(
        z.repeat_interleave(6, 0), real[opts].flatten(0, 1), previous.repeat_interleave(6, 0)
    )
    err = (predicted.unflatten(0, (-1, 6)) - b[:, None]).square().mean(-1)
    sub = net.waypoint(z, g, previous)
    quality = torch.stack([(x - b).square().mean(-1) for x in (z, (5 * z + g) / 6, sub, g)], -1)
    return torch.stack(commands, 1), torch.stack(why, 1), err, quality, torch.stack((z, b, g), 1)


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.10)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sources = seq.files()
    models = {}
    hashes = {}
    for fit in fits:
        model, digest, _ = policy.load_net(fit)
        models[fit] = model.cuda().eval()
        hashes[str(fit)] = digest
    OUT.mkdir(exist_ok=True, parents=True)
    p = seq.OUT / "plan.json"
    assert read(p)["groups"] == list(sources) and len(sources) == 25
    spec = dict(
        code=file_digest(Path(__file__)),
        policy=file_digest(Path(policy.__file__)),
        guide=file_digest(Path(guide.__file__)),
        source=file_digest(Path(seq.__file__)),
        panels=file_digest(p),
        models=hashes,
        groups=list(sources),
        kinds=guide.KINDS,
        criterion="Hold images and actions fixed across the three shared fits. For each episode supply five past commands and a target image 24 commands ahead. Measure error over the first three commands, compare to repeating the last one, the direct branch and hiding the goal. Also compare inverse six-way accuracy, forecast-based six-way action discrimination and accuracy of the intermediate latent against staying still and linear interpolation. Include every panel and the ten Bridge recording sessions. Do not infer physical task success. Retention required on previously effective recordings and in simulation.",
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
    run()
