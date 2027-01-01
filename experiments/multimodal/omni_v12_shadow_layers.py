"""Can shared visual representations recognize shadow geometry across materials?"""

import time
from pathlib import Path

import torch
from torch.nn import functional as F

from . import omni_v12_shadow_scenes as src
from . import omni_v12_way_eval as method
from .omni_v12_cache import file_digest, save_json

OUT = method.OUT.parent / "shadow_layers"
FITS = method.fitcode.FITS
CONDITIONS = ["fixed", "moving", "uncast"]


def distances(x):
    # Match every gallery item at the same lighting settings.
    # The true template index is never an input to this computation.
    v = x.reshape(5, 17, -1).float()
    obs = v[:, 1:]
    delta = obs - v[:, :1]
    return torch.stack([((q[:1] - q[1:]) ** 2).mean((1, 2)) for q in (obs, delta)], 0)


LEVELS = ["fine28", "coarse14", "readout", "coords", "local", "embedding"]
TRANSFORMS = ["original", "ratio"]


def capture(net, rgb):
    img = rgb.permute(0, 3, 1, 2).float() / 127.5 - 1.0
    a = net.cnn[:3](img)
    local = net.local(a)
    b = net.cnn[3:](a)
    p = net.keypoints(b).flatten(2).float().softmax(-1)
    xy = (p @ net.basis).flatten(1) * 5
    read = net.readout(b).float()
    mix = net.mix(torch.cat([read, xy, local], 1)).float()
    return torch.stack([distances(v) for v in (a, b, read, xy, local, mix)])


def ratio(x):
    # A stopped camera and a reference light. No geometry or material labels.
    v = x.unflatten(0, (5, 17)).float()
    return ((v + 5.0) / (v[:, :1] + 5.0) * 200.0).clamp(0, 255).round().to(torch.uint8).flatten(0, 1)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.14)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    enc = {}
    weights = {}
    for seed in FITS:
        model, h, _ = method.load_net(seed)
        enc["trained_" + str(seed)] = model.encoder.cuda()
        weights[str(seed)] = h
        torch.manual_seed(seed)
        enc["random_" + str(seed)] = (
            method.guide.Guide().eval().encoder.to("cuda", memory_format=torch.channels_last)
        )
    OUT.mkdir(exist_ok=True, parents=True)
    cfg = dict(
        code=file_digest(Path(__file__)),
        geometry=file_digest(Path(src.rays.__file__)),
        source=file_digest(Path(src.__file__)),
        seed=src.S,
        conditions=CONDITIONS,
        heights=src.HEIGHTS,
        groups=src.KINDS,
        n=src.N,
        weights=weights,
        features=list(enc),
        levels=LEVELS,
        transforms=TRANSFORMS,
        guide=file_digest(Path(method.guide.__file__)),
        load=file_digest(Path(method.__file__)),
        torch=str(torch.__version__),
        criterion="Exploratory layer diagnostics on the same 96 scenes in three families. Four gallery images per light condition have the same geometry up to vertical scale. Query has a different random material. Only shadows distinguish heights. All gallery options share noise, appearance and footprint. Primary measure is matched illumination retrieval using squared errors of the change in visual encoding relative to overhead illumination. Compare with a single repeated direction, no cast shadows, raw RGB and untrained encoders. The scorer sees gallery images and corresponding light order but no elevation, heights or object state. Diagnostic only.",
    )
    p = OUT / "plan.json"
    assert not p.exists()
    save_json(p, cfg)
    tic = time.monotonic()
    for family in src.KINDS:
        rows = []
        for i in range(src.N):
            outcomes = {}
            for mode in CONDITIONS:
                target, frames = src.produce(i, mode, family)
                x = torch.from_numpy(frames.reshape(-1, 64, 64, 3)).cuda().permute(0, 3, 1, 2)
                rgb = (
                    F.interpolate(x.float(), (112, 112), mode="bilinear", align_corners=False)
                    .round()
                    .clamp(0, 255)
                    .to(torch.uint8)
                    .permute(0, 2, 3, 1)
                    .contiguous()
                )
                values = torch.stack(
                    [
                        torch.stack([capture(net, pixels) for net in enc.values()])
                        for pixels in (rgb, ratio(rgb))
                    ]
                )
                if i == 0:
                    for j, net in enumerate(enc.values()):
                        torch.testing.assert_close(values[0, j, -1], distances(net(rgb)))
                assert torch.isfinite(values).all()
                outcomes[mode] = dict(rgb=method.f.sha(frames), target=target, errors=values.cpu().tolist())
            rows.append(dict(i=i, out=outcomes))
            if i % 8 == 7:
                print(family, i, round(time.monotonic() - tic, 1), flush=True)
        save_json(
            OUT / (family + ".json"),
            dict(plan=file_digest(p), family=family, rows=rows, seconds=time.monotonic() - tic),
        )


if __name__ == "__main__":
    main()
