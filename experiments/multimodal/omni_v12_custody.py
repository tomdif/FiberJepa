"""State and functional non-interference checks. Synthetic tensors test
determinism, not downstream quality. Frozen v6 inference only.
"""

import hashlib
from pathlib import Path

import torch

from fiberjepa import omni_v6

from . import omni_v12_continuation as continuation
from . import omni_v12_foundation_eval as base
from .omni_v12_cache import file_digest, save_json

V5 = "5da9438335c3d31518bc696b1b8150cc271161b002416af885827b1bc2663e95"


def checksum(tensors):
    h = hashlib.sha256()
    for k, v in sorted(tensors.items()):
        h.update(str((k, tuple(v.shape), str(v.dtype))).encode())
        h.update(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return dict(sha=h.hexdigest(), tensors=len(tensors), elements=sum(v.numel() for v in tensors.values()))


def inherit():
    path = Path("models/multimodal/fiber_v5_omni.pt")
    assert file_digest(path) == V5 and file_digest(base.MODEL) == base.WEIGHT
    old = torch.load(path, map_location="cpu", weights_only=True)
    new = torch.load(base.MODEL, map_location="cpu", weights_only=True)
    out = {}
    for k in ["model", "spectrum_state", "horizon_state", "v3_state", "omni5_state"]:
        a = checksum(old[k])
        b = checksum(new[k])
        assert a == b
        out[k] = a
    return out


def inputs(model):
    gen = torch.Generator(device="cpu").manual_seed(482773)

    def x(*shape):
        return torch.randn(2, *shape, generator=gen).cuda()

    def feat(p):
        return x(*p.shape[-2:])

    def ones(k):
        return torch.ones((2, k), device="cuda")

    a = model.omni5
    g = a.grounding
    b = model.omni6

    def layer(k, p):
        return x(k.numel(), p.size(-1))

    speech = g.encode_audio_feats(layer(g.aud_layer_logits, g.aud_pos), feat(g.aud_pos), feat(g.aud_pos))
    text = g.encode_text_feats(layer(g.txt_layer_logits, g.txt_pos), feat(g.txt_pos))
    image = g.encode_vision_feats(layer(g.vis_cls_logits, g.vis_pos), feat(g.vis_pos))
    sensor = a.sensor(x(48, 6))
    p = x(256, 256)
    lang = b.lang_goal.predict_goal(p, speech[0])
    tactile = b.tactile(x(8, 6), ones(6), x(8, 6), ones(6), x(8, 8), ones(8), x(8, 8))
    v = b.video
    key, z = v.encode_video(x(32, v.cfg.vjepa2_dim))
    hist = x(v.cfg.block_steps, v.cfg.action_channels)
    future = v.step_video_twin(z, hist, ones(v.cfg.action_channels), x(7), ones(7))
    blocks = dict(
        speech=speech,
        text=text,
        image=image,
        sensor=[sensor],
        language_goal=[lang],
        tactile=list(tactile.values()),
        video=[key, z, *future],
    )
    out = {}
    for k, block in blocks.items():
        assert all(t.isfinite().all() for t in block)
        out[k] = checksum({str(i): z for i, z in enumerate(block)})
    return out


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.24)
    base.seed(7823)
    report = inherit()
    print("shared tensors", sum(v["tensors"] for v in report.values()), flush=True)
    model = omni_v6.load(base.MODEL, sha256=base.WEIGHT, device="cuda", attach_ssl=True).model
    model._ssl.load_vision()
    model.eval().requires_grad_(False)
    before = checksum(model.state_dict())
    y = inputs(model)
    print("heads", list(y), flush=True)
    tape = {}
    for task in base.TASKS:
        data = base.Packed(task, "joint")
        _, x, g = data.select(0, "standard")
        methods = {}
        for kind in ["reference", "persist", "combined"]:
            u = continuation.Continuation(model, kind, k_samples=144, flow_samples=48)
            # A repeated observation exercises the intervention branch.
            # No simulator outcomes are measured by this unit check.
            trace = []
            for t in range(8):
                torch.manual_seed(9001022 + t)
                trace.append(torch.from_numpy(u.plan(x, g, data.axes)))
            assert len(u.events) == 1 and u.events[0]["at"] == 28
            methods[kind] = dict(
                prefix=checksum({"a": torch.stack(trace[:7])}), last=checksum({"a": trace[-1]})
            )
        assert all(v["prefix"] == methods["reference"]["prefix"] for v in methods.values())
        tape[task] = methods
        print(task, "prefix consistent", flush=True)
    z = inputs(model)
    after = checksum(model.state_dict())
    assert before == after and y == z and file_digest(base.MODEL) == base.WEIGHT
    out = base.OUT.parent / "noninterference"
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / "record.json").exists()
    save_json(
        out / "record.json",
        dict(
            source=file_digest(Path(__file__)),
            reference=file_digest(Path(base.__file__)),
            planner=file_digest(Path(continuation.__file__)),
            v5=V5,
            v6=base.WEIGHT,
            shared=report,
            before=before,
            after=after,
            pre=y,
            post=z,
            tapes=tape,
        ),
    )
    print("verified", before, flush=True)


if __name__ == "__main__":
    run()
