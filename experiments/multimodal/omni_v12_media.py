"""Read-only, paired checkpoint checks on cached video tokens and patch goals.
Forecast without state inputs. Use the same controller on all four RGB tasks
between evaluations and check both predictions and all checkpoint tensors.
"""

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fiberjepa import omni_v6

from . import omni_v12_continuation as robust
from . import omni_v12_custody as frozen
from . import omni_v12_foundation_eval as ref
from .omni_v12_cache import file_digest, save_json

CACHE = Path("scratch/omni_v6_cache")
VI = ["libero_test", "libero_new", "cria_test", "cria_novel", "droid_test"]
LANG = ["libero_test", "libero_new", "tworoom_test"]
WORDS = ["right", "left", "down", "up"]


def video(model, source):
    with np.load(source, allow_pickle=False) as z:
        # No privileged state input, no physical position or language.
        a, b, u, m = [
            torch.from_numpy(z[k]).cuda().float() for k in ["v_past", "v_fut", "act_blk", "act_mask"]
        ]
    module = model.omni6.video
    z = F.layer_norm(module.encode_video(a)[1], (512,))
    g = F.layer_norm(module.encode_video(b)[1], (512,))
    state = z.new_zeros(len(z), 16)

    def step(action):
        x, y, _ = module.step_video_twin(z, action, m, state, state)
        return F.layer_norm(0.5 * (x + y), (512,))

    y = step(u)
    q = step(torch.roll(u, len(u) // 2, 0))
    val = dict(
        actual=(y - g).square().mean(-1),
        hold=(z - g).square().mean(-1),
        wrong=(q - g).square().mean(-1),
        other=(y - g.roll(len(g) // 2, 0)).square().mean(-1),
    )
    result = {k: x.tolist() for k, x in val.items()}
    return dict(
        n=len(z),
        active=int((m.sum(-1) > 0).sum()),
        values=result,
        output=frozen.checksum(dict(y=y, other=q)),
        source=file_digest(source),
    )


def text(model, phrases):
    layers, seq = model._ssl.encode_text_strings(phrases, segs=32)
    return F.normalize(model.omni5.grounding.encode_text_feats(layers, seq)[0].float(), dim=-1)


def goals(model, src, keys):
    with np.load(src, allow_pickle=False) as z:
        a, b, t = [z[k] for k in ["p_cur", "p_fut", "label"]]
    assert min(t) >= 0 and max(t) < len(keys)
    # Guaranteed wrong alternatives, even for adjacent rows of the same class.
    unique = np.unique(t)
    wrong = unique[(np.searchsorted(unique, t) + 1) % len(unique)]
    assert (wrong != t).all()
    report = {k: [] for k in ("actual", "hold", "wrong", "retrieved")}
    h = hashlib.sha256()
    lg = model.omni6.lang_goal
    for i in range(0, len(a), 32):
        s = slice(i, i + 32)
        x = torch.from_numpy(a[s]).cuda().float()
        g = torch.from_numpy(b[s]).cuda().float()
        y = lg.predict_goal(x, keys[torch.as_tensor(t[s], device="cuda").long()])
        w = lg.predict_goal(x, keys[torch.as_tensor(wrong[s], device="cuda").long()])
        q = lg.encode_transition(x, g)
        hit = (q @ keys.T).argmax(1).cpu().numpy() == t[s]
        report["retrieved"] += hit.astype(int).tolist()
        for name, pred in [("actual", y), ("hold", x), ("wrong", w)]:
            report[name] += F.cosine_similarity(pred, g, dim=-1).mean(-1).tolist()
        for v in (y, w, q):
            h.update(v.contiguous().cpu().numpy().tobytes())
    return dict(n=len(a), classes=len(keys), values=report, output=h.hexdigest(), source=file_digest(src))


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.21)
    ref.seed(45216)
    model = omni_v6.load(ref.MODEL, sha256=ref.WEIGHT, device="cuda", attach_ssl=True).model
    model._ssl.load_vision()
    model._ssl.load_text()
    model.eval().requires_grad_(False)
    labels = Path("scratch/joint/libero/labels.json")
    root = ref.OUT.parent / "retention"
    dest = root / "media.json"
    assert not dest.exists()

    def check():
        videos = {k: video(model, CACHE / "vjepa2" / f"{k}.npz") for k in VI}
        lib = text(model, ref.read(labels))
        directions = text(model, WORDS)
        pairs = {
            k: goals(model, CACHE / "lang_patches" / f"{k}.npz", directions if k == "tworoom_test" else lib)
            for k in LANG
        }
        for group, ds in [("video", videos), ("text", pairs)]:
            for k, v in ds.items():
                print(
                    group,
                    k,
                    v["n"],
                    {s: round(float(np.mean(y)), 5) for s, y in v["values"].items()},
                    flush=True,
                )
        return dict(video=videos, language=pairs)

    initial = frozen.checksum(model.state_dict())
    pre = check()
    events = {}
    for t in ref.TASKS:
        bank = ref.Packed(t, "joint")
        _, x, g = bank.select(0, "standard")
        planner = robust.Continuation(model, "persist", k_samples=144, flow_samples=48)
        for j in range(10):
            torch.manual_seed(156812 + j)
            planner.plan(x, g, bank.axes)
        events[t] = planner.events
        assert len(planner.events) == 3
    post = check()
    state = frozen.checksum(model.state_dict())
    save_json(
        dest,
        dict(
            code=file_digest(Path(__file__)),
            planner=file_digest(Path(robust.__file__)),
            model=ref.WEIGHT,
            labels=file_digest(labels),
            events=events,
            before=pre,
            after=post,
            initial=initial,
            final=state,
        ),
    )
    assert pre == post and initial == state
    print("identical on recorded pairs", flush=True)


if __name__ == "__main__":
    run()
