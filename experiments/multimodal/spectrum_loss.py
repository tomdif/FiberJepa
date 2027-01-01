"""Zero-staleness fine lexical + multi-slot coarse scene objective with 2-view visual SSL."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from fiber.multimodal import Signal
from fiber.multimodal.signals import Memory
from fiberjepa import spectrum

from . import resolution_loss, spoken, spoken_data
from .robot_data import ensure

# (slots, dim, fine_rgb, use_siblings, use_rgb_ssl, lang_scene_scale, cov_weight)
RULES = {
    "m4_pyr_ssl": (4, 64, True, True, True, 0.20, 0.12),
    "m1_pyr_ssl": (1, 128, True, True, True, 0.20, 0.12),
    "m4_pyr_prot": (4, 64, True, True, True, 0.05, 0.15),
    "m1_pyr_prot": (1, 128, True, True, True, 0.05, 0.15),
    "m4_pyr_detach": (4, 64, True, True, True, 0.0, 0.15),
}


class _ScaleGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = float(scale)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return grad * ctx.scale, None


def scale_memory(mem: Memory, scale: float) -> Memory:
    if scale == 1.0:
        return mem
    if scale == 0.0:
        return mem._replace(slots=mem.slots.detach())
    return mem._replace(slots=_ScaleGrad.apply(mem.slots, scale))


def cov_penalty(x: torch.Tensor) -> torch.Tensor:
    """Isotropic variance floor + full off-diagonal whitening on unit vectors."""
    xf = x.float()
    if xf.ndim == 3:
        xf = xf.flatten(0, 1)
    n, d = xf.shape
    xc = xf - xf.mean(0, keepdim=True)
    std = (xc.square().mean(0) + 1e-6).sqrt()
    var_pen = F.relu(0.75 - (d**0.5) * std).mean()
    cov = (xc.T @ xc) * (d / max(1, n))
    off = cov - torch.diag(cov.diagonal())
    off_pen = off.square().sum() / max(1, d * (d - 1))
    return var_pen + 0.5 * off_pen


def slot_diversity(s: torch.Tensor) -> torch.Tensor:
    """Encourage M slots of the same item to span orthogonal directions."""
    if s.shape[1] <= 1:
        return s.new_zeros(())
    sf = s.float()
    gram = sf @ sf.transpose(-1, -2)
    eye = torch.eye(sf.shape[1], device=sf.device, dtype=sf.dtype)
    off = gram - eye
    m = sf.shape[1]
    return off.square().sum((-2, -1)).mean() / (m * (m - 1))


def erank(x: torch.Tensor) -> torch.Tensor:
    """Effective rank exp(H(eig)) for live collapse monitoring."""
    with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
        xf = x.detach().float()
        if xf.ndim == 3:
            xf = xf.flatten(0, 1)
        xc = xf - xf.mean(0, keepdim=True)
        c = (xc.T @ xc) / max(1, len(xc))
        ev = torch.linalg.eigvalsh(c).clamp_min(1e-12)
        p = ev / ev.sum()
        return torch.exp(-(p * p.log()).sum())


def match_exact(q: torch.Tensor, k: torch.Tensor, scale: float, cov_w: float):
    """Zero-staleness symmetric contrastive match in full 128-d fine lexical space."""
    with torch.autocast(device_type=q.device.type, enabled=False):
        qf, kf = q.float(), k.float()
        b = len(qf)
        labels = torch.arange(b, device=qf.device)
        logits = (qf @ kf.T) * scale
        loss_ce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        sim = (qf * kf).sum(-1).mean()
        spread = cov_penalty(qf) + cov_penalty(kf)
        top1 = (logits.argmax(-1) == labels).float().mean()
        return loss_ce + 0.25 * (1.0 - sim) + cov_w * spread, top1


def match_scene(q: torch.Tensor, k: torch.Tensor, scale: float, cov_w: float):
    """Zero-staleness symmetric multi-slot MaxSim contrastive match in coarse scene space."""
    with torch.autocast(device_type=q.device.type, enabled=False):
        qf, kf = q.float(), k.float()
        b = len(qf)
        labels = torch.arange(b, device=qf.device)
        sim_mat = spectrum.maxsim(qf, kf)
        logits = sim_mat * scale
        loss_ce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        pos_sim = sim_mat.diagonal().mean()
        spread = cov_penalty(qf) + cov_penalty(kf)
        top1 = (logits.argmax(-1) == labels).float().mean()
        return loss_ce + 0.25 * (1.0 - pos_sim) + cov_w * spread, top1


def augmented_crop_v2(x: torch.Tensor, g: torch.Generator, strong: bool = False) -> torch.Tensor:
    """Random 64x64 crop + mild per-channel color jitter + optional cutout (no left/right flip)."""
    b = x.size(0)
    v = torch.randint(spoken_data.SIZE - 64 + 1, (b, 2), device=x.device, generator=g)
    k = torch.arange(64, device=x.device)
    row = k[None, :] + v[:, :1]
    col = k[None, :] + v[:, 1:]
    z = x[torch.arange(b, device=x.device)[:, None, None], row[:, :, None], col[:, None, :]].float()
    gain_span = 0.35 if strong else 0.22
    off_span = 30.0 if strong else 20.0
    gain = (1.0 - 0.5 * gain_span) + torch.rand(
        b, 1, 1, 3, device=x.device, generator=g
    ) * gain_span
    offset = (torch.rand(b, 1, 1, 3, device=x.device, generator=g) - 0.5) * off_span
    z = ((z - 128.0) * gain + 128.0 + offset).clamp(0.0, 255.0)
    p_cut = 0.5 if strong else 0.25
    do_cut = torch.rand(b, device=x.device, generator=g) < p_cut
    if do_cut.any():
        sz = torch.randint(10, 19, (b,), device=x.device, generator=g)
        r0 = torch.randint(0, 64 - 18, (b,), device=x.device, generator=g)
        c0 = torch.randint(0, 64 - 18, (b,), device=x.device, generator=g)
        rm = (k[None, :] >= r0[:, None]) & (k[None, :] < (r0 + sz)[:, None])
        cm = (k[None, :] >= c0[:, None]) & (k[None, :] < (c0 + sz)[:, None])
        mask = do_cut[:, None, None] & rm[:, :, None] & cm[:, None, :]
        z = z.masked_fill(mask[:, :, :, None], 128.0)
    return z.round().byte()


def sample(ds: spoken.Corpus, count: int, seed: int, device: torch.device, rule: str):
    ensure(ds.split == "train" and rule in RULES, "Unexpected split or rule")
    _, _, _, use_sib, use_ssl, _, _ = RULES[rule]
    rows = spoken.distinct(ds.owner, ds.phrase, count, np.random.default_rng(seed))
    g = torch.Generator(device=device).manual_seed(seed)
    raw_rgb = torch.from_numpy(ds.rgb[ds.owner[rows]]).to(device=device)
    signals = {
        "rgb": Signal.now(augmented_crop_v2(raw_rgb, g, strong=False)),
        "text": ds.signal("text", rows, device, generator=g),
        "audio": ds.signal("audio", rows, device, generator=g),
    }
    rgb2 = Signal.now(augmented_crop_v2(raw_rgb, g, strong=True)) if use_ssl else None
    extra = None
    if use_sib:
        chosen, keep = resolution_loss.different(ds.owner, ds.phrase, rows, seed)
        ensure(keep.sum() > 1, "Too few distinct descriptions")
        idx = chosen[keep]
        keep_t = torch.as_tensor(np.flatnonzero(keep), dtype=torch.long, device=device)
        extra = (
            ds.signal("text", idx, device),
            ds.signal("audio", idx, device, generator=g),
            keep_t,
        )
    return signals, rgb2, extra


def caption(model, batch, omit: str, rule: str):
    signals, rgb2, extra = batch
    _, _, _, use_sib, use_ssl, lang_scale, cov_w = RULES[rule]
    ensure(
        use_sib == (extra is not None)
        and use_ssl == (rgb2 is not None)
        and set(signals) == set(spoken.MODALITIES)
        and omit in signals,
        "Wrong observations",
    )
    spec = model.spectrum
    s_ex = spec.scale_exact()
    s_sc = spec.scale_scene()

    # Encode each modality independently into shared backbone memory + optional 8x8 RGB pyramid
    mem = {}
    fine = {}
    for k in spoken.MODALITIES:
        mem[k], fine[k] = spectrum.observe_scene(model, {k: signals[k]})

    # 1. Exact lexical space (128-d backbone embed + predictor) — UNTOUCHED by RGB!
    key_ex = {k: model.encoder.embed(mem[k]) for k in ("text", "audio")}
    pred_ex = {
        ("audio", "text"): model.predict(mem["audio"], [("text", 0)], check=False).latent[:, 0],
        ("text", "audio"): model.predict(mem["text"], [("audio", 0)], check=False).latent[:, 0],
    }

    metrics = {}
    lexical = []
    for a, b in (("audio", "text"), ("text", "audio")):
        loss_p, acc = match_exact(pred_ex[a, b], key_ex[b], s_ex, cov_w)
        lexical.append(loss_p)
        metrics[f"{a}_to_{b}"] = acc
    direct_ex, _ = match_exact(key_ex["audio"], key_ex["text"], s_ex, cov_w)
    exact_loss = torch.stack(lexical).mean() + 0.25 * direct_ex

    # 2. Coarse multi-slot scene space (RGB <-> text/audio) with protected language memory
    mem_sc = {
        k: mem[k] if k == "rgb" else scale_memory(mem[k], lang_scale) for k in spoken.MODALITIES
    }
    key_sc = {k: spec.key(mem_sc[k], fine_rgb=fine[k]) for k in spoken.MODALITIES}
    pred_sc = {}
    for a in spoken.MODALITIES:
        for b in spoken.MODALITIES:
            if a != b and "rgb" in (a, b):
                pred_sc[a, b] = spec.predict(mem_sc[a], b, fine_rgb=fine[a])

    visual = []
    for (a, b), q_sc in pred_sc.items():
        loss_p, acc = match_scene(q_sc, key_sc[b], s_sc, cov_w)
        visual.append(loss_p)
        metrics[f"{a}_to_{b}"] = acc
    direct_rt, _ = match_scene(key_sc["rgb"], key_sc["text"], s_sc, cov_w)
    direct_ra, _ = match_scene(key_sc["rgb"], key_sc["audio"], s_sc, cov_w)
    div = (
        slot_diversity(key_sc["rgb"])
        + 0.5 * slot_diversity(key_sc["text"])
        + 0.5 * slot_diversity(key_sc["audio"])
    )
    scene_loss = torch.stack(visual).mean() + 0.25 * (direct_rt + direct_ra) + 0.10 * div
    metrics["slot_div"] = div.detach()

    # 3. Two-view visual self-supervision (rgb_v1 <-> rgb_v2) in scene space
    if rgb2 is not None:
        m_r2, f_r2 = spectrum.observe_scene(model, {"rgb": rgb2})
        k_r2 = spec.key(m_r2, fine_rgb=f_r2)
        l_ssl, acc_ssl = match_scene(key_sc["rgb"], k_r2, s_sc, cov_w)
        # Also align view 2 with caption 1 to double visual-language diversity
        l_r2t, _ = match_scene(k_r2, key_sc["text"], s_sc, cov_w)
        scene_loss = scene_loss + 0.40 * l_ssl + 0.20 * l_r2t
        metrics["rgb_ssl"] = acc_ssl

    # 4. Multi-positive sibling paraphrase alignment in scene space ONLY
    if extra is not None:
        sig_t2, sig_a2, keep = extra
        m_t2 = scale_memory(model.observe({"text": sig_t2}, check=False), lang_scale)
        m_a2 = scale_memory(model.observe({"audio": sig_a2}, check=False), lang_scale)
        sc_t2 = spec.key(m_t2)
        sc_a2 = spec.key(m_a2)
        rgb_k = key_sc["rgb"].index_select(0, keep)
        txt_k = key_sc["text"].index_select(0, keep)
        aud_k = key_sc["audio"].index_select(0, keep)
        l_sib_rt, _ = match_scene(sc_t2, rgb_k, s_sc, cov_w)
        l_sib_ra, _ = match_scene(sc_a2, rgb_k, s_sc, cov_w)
        l_sib_tt, _ = match_scene(sc_t2, txt_k, s_sc, cov_w)
        l_sib_aa, _ = match_scene(sc_a2, aud_k, s_sc, cov_w)
        scene_loss = scene_loss + 0.25 * (l_sib_rt + l_sib_ra) + 0.15 * (l_sib_tt + l_sib_aa)
        metrics["extra"] = sc_t2.new_tensor(len(sc_t2))

    # 5. Mixed two-input prediction
    other = {k: v for k, v in signals.items() if k != omit}
    m_joint, f_joint = spectrum.observe_scene(model, other)
    if omit == "rgb":
        q_j = spec.predict(m_joint, "rgb", fine_rgb=f_joint)
        together, acc = match_scene(q_j, key_sc["rgb"], s_sc, cov_w)
    else:
        q_j = model.predict(m_joint, [(omit, 0)], check=False).latent[:, 0]
        together, acc = match_exact(q_j, key_ex[omit], s_ex, cov_w)

    loss = 1.5 * exact_loss + scene_loss + 0.35 * together
    metrics["erank_sc"] = erank(key_sc["rgb"])
    metrics["erank_ex"] = erank(key_ex["text"])

    return loss, dict(
        metrics,
        loss=loss,
        exact=exact_loss,
        scene=scene_loss,
        mixed=together,
        **{"joint_to_" + omit: acc},
    )
