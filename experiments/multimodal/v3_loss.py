"""Fiber-JEPA v3 (FB-JEPA) objectives: SIGReg, DISReg, A-JEPA, SigLIP-2, H-JEPA, D-JEPA, DeltaMemory."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from fiber.multimodal.model import unit
from fiber.multimodal.signals import CHANNELS, Signal
from fiberjepa import spectrum, v3

from . import goal_learning, horizon_fit, objective, spectrum_loss

HORIZON = v3.HORIZON


def sigreg_loss(z: Tensor, n_slices: int = 64, generator: torch.Generator | None = None) -> Tensor:
    """LeJEPA Sketched Isotropic Gaussian Regularization (Epps-Pulley 1-D characteristic test).

    Projects standardized embeddings onto S random unit directions and penalizes the weighted
    L2 distance between the empirical characteristic function E[exp(i t u^T z)] and the exact
    standard normal characteristic function exp(-t^2 / 2). Provably prevents dimensional collapse
    without stop-gradients, momentum encoders, or negative pairs.
    """
    with torch.autocast(device_type=z.device.type, enabled=False):
        zf = z.float()
        if zf.ndim > 2:
            zf = zf.reshape(-1, zf.shape[-1])
        b, d = zf.shape
        if b < 8:
            return zf.new_zeros(())
        # Standardize per-batch to zero mean and unit per-dim scale (unit vectors live on sphere -> scale by sqrt(d))
        zc = zf - zf.mean(dim=0, keepdim=True)
        rms = zc.square().mean().clamp_min(1e-6).sqrt()
        zn = zc / rms
        # Random unit projection slices [D, S]
        u = torch.randn((d, n_slices), device=zf.device, dtype=torch.float32, generator=generator)
        u = F.normalize(u, dim=0, eps=1e-6)
        proj = zn @ u  # [B, S]
        # Integration knots t in [0.25, 3.0] with Gaussian weight exp(-t^2 / 2)
        t = torch.linspace(0.25, 3.0, 9, device=zf.device, dtype=torch.float32)  # [T]
        angles = proj[:, :, None] * t[None, None, :]  # [B, S, T]
        cf_re = angles.cos().mean(dim=0)  # [S, T]
        cf_im = angles.sin().mean(dim=0)  # [S, T]
        target = torch.exp(-0.5 * t * t)[None, :]  # [1, T]
        w = target  # standard Epps-Pulley Gaussian weight
        err = ((cf_re - target).square() + cf_im.square()) * w
        return err.mean() * 4.0


def siglip_multipos_loss(
    sim: Tensor, pos_mask: Tensor, scale: float = 14.0, bias: float = -4.5
) -> Tensor:
    """SigLIP-2 pairwise sigmoid multi-positive contrastive loss (decoupled from softmax batch size)."""
    with torch.autocast(device_type=sim.device.type, enabled=False):
        logits = sim.float() * scale + bias
        # labels in {-1, +1}
        labels = 2.0 * pos_mask.float() - 1.0
        # Balance positives vs negatives so sparse positives don't vanish in large galleries
        n_pos = pos_mask.float().sum().clamp_min(1.0)
        n_neg = (~pos_mask).float().sum().clamp_min(1.0)
        loss_mat = F.softplus(-labels * logits)
        pos_loss = (loss_mat * pos_mask.float()).sum() / n_pos
        neg_loss = (loss_mat * (~pos_mask).float()).sum() / n_neg
        return 0.5 * (pos_loss + neg_loss)


def _corrupt_photometric(rgb_u8: Tensor, g: torch.Generator) -> Tensor:
    """Apply realistic lighting flicker + per-channel tint + heavy shot noise for DISReg."""
    b = len(rgb_u8)
    dev = rgb_u8.device
    x = rgb_u8.float()
    gain = 1.0 + 0.25 * (2.0 * torch.rand((b, 1, 1, 3), device=dev, generator=g) - 1.0)
    off = 24.0 * (2.0 * torch.rand((b, 1, 1, 3), device=dev, generator=g) - 1.0)
    sigma = 16.0 * torch.rand((b, 1, 1, 1), device=dev, generator=g)
    noise = torch.randn(x.shape, device=dev, generator=g) * sigma
    y = (x - 128.0) * gain + 128.0 + off + noise
    return y.clamp(0.0, 255.0).round().byte()


def disreg_motion_loss(
    model,
    cur: Tensor,
    f4: Tensor,
    feat16_c: Tensor,
    feat8_c: Tensor,
    feat8_f4: Tensor,
    g: torch.Generator,
) -> tuple[Tensor, Tensor]:
    """MotionJEPA DISReg: photometric-noise invariance + clean dynamic motion preservation."""
    cur_n = _corrupt_photometric(cur, g)
    f4_n = _corrupt_photometric(f4, g)
    f16_n0, f8_n0 = v3.extract_rgb_multiscale(model, cur_n)
    _, f8_n4 = v3.extract_rgb_multiscale(model, f4_n)

    # 1. Static photometric + shot-noise invariance on normalized spatial feature maps
    inv16 = 1.0 - F.cosine_similarity(f16_n0.float(), feat16_c.detach().float(), dim=1).mean()
    inv8 = 1.0 - F.cosine_similarity(f8_n0.float(), feat8_c.detach().float(), dim=1).mean()
    loss_inv = 0.5 * (inv16 + inv8)

    # 2. DISReg dynamic term: predict clean temporal difference map from NOISY frame pair
    clean_diff = (feat8_f4 - feat8_c).detach().float()
    pred_diff = model.v3.motion_pred(torch.cat((f8_n0.float(), f8_n4.float()), dim=1))
    # Scale-invariant SmoothL1 + directional cosine on active motion patches
    loss_dyn = F.smooth_l1_loss(pred_diff, clean_diff, beta=0.2)
    return loss_inv, loss_dyn


def shift_equivariance_16(
    model, rgb_u8: Tensor, kp16_orig: Tensor, kp8_orig: Tensor, g: torch.Generator
) -> Tensor:
    """Joint shift-equivariance for BOTH 16x16 and 8x8 SpatialKeypoints in one CNN pass."""
    b = len(rgb_u8)
    chunks = 4
    cs = b // chunks
    dy = torch.randint(-4, 5, (chunks,), device=rgb_u8.device, generator=g)
    dx = torch.randint(-4, 5, (chunks,), device=rgb_u8.device, generator=g)
    x = rgb_u8.permute(0, 3, 1, 2).float()
    xp = F.pad(x, (4, 4, 4, 4), mode="replicate")
    shifted_list, shift_xy = [], []
    for c in range(chunks):
        s_dy, s_dx = int(dy[c].item()), int(dx[c].item())
        y0, x0 = 4 - s_dy, 4 - s_dx
        sub = xp[c * cs : (c + 1) * cs, :, y0 : y0 + 64, x0 : x0 + 64]
        shifted_list.append(sub.permute(0, 2, 3, 1).byte())
        shift_xy.append((s_dx / 32.0, s_dy / 32.0))
    shifted = torch.cat(shifted_list, dim=0)
    f16_sh, f8_sh = v3.extract_rgb_multiscale(model, shifted)
    kp16_sh, _ = model.v3.kp16(f16_sh)
    kp8_sh = model.horizon.kp(f8_sh)

    k16 = model.v3.kp16_count
    k8 = model.horizon.keypoints
    t16 = kp16_orig.detach().clone()
    t8 = kp8_orig.detach().clone()
    for c, (sx, sy) in enumerate(shift_xy):
        sl = slice(c * cs, (c + 1) * cs)
        t16[sl, :k16] = (t16[sl, :k16] + sx).clamp(-1, 1)
        t16[sl, k16:] = (t16[sl, k16:] + sy).clamp(-1, 1)
        t8[sl, :k8] = (t8[sl, :k8] + sx).clamp(-1, 1)
        t8[sl, k8:] = (t8[sl, k8:] + sy).clamp(-1, 1)
    return 0.5 * (
        F.smooth_l1_loss(kp16_sh, t16, beta=0.05) + F.smooth_l1_loss(kp8_sh, t8, beta=0.05)
    )


def ajepa_masked_loss(model, audio: Signal, z_audio_clean: Tensor, g: torch.Generator) -> Tensor:
    """A-JEPA curriculum time-frequency block masking predicting clean audio latent."""
    # audio.values: [B, T, 64, 64] (mono) or [B, T, 64, 64, 2] (stereo)
    vals = audio.values
    dev = vals.device
    masked = vals.clone()
    # Mask 2 contiguous time-frequency blocks (~35-40% masked)
    if vals.ndim == 5:
        h, w = masked.shape[2], masked.shape[3]
        mh, mw = max(1, h // 4), max(1, w // 4)
        h0 = int(torch.randint(0, max(1, h - mh + 1), (1,), device=dev, generator=g).item())
        w0 = int(torch.randint(0, max(1, w - mw + 1), (1,), device=dev, generator=g).item())
        fill = vals.float().mean().to(vals.dtype)
        masked[:, :, h0 : h0 + mh, :, :] = fill
        masked[:, :, :, w0 : w0 + mw, :] = fill
    else:
        h, w = masked.shape[-2], masked.shape[-1]
        mh, mw = max(1, h // 4), max(1, w // 4)
        h0 = int(torch.randint(0, max(1, h - mh + 1), (1,), device=dev, generator=g).item())
        w0 = int(torch.randint(0, max(1, w - mw + 1), (1,), device=dev, generator=g).item())
        fill = vals.float().mean().to(vals.dtype)
        masked[..., h0 : h0 + mh, :] = fill
        masked[..., :, w0 : w0 + mw] = fill
    sig_m = Signal(masked, present=audio.present, times=audio.times, channels=audio.channels)
    mem_m = model.observe({"audio": sig_m}, check=False)
    z_m = model.encoder.embed(mem_m)
    pred = unit(model.v3.audio_mask_pred(z_m.float()))
    tgt = z_audio_clean.detach().float()
    return (1.0 - (pred * tgt).sum(-1)).mean() + 0.1 * sigreg_loss(pred, n_slices=32, generator=g)


def v3_spectrum_caption(model, batch, omit: str, rule: str, g: torch.Generator):
    """Spectrum-v4 objective enhanced with SigLIP-2 multi-positive loss, SIGReg, and A-JEPA."""
    signals = batch[0]
    base_loss, info = spectrum_loss.caption(model, batch, omit, rule)
    # Add A-JEPA masked-spectrogram prediction on clean audio + SIGReg on scene & exact embeddings
    audio = signals["audio"]
    mem_a = model.observe({"audio": audio}, check=False)
    z_a = model.encoder.embed(mem_a)
    loss_ajepa = ajepa_masked_loss(model, audio, z_a, g)
    # SigLIP-2 multi-positive alignment between text & rgb scene slots
    mem_r, fine_r = spectrum.observe_scene(model, {"rgb": signals["rgb"]})
    mem_t = model.observe({"text": signals["text"]}, check=False)
    sc_r = model.spectrum.key(mem_r, fine_rgb=fine_r)
    sc_t = model.spectrum.key(mem_t)
    sim_tr = spectrum.maxsim(sc_t, sc_r)
    pos_mask = torch.eye(len(sim_tr), dtype=torch.bool, device=sim_tr.device)
    loss_siglip = siglip_multipos_loss(sim_tr, pos_mask)
    loss_sigreg = 0.5 * (
        sigreg_loss(sc_r, n_slices=48, generator=g) + sigreg_loss(z_a, n_slices=48, generator=g)
    )
    total = base_loss + 0.35 * loss_ajepa + 0.40 * loss_siglip + 0.15 * loss_sigreg
    info["ajepa"] = loss_ajepa.detach()
    info["siglip"] = loss_siglip.detach()
    info["sigreg"] = loss_sigreg.detach()
    return total, info


def sample_v3_control_batch(ds, rows, offset: int, batch: int, g: torch.Generator):
    """Sample (t, t+4, t+8, t+16, t+offset) frames and (plan0, plan1) chunks."""
    r = rows[torch.randint(len(rows), (batch,), generator=g, device=rows.device)]
    view = ds.data["rgb"]
    from . import storage, streams

    cur = storage.select(view, r)
    f4 = storage.select(view, r + 4)
    f8 = storage.select(view, r + 8)
    f16 = storage.select(view, r + 16)
    des = (
        f4
        if offset == 4
        else (f8 if offset == 8 else (f16 if offset == 16 else storage.select(view, r + offset)))
    )
    plan0 = streams.take(ds.data["action"], r, ds.command)
    plan1 = streams.take(ds.data["action"], r + 8, ds.command)
    return cur, f4, f8, f16, des, plan0, plan1


def _hard_boundary_candidates(plan0: Tensor, g: torch.Generator, n_cand: int = 16) -> Tensor:
    """Build M=16 physically smooth competing plans near decision boundaries (zero jerk shortcut!)."""
    b, t, a = plan0.shape
    dev = plan0.device
    # Candidate 0 = exact true plan0
    cands = [plan0]
    # 5 smooth low-frequency near-boundary perturbations (constant drift + linear ramp -> identical smoothness!)
    ramp = torch.linspace(-1.0, 1.0, t, device=dev)[None, :, None]
    for sd in (0.08, 0.16, 0.28, 0.42, 0.60):
        bias = torch.randn((b, 1, a), device=dev, generator=g) * sd
        slope = torch.randn((b, 1, a), device=dev, generator=g) * (0.4 * sd)
        cands.append((plan0 + bias + slope * ramp).clamp(-1.0, 1.0))
    # 2 directional inversions / axis permutations
    cands.append((-plan0).clamp(-1.0, 1.0))
    cands.append(torch.roll(plan0, shifts=1, dims=-1))
    # 1 zero action (passivity)
    cands.append(torch.zeros_like(plan0))
    # 7 rolled plans from other batch elements (real smooth trajectories from the same domain)
    for sh in range(1, n_cand - len(cands) + 1):
        cands.append(torch.roll(plan0, shifts=sh, dims=0))
    return torch.stack(cands[:n_cand], dim=1)  # [B, M, 8, A]


def v3_control_objective(
    model, cur, f4, f8, f16, des, plan0, plan1, offset: int, g: torch.Generator
):
    """Full Fiber-JEPA v3 control + world model + H-JEPA + D-JEPA + DISReg + DeltaMemory objective."""
    h = model.horizon
    v = model.v3
    b = len(cur)
    p0_pad, mask = horizon_fit.pad_plan(plan0)
    p1_pad, _ = horizon_fit.pad_plan(plan1)
    a_dim = plan0.size(-1)

    mem0, z0, kp8_0, kp16_0, desc16_0, f16_0, f8_0 = v3.observe_v3(model, cur)
    mem4, z4, kp8_4, kp16_4, desc16_4, _, f8_4 = v3.observe_v3(model, f4)
    mem8, z8, kp8_8, kp16_8, desc16_8, _, _ = v3.observe_v3(model, f8)
    mem16, z16, kp8_16, kp16_16, desc16_16, _, _ = v3.observe_v3(model, f16)
    if des is f4:
        memg, zg, kp8_g, kp16_g, desc16_g = mem4, z4, kp8_4, kp16_4, desc16_4
    elif des is f8:
        memg, zg, kp8_g, kp16_g, desc16_g = mem8, z8, kp8_8, kp16_8, desc16_8
    elif des is f16:
        memg, zg, kp8_g, kp16_g, desc16_g = mem16, z16, kp8_16, kp16_16, desc16_16
    else:
        memg, zg, kp8_g, kp16_g, desc16_g, _, _ = v3.observe_v3(model, des)

    # 1. Precision 16x16 + 8x8 INTACT Rectified Flow (adds zero-init kp16 residual to ctx!)
    ctx_local = h.context(z0, z8, mem0.slots, mem8.slots, kp8_0, kp8_8, mask) + v.kp16_bonus(
        kp16_0, kp16_8, desc16_0, desc16_8
    )
    loss_flow_local = h.flow_loss(ctx_local, p0_pad, mask, generator=g)

    ctx_goal = h.context(
        z0, zg.detach(), mem0.slots, memg.slots.detach(), kp8_0, kp8_g.detach(), mask
    ) + v.kp16_bonus(kp16_0, kp16_g.detach(), desc16_0, desc16_g.detach())
    loss_flow_goal = h.flow_loss(ctx_goal, p0_pad, mask, generator=g)

    # Keep original inverse head sharp
    inv = model.inverse(
        mem0, memg, [("action", d) for d in goal_learning.DELAY], slot_differences=True, check=False
    )
    means = torch.stack([plan0[:, :d].mean(1) for d in goal_learning.DELAY], 1)
    loss_inv_orig = F.smooth_l1_loss(inv.values[:, :, :a_dim], means, beta=0.1)

    # 2. H-JEPA Subgoal Flow (predict z_{t+8} waypoint for goals at offset >= 8)
    sctx = v.subgoal_context(z0, zg.detach(), kp16_0, kp16_g.detach(), mask)
    z_mid_tgt = z8.detach() if offset >= 8 else zg.detach()
    loss_subgoal = v.subgoal_flow_loss(sctx, z_mid_tgt, generator=g, n_samples=2)

    # 3. True 2-Hop Continuation Actor: predict exact fiber coefficients of plan1 from (z8, zg)
    c1_tgt = h.to_coeff(p1_pad.float())
    c1_mask = mask[:, None, :].expand(-1, HORIZON, -1).flatten(1).float()
    c1_pred_true = v.predict_hop2_coeff(z8.detach(), zg.detach(), mask)
    loss_hop2 = ((c1_pred_true - c1_tgt).square() * c1_mask).sum() / c1_mask.sum().clamp_min(1.0)

    # 4. Forward World Model (t+4 and t+8 simultaneously!) + latent rollout + DeltaFiberMemory
    proposals = _hard_boundary_candidates(plan0, g, n_cand=16)  # [B, 16, 8, A]
    forecast = model.candidates(mem0, [("rgb", 4), ("rgb", 8)], proposals)
    pred4_all = forecast.latent[:, :, 0]  # [B, 16, D]
    pred8_all = forecast.latent[:, :, 1]  # [B, 16, D]

    fwd_cost4, _, _ = objective.match(pred4_all[:, 0], z4)
    fwd_cost8, fwd_hit, _ = objective.match(pred8_all[:, 0], z8)
    path_cost, path_hit = goal_learning.contrast((pred8_all * z8[:, None]).sum(-1), proposals)

    # Fast latent rollout + DeltaFiberMemory online residual calibration on 2-step sequence!
    z8_lat_0 = h.step_latent(z0.detach(), p0_pad, mask)
    z16_lat_0 = h.step_latent(z8_lat_0, p1_pad, mask)
    loss_lat_step = (
        (1.0 - (z8_lat_0 * z8.detach()).sum(-1)).mean()
        + (1.0 - (z16_lat_0 * z16.detach()).sum(-1)).mean()
        + 0.5 * (1.0 - (h.step_latent(pred8_all[:, 0], p1_pad, mask) * z16.detach()).sum(-1)).mean()
    )

    # Train DeltaFiberMemory: observe residual at t->t+8, correct prediction at t+8->t+16!
    st0, em0 = v.delta_mem.init_latent_state(b, z0.device)
    res8 = z8.detach().float() - z8_lat_0.detach().float()
    st1, em1 = v.delta_mem.update_latent(st0, em0, z0.detach(), h.to_coeff(p0_pad), mask, res8)
    z16_slow = h.step_latent(z8.detach(), p1_pad, mask).detach()
    z16_corr = v.delta_mem.correct_latent(st1, em1, z8.detach(), c1_tgt, mask, z16_slow)
    loss_delta_mem = (1.0 - (z16_corr * z16.detach()).sum(-1)).mean()

    # 5. Quantile Critic (kept sharp & monotonic!)
    z_a = torch.cat((z0, z0, z0, z8, z0), dim=0).detach()
    z_b = torch.cat((z0, z8, zg, zg, torch.roll(zg, shifts=1, dims=0)), dim=0).detach()
    d_rem = max(0, offset - 8)
    d_tgt = torch.cat(
        (
            torch.zeros(b, device=z0.device),
            torch.full((b,), 8.0 / horizon_fit.MAX_D, device=z0.device),
            torch.full((b,), offset / horizon_fit.MAX_D, device=z0.device),
            torch.full((b,), d_rem / horizon_fit.MAX_D, device=z0.device),
            torch.full((b,), 1.25, device=z0.device),
        )
    )
    reach_tgt = torch.cat((torch.ones(4 * b, device=z0.device), torch.zeros(b, device=z0.device)))
    pred_d, reach_logit = h.distance(z_a, z_b)
    loss_critic = (
        horizon_fit.pinball(pred_d[: 4 * b], d_tgt[: 4 * b], tau=0.25)
        + 0.5 * F.smooth_l1_loss(pred_d[4 * b :], d_tgt[4 * b :], beta=0.1)
        + 0.25 * F.binary_cross_entropy_with_logits(reach_logit, reach_tgt)
    )

    # 6. D-JEPA Permutation-Equivariant Set Decision Critic over ALL 16 competing rollouts!
    m_cand = proposals.shape[1]
    p_pad_all = proposals.new_zeros((b, m_cand, HORIZON, CHANNELS))
    p_pad_all[..., :a_dim] = proposals
    z0_k = z0.detach()[:, None, :].expand(b, m_cand, -1)
    zg_k = zg.detach()[:, None, :].expand(b, m_cand, -1)
    mask_k = mask[:, None, :].expand(b, m_cand, -1)
    pred8_lat_all = h.step_latent(
        z0_k.reshape(-1, z0.size(-1)),
        p_pad_all.reshape(-1, HORIZON, CHANNELS),
        mask_k.reshape(-1, CHANNELS),
    ).view(b, m_cand, -1)
    # True 2-hop continuation for EVERY candidate rollout!
    c1_k = v.predict_hop2_coeff(pred8_all.detach(), zg_k, mask_k)
    p1_k_pad = h.from_coeff(c1_k) * mask_k[:, :, None, :]
    pred16_all = h.step_latent(
        pred8_all.detach().reshape(-1, z0.size(-1)),
        p1_k_pad.reshape(-1, HORIZON, CHANNELS),
        mask_k.reshape(-1, CHANNELS),
    ).view(b, m_cand, -1)

    d4_k, _ = h.distance(pred4_all.detach().reshape(-1, z0.size(-1)), zg_k.reshape(-1, z0.size(-1)))
    d8_k, r8_k = h.distance(
        pred8_all.detach().reshape(-1, z0.size(-1)), zg_k.reshape(-1, z0.size(-1))
    )
    d16_k, _ = h.distance(
        pred16_all.detach().reshape(-1, z0.size(-1)), zg_k.reshape(-1, z0.size(-1))
    )
    d4_k, d8_k, d16_k = d4_k.view(b, m_cand), d8_k.view(b, m_cand), d16_k.view(b, m_cand)
    r8_sig = torch.sigmoid(r8_k.view(b, m_cand))
    cos4_k = (pred4_all.detach() * zg_k).sum(-1)
    cos8_k = (pred8_all.detach() * zg_k).sum(-1)
    cos16_k = (pred16_all.detach() * zg_k).sum(-1)
    disagree8 = 1.0 - (pred8_all.detach() * pred8_lat_all.detach()).sum(-1)
    # 100% pure predicted physical outcome geometry (zero action-index or jerk shortcuts!)
    step_4_8 = (pred4_all.detach() * pred8_all.detach()).sum(-1)
    step_8_16 = (pred8_all.detach() * pred16_all.detach()).sum(-1)
    scalars = torch.stack(
        (cos4_k, cos8_k, cos16_k, d4_k, d8_k, d16_k, r8_sig, disagree8, step_4_8, step_8_16),
        dim=-1,
    )
    set_logits = v.set_critic(
        pred4_all.detach(), pred8_all.detach(), pred16_all.detach(), zg.detach(), scalars
    )  # [B, 16]
    # Exact D-JEPA ordinal decision supervision (computed purely for loss target, never fed as input!)
    act_dev = (proposals - proposals[:, :1]).square().mean((-2, -1)).sqrt()
    soft_targets = F.softmax(-4.5 * act_dev, dim=-1)
    loss_set_ce = -(soft_targets * F.log_softmax(set_logits, dim=-1)).sum(-1).mean()
    # Explicit pairwise margin: s_0 > s_j + margin(act_dev_j)
    margin = (1.5 * act_dev[:, 1:]).clamp(0.15, 1.2)
    loss_set_margin = F.relu(set_logits[:, 1:] - set_logits[:, :1] + margin).mean()
    loss_djepa = loss_set_ce + 1.0 * loss_set_margin
    djepa_top1 = (set_logits.argmax(-1) == 0).float().mean()

    # 7. Shift equivariance (16x16 + 8x8) + MotionJEPA DISReg + LeJEPA SIGReg!
    loss_shift = shift_equivariance_16(model, cur, kp16_0, kp8_0, g)
    loss_dis_inv, loss_dis_dyn = disreg_motion_loss(model, cur, f4, f16_0, f8_0, f8_4, g)
    loss_sigreg = sigreg_loss(z0, n_slices=48, generator=g)

    loss = (
        2.0 * loss_flow_local
        + 2.0 * loss_flow_goal
        + 1.0 * loss_inv_orig
        + 1.0 * loss_subgoal
        + 1.5 * loss_hop2
        + 0.25 * (fwd_cost4 + fwd_cost8)
        + 0.40 * path_cost
        + 0.80 * loss_lat_step
        + 0.80 * loss_delta_mem
        + 1.20 * loss_critic
        + 1.50 * loss_djepa
        + 0.50 * loss_shift
        + 0.40 * loss_dis_inv
        + 0.35 * loss_dis_dyn
        + 0.15 * loss_sigreg
    )
    return loss, dict(
        v3_loss=loss,
        flow_local=loss_flow_local,
        flow_goal=loss_flow_goal,
        subgoal=loss_subgoal,
        hop2=loss_hop2,
        djepa=loss_djepa,
        djepa_top1=djepa_top1,
        delta_mem=loss_delta_mem,
        dis_inv=loss_dis_inv,
        dis_dyn=loss_dis_dyn,
        sigreg=loss_sigreg,
        path_hit=path_hit,
    )
