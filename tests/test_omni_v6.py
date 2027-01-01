"""Unit tests for Fiber-JEPA v6 ('Solved Multimodal JEPA') unified architecture."""

from __future__ import annotations

from pathlib import Path

import torch

from fiberjepa import omni_v5, omni_v6, v3


def test_sigreg_distinguishes_isotropic_gaussian_from_collapse():
    torch.manual_seed(0)
    sigreg = omni_v6.SIGRegLoss(num_slices=128, n_knots=17)
    x_iso = torch.randn(512, 64, requires_grad=True)
    x_collapsed = torch.zeros(512, 64) + 1e-4 * torch.randn(512, 64)
    x_shifted = torch.randn(512, 64) + 3.0

    loss_iso = sigreg(x_iso)
    loss_col = sigreg(x_collapsed)
    loss_shf = sigreg(x_shifted)

    assert torch.isfinite(loss_iso)
    assert loss_iso.item() < 0.05
    assert loss_col.item() > 0.35
    assert loss_shf.item() > 0.50
    loss_iso.backward()
    assert x_iso.grad is not None and torch.isfinite(x_iso.grad).all()


def test_omni_v6_zero_init_preserves_v5_and_forward_shapes():
    torch.manual_seed(1)
    cfg5 = omni_v5.OmniV5Config(world_depth=2, flow_depth=2, ground_depth=1)
    cfg6 = omni_v6.OmniV6Config(hier_depth=2, sys1_depth=2, lang_goal_depth=2)
    m5 = omni_v5.OmniV5Module(cfg5).eval()
    m6 = omni_v6.OmniV6Module(cfg6).eval()

    b = 2
    p0 = torch.randn(b, 256, 256)
    p1 = torch.randn(b, 256, 256)
    vel = p1 - p0
    act = torch.randn(b, 4, 8).clamp(-1, 1)
    acts = torch.randn(b, 2, 4, 8).clamp(-1, 1)
    mask = torch.zeros(b, 8)
    mask[:, :2] = 1.0

    # Zero-initialized stochastic residual preserves exact v5 dynamics at z=0!
    pa5, pb5 = m5.world.step_twin(p0, vel, act, mask)
    pm5 = torch.nn.functional.layer_norm(0.5 * (pa5 + pb5), (256,))
    pm6, pa6, pb6 = m6.stochastic.step_stochastic(
        m5.world, p0, vel, act, mask, z=torch.zeros(b, 64)
    )
    assert torch.allclose(pa5, pa6, atol=1e-5)
    assert torch.allclose(pb5, pb6, atol=1e-5)
    assert torch.allclose(pm5, pm6, atol=1e-5)

    # Stochastic multimodal sampling & physical surprise
    futs = m6.stochastic.sample_futures(m5.world, p0, vel, acts, mask, k_samples=4)
    assert futs.shape == (b, 4, 2, 256, 256)
    surp = m6.stochastic.surprise_energy(m5.world, p0, vel, act, mask, p1)
    assert surp["total"].shape == (b,) and torch.isfinite(surp["total"]).all()

    # 2-Level H-Fiber-JEPA hierarchy
    p_mid, legs, z_sub = m6.hierarchy(p0, p1)
    assert p_mid.shape == (b, 256, 256)
    assert legs.shape == (b, 2) and (legs >= 0).all()
    assert z_sub.shape == (b, 256)

    # AlphaZero System-1 <3ms direct actor
    act32, coeffs, conf = m6.sys1(p0, p1, p_mid, vel, mask)
    assert act32.shape == (b, 8, 4, 8)
    assert coeffs.shape == (b, 256)
    assert conf.shape == (b,)
    assert (act32[..., 2:].abs() == 0).all()

    # Closed-loop Speech/Text -> World-Model Patch Goal Bridge
    k_lang = torch.nn.functional.normalize(torch.randn(b, 512), dim=-1)
    p_goal_hat = m6.lang_goal.predict_goal(p0, k_lang)
    assert p_goal_hat.shape == (b, 256, 256)
    score = m6.lang_goal.score_transition(p0, p1, k_lang)
    assert score.shape == (b,) and torch.isfinite(score).all()

    # Pure-SSL Meta V-JEPA 2 Video Bridge
    vj_tok = torch.randn(b, 32, 1024)
    g_key, v_lat = m6.video.encode_video(vj_tok)
    assert g_key.shape == (b, 512) and v_lat.shape == (b, 512)
    va, vb, d_st = m6.video.step_video_twin(v_lat, act, mask, torch.randn(b, 10), torch.ones(b, 10))
    assert va.shape == (b, 512) and vb.shape == (b, 512) and d_st.shape == (b, 16)

    # Universal Friction, Touch, Resistance, Pressure & Contact-Acoustics Module
    tac = m6.tactile(
        torch.randn(b, 8, 8),
        torch.ones(b, 8),
        torch.randn(b, 8, 6),
        torch.ones(b, 6),
        torch.randn(b, 8, 8),
        torch.ones(b, 8),
        torch.randn(b, 8, 8),
        rgb_u8=torch.randint(0, 255, (b, 64, 64, 3), dtype=torch.uint8),
        has_rgb=torch.ones(b),
        aud_u8=torch.randint(0, 255, (b, 64, 64, 2), dtype=torch.uint8),
        has_aud=torch.ones(b),
    )
    assert tac["touch_delta_m"].shape == (b, 3, 6)
    assert tac["state_delta_m"].shape == (b, 3, 10)
    assert tac["z_phys"].shape == (b, 32)
    assert tac["contact_logits"].shape == (b, 3)


def test_omni_v6_save_load_roundtrip_and_v5_backcompat(tmp_path: Path):
    base_ckpt = Path("models/multimodal/fiber_v3_s0.pt")
    if not base_ckpt.exists():
        return
    base = v3.load(base_ckpt, device="cpu")
    cfg5 = omni_v5.OmniV5Config(world_depth=1, flow_depth=1, ground_depth=1)
    cfg6 = omni_v6.OmniV6Config(hier_depth=1, sys1_depth=1, lang_goal_depth=1)
    omni_v5.attach_omni_v5(base.model, cfg5)
    omni_v6.attach_omni_v6(base.model, cfg6)
    out = tmp_path / "test_v6_omni.pt"
    sha = omni_v6.save(out, base.model, base_ckpt, meta={"test_v6": True})
    # Load as v6
    loaded6 = omni_v6.load(out, sha256=sha, device="cpu")
    assert loaded6.info["omni6_params"] == base.model.omni6.trainable_param_count()
    # Backwards-compatible load as v5 (exact same file & SHA-256!)
    loaded5 = omni_v5.load(out, sha256=sha, device="cpu")
    assert loaded5.info["omni5_params"] == base.model.omni5.trainable_param_count()
