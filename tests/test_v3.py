"""Unit tests for Universal Fiber-JEPA v3 (FB-JEPA): all 4 primitives + 5-loader compatibility."""

from __future__ import annotations

import torch

from fiber.multimodal import Config, FiberJEPA, Signal, load_checkpoint
from fiberjepa import horizon, spectrum, unified, v3


def _tiny_v3():
    torch.manual_seed(0)
    base = FiberJEPA(Config(width=64, heads=4, depth=2, slots=6, decoder_depth=1, latent=32))
    m = spectrum.add(base, slots=4, dim=32, fine_rgb=True)
    m = horizon.add(m, keypoints=8, hidden=64)
    return v3.add(m, kp16=8, hidden=64)


def test_v3_five_loader_compatibility(tmp_path):
    model = _tiny_v3()
    base_count = sum(
        p.numel()
        for n, p in model.named_parameters()
        if not n.startswith(("spectrum.", "horizon.", "v3."))
    )
    ckpt = tmp_path / "fiber_v3.pt"
    torch.save(
        dict(
            format="fiber-multimodal-v1",
            step=0,
            steps=1,
            count=base_count,
            config=model.config.__dict__,
            normalization={},
            **v3.state(model),
        ),
        ckpt,
    )
    assert not hasattr(load_checkpoint(ckpt).model, "v3")
    assert hasattr(spectrum.load(ckpt).model, "spectrum")
    assert hasattr(horizon.load(ckpt).model, "horizon")
    assert hasattr(unified.load(ckpt).model, "horizon")
    b_v3 = v3.load(ckpt)
    assert (
        hasattr(b_v3.model, "v3")
        and hasattr(b_v3.model, "spectrum")
        and hasattr(b_v3.model, "horizon")
    )
    rgb = torch.randint(0, 256, (2, 64, 64, 3), dtype=torch.uint8)
    _, z1, kp8_1, kp16_1, _, _, _ = v3.observe_v3(model.eval(), rgb)
    _, z2, kp8_2, kp16_2, _, _, _ = v3.observe_v3(b_v3.model, rgb)
    assert torch.allclose(z1, z2, atol=1e-5)
    assert torch.allclose(kp8_1, kp8_2, atol=1e-5)
    assert torch.allclose(kp16_1, kp16_2, atol=1e-5)


def test_djepa_decision_set_critic_permutation_equivariant():
    torch.manual_seed(7)
    critic = v3.DecisionSetCritic(latent=32, width=64, heads=4, depth=2).eval()
    b, k, d = 3, 12, 32
    p4 = torch.randn(b, k, d)
    p8 = torch.randn(b, k, d)
    p16 = torch.randn(b, k, d)
    zg = torch.randn(b, d)
    sc = torch.randn(b, k, 10)
    out = critic(p4, p8, p16, zg, sc)
    perm = torch.randperm(k)
    out_perm = critic(p4[:, perm], p8[:, perm], p16[:, perm], zg, sc[:, perm])
    assert torch.allclose(out[:, perm], out_perm, atol=1e-5)


def test_sigreg_distinguishes_collapse_from_isotropic():
    from experiments.multimodal import v3_loss

    g = torch.Generator().manual_seed(11)
    iso = torch.randn(256, 32, generator=g)
    collapsed = torch.randn(256, 1, generator=g).repeat(1, 32)
    l_iso = v3_loss.sigreg_loss(iso, n_slices=64, generator=g)
    l_col = v3_loss.sigreg_loss(collapsed, n_slices=64, generator=g)
    assert torch.isfinite(l_iso) and torch.isfinite(l_col)
    assert l_col.item() > 2.0 * l_iso.item()


def test_delta_fiber_memory_online_adaptation():
    torch.manual_seed(3)
    mem = v3.DeltaFiberMemory(latent=32, act_dim=8 * 16, key_dim=16).eval()
    st, ema = mem.init_latent_state(2, torch.device("cpu"))
    z = torch.nn.functional.normalize(torch.randn(2, 32), dim=-1)
    coeff = torch.randn(2, 8 * 16)
    mask = torch.ones(2, 16)
    true_res = torch.randn(2, 32) * 0.4
    # Before update, correction is zero (returns exact slow prediction)
    pred0 = mem.correct_latent(st, ema, z, coeff, mask, z)
    assert torch.allclose(pred0, z, atol=1e-5)
    # After repeated residual observations, fast-weight state learns the residual direction
    for _ in range(5):
        st, ema = mem.update_latent(st, ema, z, coeff, mask, true_res)
    pred1 = mem.correct_latent(st, ema, z, coeff, mask, z)
    tgt = torch.nn.functional.normalize(z + true_res, dim=-1)
    assert (pred1 * tgt).sum(-1).mean() > (pred0 * tgt).sum(-1).mean()


def test_v3_control_and_ajepa_losses_finite_and_backward():
    from experiments.multimodal import v3_loss

    model = _tiny_v3().train()
    g = torch.Generator().manual_seed(5)
    b = 8
    cur = torch.randint(0, 256, (b, 64, 64, 3), dtype=torch.uint8)
    f4 = torch.randint(0, 256, (b, 64, 64, 3), dtype=torch.uint8)
    f8 = torch.randint(0, 256, (b, 64, 64, 3), dtype=torch.uint8)
    f16 = torch.randint(0, 256, (b, 64, 64, 3), dtype=torch.uint8)
    des = torch.randint(0, 256, (b, 64, 64, 3), dtype=torch.uint8)
    p0 = torch.randn(b, 8, 2).clamp(-1, 1)
    p1 = torch.randn(b, 8, 2).clamp(-1, 1)
    loss, info = v3_loss.v3_control_objective(model, cur, f4, f8, f16, des, p0, p1, 16, g)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.v3.parameters())
    # A-JEPA masked spectrogram loss
    model.zero_grad(set_to_none=True)
    aud = Signal.now(torch.randint(0, 256, (b, 64, 64), dtype=torch.uint8))
    mem_a = model.observe({"audio": aud}, check=False)
    z_a = model.encoder.embed(mem_a)
    l_aj = v3_loss.ajepa_masked_loss(model, aud, z_a, g)
    assert torch.isfinite(l_aj)
    l_aj.backward()
    assert model.v3.audio_mask_pred[1].weight.grad is not None


def test_v3_fbjepa_policy_all_methods_shape_and_delta_memory():
    import numpy as np

    from experiments.multimodal.v3_eval import FBJepaPolicy

    model = _tiny_v3().eval()
    cur = np.random.randint(0, 256, (2, 64, 64, 3), dtype=np.uint8)
    goal = np.random.randint(0, 256, (2, 64, 64, 3), dtype=np.uint8)
    for method in ("v3_flow", "v3_djepa", "v3_h_djepa", "v2_guarded"):
        pol = FBJepaPolicy(model, method, k=8, steps=2)
        p1 = pol.plan(cur, goal, axes=2)
        p2 = pol.plan(cur, goal, axes=2)
        assert p1.shape == (2, 8, 2) and np.isfinite(p1).all() and np.max(np.abs(p1)) <= 1.0
        assert p2.shape == (2, 8, 2) and np.isfinite(p2).all()
