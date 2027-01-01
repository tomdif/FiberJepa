"""Tests for Spectrum-JEPA v2 multi-slot scene geometry, 8x8 visual pyramid, and loss."""

from __future__ import annotations

import torch

from experiments.multimodal import spectrum_loss
from fiber.multimodal import Config, FiberJEPA, Signal, load_checkpoint
from fiberjepa import spectrum


def _tiny_model():
    cfg = Config(width=64, heads=4, depth=2, slots=6, decoder_depth=1, latent=32)
    return FiberJEPA(cfg)


def test_maxsim_properties():
    torch.manual_seed(0)
    a = torch.nn.functional.normalize(torch.randn(5, 4, 16), dim=-1)
    b = torch.nn.functional.normalize(torch.randn(7, 4, 16), dim=-1)
    s_ab = spectrum.maxsim(a, b)
    s_ba = spectrum.maxsim(b, a)
    assert s_ab.shape == (5, 7)
    assert torch.allclose(s_ab, s_ba.T, atol=1e-5)
    diag = spectrum.maxsim(a, a).diagonal()
    assert torch.allclose(diag, torch.ones_like(diag), atol=1e-5)
    # Permuting slots leaves MaxSim invariant
    perm = a[:, [2, 0, 3, 1], :]
    assert torch.allclose(spectrum.maxsim(perm, b), s_ab, atol=1e-5)


def test_spectrum_v2_pyramid_and_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(1)
    model = spectrum.add(_tiny_model(), slots=4, dim=32, fine_rgb=True)
    rgb = Signal.now(torch.randint(0, 256, (3, 64, 64, 3), dtype=torch.uint8))
    mem, fine = spectrum.observe_scene(model, {"rgb": rgb})
    assert fine is not None and fine.shape == (3, 64, 64)
    k_sc = model.spectrum.key(mem, fine_rgb=fine)
    p_sc = model.spectrum.predict(mem, "text", fine_rgb=fine)
    assert k_sc.shape == (3, 4, 32)
    assert p_sc.shape == (3, 4, 32)
    assert torch.allclose(k_sc.norm(dim=-1), torch.ones(3, 4), atol=1e-5)

    # Save compatible checkpoint & reload both with load_checkpoint() and spectrum.load()
    ckpt = tmp_path / "spec.pt"
    base_m = _tiny_model()
    base_count = sum(p.numel() for p in base_m.parameters())
    payload = dict(
        format="fiber-multimodal-v1",
        step=0,
        steps=1,
        count=base_count,
        config=model.config.__dict__,
        calibration={},
        normalization={},
        **spectrum.state(model),
    )
    torch.save(payload, ckpt)
    base = load_checkpoint(ckpt)
    assert not hasattr(base.model, "spectrum")
    loaded = spectrum.load(ckpt)
    mem2, fine2 = spectrum.observe_scene(loaded.model, {"rgb": rgb})
    assert torch.allclose(loaded.model.spectrum.key(mem2, fine_rgb=fine2), k_sc, atol=1e-5)


def test_spectrum_v2_loss_and_grad_protection():
    torch.manual_seed(2)
    model = spectrum.add(_tiny_model(), slots=4, dim=32, fine_rgb=True)
    b = 8
    signals = {
        "rgb": Signal.now(torch.randint(0, 256, (b, 64, 64, 3), dtype=torch.uint8)),
        "text": Signal.now(torch.randint(1, 120, (b, 64), dtype=torch.long)),
        "audio": Signal.now(torch.randint(0, 256, (b, 64, 64), dtype=torch.uint8)),
    }
    rgb2 = Signal.now(torch.randint(0, 256, (b, 64, 64, 3), dtype=torch.uint8))
    extra = (
        Signal.now(torch.randint(1, 120, (b, 64), dtype=torch.long)),
        Signal.now(torch.randint(0, 256, (b, 64, 64), dtype=torch.uint8)),
        torch.arange(b),
    )
    loss, info = spectrum_loss.caption(model, (signals, rgb2, extra), omit="rgb", rule="m4_pyr_ssl")
    assert torch.isfinite(loss)
    assert info["erank_sc"] > 1.0 and info["erank_ex"] > 1.0
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.spectrum.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoder.parameters())


def test_cov_penalty_penalizes_rank1():
    torch.manual_seed(3)
    # Rank-1 collapsed unit vectors must get a large penalty
    u = torch.nn.functional.normalize(torch.randn(1, 32), dim=-1).expand(64, 32)
    iso = torch.nn.functional.normalize(torch.randn(64, 32), dim=-1)
    assert spectrum_loss.cov_penalty(u) > spectrum_loss.cov_penalty(iso) + 0.5
