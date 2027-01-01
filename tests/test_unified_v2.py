"""Unit tests for Unified Fiber-JEPA v2 checkpoint compatibility across all 4 loaders."""

from __future__ import annotations

import torch

from fiber.multimodal import Config, FiberJEPA, Signal, load_checkpoint
from fiberjepa import horizon, spectrum, unified


def test_unified_v2_four_loader_compatibility(tmp_path):
    torch.manual_seed(0)
    base = FiberJEPA(Config(width=64, heads=4, depth=2, slots=6, decoder_depth=1, latent=32))
    base_count = sum(p.numel() for p in base.parameters())
    model = spectrum.add(base, slots=4, dim=32, fine_rgb=True)
    model = horizon.add(model, keypoints=8, hidden=64)
    ckpt = tmp_path / "fiber_v2.pt"
    torch.save(
        dict(
            format="fiber-multimodal-v1",
            step=0,
            steps=1,
            count=base_count,
            config=model.config.__dict__,
            normalization={},
            **unified.state(model),
        ),
        ckpt,
    )
    # 1. Core load_checkpoint() works cleanly
    b_core = load_checkpoint(ckpt)
    assert not hasattr(b_core.model, "spectrum") and not hasattr(b_core.model, "horizon")
    # 2. spectrum.load() works cleanly
    b_spec = spectrum.load(ckpt)
    assert hasattr(b_spec.model, "spectrum") and not hasattr(b_spec.model, "horizon")
    # 3. horizon.load() works cleanly
    b_hor = horizon.load(ckpt)
    assert hasattr(b_hor.model, "horizon") and not hasattr(b_hor.model, "spectrum")
    # 4. unified.load() loads both identically
    b_uni = unified.load(ckpt)
    assert hasattr(b_uni.model, "spectrum") and hasattr(b_uni.model, "horizon")
    rgb = Signal.now(torch.randint(0, 256, (2, 64, 64, 3), dtype=torch.uint8))
    mem1, fine1 = spectrum.observe_scene(b_spec.model, {"rgb": rgb})
    mem2, fine2 = spectrum.observe_scene(b_uni.model, {"rgb": rgb})
    assert torch.allclose(
        b_spec.model.spectrum.key(mem1, fine_rgb=fine1),
        b_uni.model.spectrum.key(mem2, fine_rgb=fine2),
        atol=1e-5,
    )
    _, _, kp1 = horizon.observe_with_kp(b_hor.model, rgb.values[:, 0])
    _, _, kp2 = horizon.observe_with_kp(b_uni.model, rgb.values[:, 0])
    assert torch.allclose(kp1, kp2, atol=1e-5)


def test_unified_v2_optimizer_groups():
    from experiments.multimodal import unified_v2_fit

    base = FiberJEPA(Config(width=64, heads=4, depth=2, slots=6, decoder_depth=1, latent=32))
    model = horizon.add(spectrum.add(base, slots=4, dim=32, fine_rgb=True), keypoints=8, hidden=64)
    opt = unified_v2_fit._make_optimizer(
        model, torch.device("cpu"), lr=1e-4, spec_mult=0.5, head_mult=4.0
    )
    mults = sorted({g["mult"] for g in opt.param_groups})
    assert mults == [0.5, 1.0, 4.0]
    total_opt_params = sum(p.numel() for g in opt.param_groups for p in g["params"])
    assert total_opt_params == sum(p.numel() for p in model.parameters())
