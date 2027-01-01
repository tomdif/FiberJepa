"""Unit tests for Universal Fiber-JEPA v4 (Omni-Fiber-JEPA) architecture & checkpointing."""

from __future__ import annotations

from pathlib import Path

import torch

from fiber.multimodal import load_checkpoint
from fiberjepa import omni_v4, v3


def test_dct_basis_orthonormal():
    b = omni_v4.dct_basis(24)
    eye = b.T @ b
    assert torch.allclose(eye, torch.eye(24), atol=1e-5)


def test_decode_fiber_text_roundtrip():
    phrases = ["a dog running on grass", "red bus near building", ""]
    arr = torch.zeros((3, 2, 32), dtype=torch.long)
    for i, s in enumerate(phrases):
        raw = s.encode("utf-8")
        if raw:
            arr[i, 0, : len(raw)] = torch.tensor([b + 1 for b in raw], dtype=torch.long)
    decoded = omni_v4.decode_fiber_text_signal(arr)
    assert decoded == phrases


def test_omni_v4_modules_and_shapes():
    cfg = omni_v4.OmniConfig(world_depth=2, ground_depth=1, flow_depth=2)
    m = omni_v4.OmniV4Module(cfg)
    d_p = torch.randn(2, 256, 768)
    p = m.vision_disreg.encode_patches(d_p)
    rec = m.vision_disreg.decode_patches(p)
    assert p.shape == (2, 256, cfg.patch_dim)
    assert rec.shape == (2, 256, 768)

    p8 = omni_v4.OmniGrounding.patches16_to_8(d_p)
    assert p8.shape == (2, 64, 768)
    kv, sv = m.grounding.encode_vision_feats(torch.randn(2, 768), p8)
    ka, sa = m.grounding.encode_audio_feats(
        torch.randn(2, 13, 768), torch.randn(2, 32, 768), torch.randn(2, 32, 768)
    )
    kt, st = m.grounding.encode_text_feats(torch.randn(2, 13, 768), torch.randn(2, 24, 768))
    km, sm = m.grounding.mel_enc(torch.randint(0, 255, (2, 4, 64, 64), dtype=torch.uint8))
    kf = m.grounding.fuse_modalities({"audio": (ka, sa), "text": (kt, st)}, "rgb")
    for k in (kv, ka, kt, km, kf):
        assert k.shape == (2, cfg.ground_dim)
        assert torch.allclose(k.norm(dim=-1), torch.ones(2), atol=1e-4)
    for sl in (sv, sa, st, sm):
        assert sl.shape == (2, cfg.ground_slots, cfg.ground_dim)
    ms = omni_v4.OmniGrounding.maxsim_matrix(sv, st)
    assert ms.shape == (2, 2)

    mask = torch.zeros(2, cfg.action_channels)
    mask[0, :2] = 1.0
    mask[1, :5] = 1.0
    act = torch.randn(2, 6, 4, cfg.action_channels).clamp(-1, 1)
    pred = m.world.rollout(p, torch.zeros_like(p), act, mask)
    assert pred.shape == (2, 6, 256, cfg.patch_dim)

    ctx = m.flow.encode_context(p, pred[:, -1], torch.zeros_like(p), mask, torch.tensor([1.0, 0.5]))
    samp = m.flow.sample(ctx, mask, k=4, steps=2)
    assert samp.shape == (2, 4, 6, 4, cfg.action_channels)
    # Inactive actuator channels strictly zero
    assert (samp[0, :, :, :, 2:] == 0).all()
    assert (samp[1, :, :, :, 5:] == 0).all()

    dist, rlog = m.critic.distance(p, pred[:, -1])
    assert dist.shape == (2,) and (dist >= 0).all()
    assert rlog.shape == (2,)


def test_omni_v4_save_and_backward_compatible_load(tmp_path: Path):
    base = Path("models/multimodal/fiber_v3_s0.pt")
    if not base.exists():
        return
    bundle = v3.load(base, device="cpu")
    cfg = omni_v4.OmniConfig(world_depth=2, ground_depth=1, flow_depth=2)
    omni_v4.attach_omni(bundle.model, cfg)
    out = tmp_path / "omni_test.pt"
    sha = omni_v4.save(out, bundle.model, base, meta={"unit_test": True})
    b1 = load_checkpoint(out, sha256=sha, device="cpu")
    b3 = v3.load(out, sha256=sha, device="cpu")
    b4 = omni_v4.load(out, sha256=sha, device="cpu")
    assert b1.info["sha256"] == b3.info["sha256"] == b4.info["sha256"] == sha
    assert hasattr(b4.model, "omni") and hasattr(b4.model, "v3")
