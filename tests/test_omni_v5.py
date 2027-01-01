"""Unit tests for Universal Fiber-JEPA v5 (Omni-Fiber-JEPA v5) architecture & checkpointing."""

from __future__ import annotations

from pathlib import Path

import torch

from fiber.multimodal import load_checkpoint
from fiberjepa import omni_v5, v3


def test_omni_v5_modules_and_twin_uncertainty():
    cfg = omni_v5.OmniV5Config(world_depth=2, ground_depth=1, ctf_depth=1, flow_depth=1)
    m = omni_v5.OmniV5Module(cfg)
    d_p = torch.randn(2, 256, 1024)
    p = m.vision_disreg.encode_patches(d_p)
    rec = m.vision_disreg.decode_patches(p)
    assert p.shape == (2, 256, cfg.patch_dim)
    assert rec.shape == (2, 256, 1024)
    # Manifold lock check: every patch vector has unit variance & zero mean!
    assert torch.allclose(p.mean(-1), torch.zeros(2, 256), atol=1e-4)
    assert torch.allclose(p.var(-1, unbiased=False), torch.ones(2, 256), atol=1e-3)

    p8 = omni_v5.OmniGroundingV5.patches16_to_8(d_p)
    kv, sv, tv = m.grounding.encode_vision_feats(torch.randn(2, 4, 1024), p8)
    ka, sa, ta = m.grounding.encode_audio_feats(
        torch.randn(2, 25, 1024), torch.randn(2, 48, 1024), torch.randn(2, 48, 1024)
    )
    kt, st, tt = m.grounding.encode_text_feats(torch.randn(2, 25, 1024), torch.randn(2, 32, 1024))
    assert kv.shape == ka.shape == kt.shape == (2, 512)
    assert sv.shape == sa.shape == st.shape == (2, 12, 512)
    ctf_va = m.grounding.ctf.score_pairs(tv, ta)
    ctf_vt = m.grounding.ctf.score_pairs(tv, tt)
    assert ctf_va.shape == ctf_vt.shape == (2,)

    mask = torch.zeros(2, cfg.action_channels)
    mask[0, :2] = 1.0
    mask[1, :5] = 1.0
    act = torch.randn(2, 8, 4, cfg.action_channels).clamp(-1, 1)
    pm, pa, pb = m.world.rollout_twin(p, torch.zeros_like(p), act, mask)
    assert pm.shape == pa.shape == pb.shape == (2, 8, 256, cfg.patch_dim)

    ctx = m.flow.encode_context(p, pm[:, -1], torch.zeros_like(p), mask, torch.tensor([1.0, 0.5]))
    samp = m.flow.sample(ctx, mask, k=4, steps=2)
    assert samp.shape == (2, 4, 8, 4, cfg.action_channels)
    assert (samp[0, :, :, :, 2:] == 0).all()

    sens = m.sensor(torch.randn(2, 32, 6))
    assert sens.shape == (2, 512)

    m.geom.set_palette(torch.linspace(10, 240, 24 * 3).reshape(24, 3))
    assert m.geom.is_calibrated()
    g_meas = m.geom.measure_rgb(torch.randint(0, 256, (2, 224, 224, 3), dtype=torch.uint8))
    g_pred = m.geom(p)
    assert g_meas.shape == g_pred.shape == (2, 192)
    assert torch.isfinite(g_meas).all() and torch.isfinite(g_pred).all()


def test_omni_v5_save_load_roundtrip(tmp_path: Path):
    base = Path("models/multimodal/fiber_v3_s0.pt")
    if not base.exists():
        return
    bundle = v3.load(base, device="cpu")
    cfg = omni_v5.OmniV5Config(world_depth=2, ground_depth=1, ctf_depth=1, flow_depth=1)
    omni_v5.attach_omni_v5(bundle.model, cfg)
    out = tmp_path / "omni5_test.pt"
    sha = omni_v5.save(out, bundle.model, base, meta={"v5_test": True})
    b1 = load_checkpoint(out, sha256=sha, device="cpu")
    b3 = v3.load(out, sha256=sha, device="cpu")
    b5 = omni_v5.load(out, sha256=sha, device="cpu")
    assert b1.info["sha256"] == b3.info["sha256"] == b5.info["sha256"] == sha
    assert hasattr(b5.model, "omni5")


def test_v5_queue_clock_and_so3_invariants():
    import numpy as np

    from experiments.multimodal.omni_v5_fit_grounding import (
        MomentumQueue,
        queued_multipos_image_caption_infonce,
    )
    from experiments.multimodal.omni_v5_fit_sensors import _imu_to_8ch, _random_so3
    from experiments.multimodal.omni_v5_unify_and_eval import _zscore_frames

    # 1. MomentumQueue ring wrap-around + exact false-negative masking
    q = MomentumQueue(size=6, dim=16, device=torch.device("cpu"))
    kv = torch.nn.functional.normalize(torch.randn(4, 16), dim=-1)
    ka1 = torch.nn.functional.normalize(torch.randn(4, 16), dim=-1)
    ka2 = torch.nn.functional.normalize(torch.randn(4, 16), dim=-1)
    ids = torch.tensor([10, 20, 30, 40])
    q.enqueue(kv, ka1, ka2, ids)
    q.enqueue(kv, ka1, ka2, torch.tensor([50, 60, 10, 20]))
    assert q.filled == 6 and q.ptr == 2
    loss = queued_multipos_image_caption_infonce(
        kv, ka1, ka2, ids, q.vis, q.aud, q.ids, q.filled, torch.tensor(10.0)
    )
    assert torch.isfinite(loss) and loss.item() > 0.0

    # 2. _random_so3 produces proper orthogonal rotation matrices (R^T R = I, det = +1)
    r = _random_so3(8, torch.device("cpu"))
    eye = torch.eye(3).expand(8, 3, 3)
    assert torch.allclose(r.transpose(-1, -2) @ r, eye, atol=1e-4)
    assert torch.allclose(torch.det(r), torch.ones(8), atol=1e-4)
    x8 = _imu_to_8ch(torch.randn(3, 64, 6))
    assert x8.shape == (3, 64, 8)

    # 3. _zscore_frames cancels exact affine flicker gain+offset
    rng = np.random.default_rng(0)
    base_fr = rng.integers(40, 200, size=(2, 4, 64, 64, 3), dtype=np.uint8)
    flick_fr = np.clip(
        np.round((base_fr.astype(np.float32) - 128.0) * 1.15 + 136.0), 0, 255
    ).astype(np.uint8)
    z1 = _zscore_frames(base_fr).astype(np.float32)
    z2 = _zscore_frames(flick_fr).astype(np.float32)
    assert np.abs(z1 - z2).mean() < 1.5

    # 4. End-to-end evaluate_retrieval_v5 with eval_ctf=True + spoken_eval.hits (zero runtime bugs!)
    from types import SimpleNamespace

    from experiments.multimodal.omni_v5_fit_grounding import evaluate_retrieval_v5

    cfg = omni_v5.OmniV5Config(world_depth=1, ground_depth=1, ctf_depth=1, flow_depth=1)
    gr = omni_v5.OmniGroundingV5(cfg).eval()
    n_img, n_cap = 12, 24
    owner = np.repeat(np.arange(n_img, dtype=np.int32), 2)
    fake_ds = SimpleNamespace(
        n_images=n_img,
        n_caps=n_cap,
        owner=owner,
        shared=np.zeros(n_cap, dtype=np.int32),
        phrase=np.arange(n_cap, dtype=np.int32),
        vis_cls4=rng.standard_normal((n_img, 4, 1024)).astype(np.float16),
        vis_p8=rng.standard_normal((n_img, 64, 1024)).astype(np.float16),
        txt_layers=rng.standard_normal((n_cap, 25, 1024)).astype(np.float16),
        txt_seq=rng.standard_normal((n_cap, 32, 1024)).astype(np.float16),
        aud_layers=rng.standard_normal((n_cap, 25, 1024)).astype(np.float16),
        aud_mid=rng.standard_normal((n_cap, 48, 1024)).astype(np.float16),
        aud_top=rng.standard_normal((n_cap, 48, 1024)).astype(np.float16),
        mel=rng.integers(0, 256, size=(n_cap, 8, 64, 64), dtype=np.uint8),
    )
    res = evaluate_retrieval_v5(
        gr,
        fake_ds,
        torch.device("cpu"),
        batch=8,
        block=8,
        eval_maxsim=True,
        eval_ctf=True,
        ctf_top_k=6,
        eval_mel=True,
    )
    for key in ("single_vec", "blend_maxsim", "omni_ctf", "mel_fallback"):
        assert key in res and "audio_to_rgb" in res[key]
