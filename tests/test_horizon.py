"""Unit tests for Fiber-INTACT-Horizon (spatial keypoints, flow fiber actor, quantile critic)."""

from dataclasses import asdict

import torch

from experiments.multimodal import horizon_fit
from fiber.multimodal import Config, FiberJEPA, load_checkpoint
from fiberjepa import horizon


def tiny_model():
    c = Config(width=64, heads=4, depth=1, slots=6, latent=32, response=True, stereo=True)
    return horizon.add(FiberJEPA(c), keypoints=8, hidden=64)


def test_fiber_basis_roundtrip_and_checkpoint_compat(tmp_path):
    net = tiny_model()
    h = net.horizon
    plan = torch.randn(4, 8, h.channels).clamp(-1, 1)
    coeff = h.to_coeff(plan)
    back = h.from_coeff(coeff)
    torch.testing.assert_close(back, plan, atol=1e-5, rtol=0)

    f = tmp_path / "horizon.pt"
    packet = dict(
        format="fiber-multimodal-v1",
        config=asdict(net.config),
        normalization={},
        step=1,
        steps=2,
        count=sum(p.numel() for p in net.parameters())
        - sum(p.numel() for p in net.horizon.parameters()),
        **horizon.state(net),
    )
    torch.save(packet, f)
    loaded = horizon.load(f)
    ordinary = load_checkpoint(f)
    assert loaded.info["count"] == sum(p.numel() for p in net.parameters())
    assert loaded.info["base_count"] == ordinary.info["count"]
    for k, w in net.state_dict().items():
        torch.testing.assert_close(w, loaded.model.state_dict()[k])


def test_horizon_objective_and_sampling():
    net = tiny_model()
    g = torch.Generator().manual_seed(7)
    cur = torch.randint(0, 256, (8, 64, 64, 3), dtype=torch.uint8)
    f8 = torch.randint(0, 256, (8, 64, 64, 3), dtype=torch.uint8)
    f16 = torch.randint(0, 256, (8, 64, 64, 3), dtype=torch.uint8)
    des = torch.randint(0, 256, (8, 64, 64, 3), dtype=torch.uint8)
    p0 = torch.randn(8, 8, 2).clamp(-1, 1)
    p1 = torch.randn(8, 8, 2).clamp(-1, 1)
    loss, info = horizon_fit.horizon_objective(net, cur, f8, f16, des, p0, p1, 24, g)
    net.zero_grad()
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(v) for v in info.values())
    assert net.horizon.kp.proj.weight.grad.norm() > 0
    assert net.horizon.flow_out[-1].weight.grad.norm() > 0
    assert net.horizon.critic[-1].weight.grad.norm() > 0

    net.eval()
    mem0, z0, kp0 = horizon.observe_with_kp(net, cur[:2])
    memg, zg, kpg = horizon.observe_with_kp(net, des[:2])
    mask = torch.zeros(2, net.horizon.channels)
    mask[:, :2] = 1.0
    ctx = net.horizon.context(z0, zg, mem0.slots, memg.slots, kp0, kpg, mask)
    plans = net.horizon.sample_plans(ctx, axes=2, k=8, steps=4)
    assert plans.shape == (2, 8, 8, 2) and torch.isfinite(plans).all()
