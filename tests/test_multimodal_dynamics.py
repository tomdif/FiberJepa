"""Shared scalar forecasting, identity of generated samples and units."""

import torch

from experiments.multimodal import prior, processes
from fiber.multimodal.dynamics import STEPS, ScalarDynamics, describe


def sample():
    return processes.sample(17, torch.Generator().manual_seed(305), dimensions=4)


def test_sampling_and_loss_are_finite():
    first = sample()
    assert all(torch.equal(x, y) for x, y in zip(first, sample(), strict=True))
    x, valid, t, y = first
    assert x.shape == valid.shape == t.shape == (68, 64)
    assert y.shape == (68, 3) and valid[:, -2:].all() and not valid.all()
    assert t.max() == 0
    module = ScalarDynamics()
    loss, forecast, repeat = prior.draw_loss(
        module, 127, torch.Generator().manual_seed(15), torch.tensor(STEPS)
    )
    loss.backward()
    assert forecast.shape == repeat.shape == (3,)
    assert sum(p.numel() for p in module.parameters()) == 106369
    assert all(p.grad is not None and p.grad.isfinite().all() for p in module.parameters())


def test_units_mask_and_common_mapping():
    x, seen, t, _ = sample()
    model = ScalarDynamics()
    steps = torch.tensor([0, 1, 4, 8])
    base = model.changes(x, seen, t, steps)
    assert (base[:, 0] == 0).all()
    # Each coordinate can use a different positive unit conversion.
    slope = torch.linspace(0.3, 6, len(x))[:, None]
    intercept = torch.linspace(-4, 8, len(x))[:, None]
    z = (x * slope + intercept).masked_fill(~seen, float("nan"))
    actual = model.changes(z, seen, t.masked_fill(~seen, float("inf")), steps)
    torch.testing.assert_close(actual, slope * base, atol=2e-5, rtol=3e-4)
    ix = torch.arange(len(x) - 1, -1, -1)
    torch.testing.assert_close(model.changes(x[ix], seen[ix], t[ix], steps), base[ix])


def test_finite_gradients_even_after_sensor_loss():
    x, seen, t, _ = sample()
    x[0] = 7.2
    seen[1] = False
    seen[2, -1] = False
    t[3, -1] = -1
    seen[4, :-1] = False
    x.requires_grad_()
    _, scale = describe(x, seen, t)
    assert (scale[:5] == 0).all()
    m = ScalarDynamics()
    result = m.changes(x, seen, t, torch.tensor([1, 4, 8]))
    assert torch.isfinite(result).all() and (result[:5] == 0).all()
    result.sum().backward()
    assert torch.isfinite(x.grad).all() and (x.grad[~seen] == 0).all()
