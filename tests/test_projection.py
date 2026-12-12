"""Numerical tests for the finite-horizon response and its pseudoinverse."""

import numpy as np
import pytest
import torch

from fiber.anchor import Fiber, dct, fit_kernel
from fiberjepa.demo import experiment


def direct(kernel, history, actions):
    seq = torch.cat((history, actions), dim=-2)
    start = history.shape[-2]
    result = []
    for t in range(start, seq.shape[-2]):
        result.append(sum(seq[..., t - i, :] @ tap for i, tap in enumerate(kernel)))
    return torch.stack(result, dim=-2).cumsum(-2)


@pytest.mark.parametrize("taps,h,na,nz", [(1, 1, 2, 2), (1, 5, 2, 1), (3, 14, 2, 2), (4, 9, 5, 3)])
def test_closed_form_matches_causal_loop(taps, h, na, nz):
    kernel = torch.randn(taps, na, nz)
    response = Fiber(kernel.numpy(), h)
    history = torch.randn(2, 3, taps + 1, na)
    actions = torch.randn(2, 3, h, na)
    expected = direct(kernel, history, actions)
    torch.testing.assert_close(response.path(history, actions), expected, atol=1e-5, rtol=1e-5)
    endpoint = response.offset(history) + actions.flatten(-2) @ response.B
    torch.testing.assert_close(endpoint, expected[..., -1, :], atol=1e-5, rtol=1e-5)


def test_projection_is_idempotent_and_kills_endpoint_velocity():
    response = Fiber(torch.randn(3, 2, 2).numpy(), 11)
    actions = torch.randn(8, 11, 2, requires_grad=True)
    target = torch.randn(8, 2)
    plan = response.project(actions, target)
    torch.testing.assert_close(plan.flatten(-2) @ response.B, target, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(response.project(plan, target), plan)
    tangent = response.tangent(actions)
    torch.testing.assert_close(
        tangent.flatten(-2) @ response.B, torch.zeros_like(target), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(response.tangent(tangent), tangent)
    torch.testing.assert_close(
        response.tangent(plan - actions), torch.zeros_like(plan), atol=1e-5, rtol=0
    )
    plan.square().sum().backward()
    torch.testing.assert_close(actions.grad, 2 * response.tangent(plan.detach()))


def test_rank_deficiency_only_matches_the_reachable_component():
    response = Fiber(np.array([[[1.0, 0.0], [0.0, 0.0]]]), 3)
    initial = torch.tensor([[1.0, 2.0], [0.0, 3.0], [1.0, 7.0]])
    plan = response.project(initial, torch.tensor([3.0, 4.0]))
    torch.testing.assert_close(plan.flatten() @ response.B, torch.tensor([3.0, 0.0]))
    torch.testing.assert_close(plan[:, 1], initial[:, 1])


def test_box_constraints_can_make_the_requested_endpoint_infeasible():
    response = Fiber(np.eye(2)[None], 4)
    target = torch.tensor([[80.0, -90.0]])
    plan = response.project(torch.zeros(1, 4, 2), target, bound=0.5)
    torch.testing.assert_close(plan.abs(), torch.full_like(plan, 0.5))
    torch.testing.assert_close(plan.flatten(1) @ response.B, torch.tensor([[2.0, -2.0]]))


def test_response_fit_excludes_nonfinite_samples():
    rng = np.random.default_rng(19)
    control = rng.normal(size=(400, 2))
    kernel = rng.normal(size=(2, 2))
    positions = np.vstack((np.zeros(2), np.cumsum(control @ kernel, axis=0)))
    positions[35] = np.nan
    result = fit_kernel(positions, control, np.arange(len(control)), taps=1)
    np.testing.assert_allclose(result, kernel[None], atol=1e-6)
    with pytest.raises(ValueError, match="causal history"):
        fit_kernel(positions, control, np.arange(10), taps=3)
    with pytest.raises(ValueError, match="no valid"):
        fit_kernel(positions, control, np.array([35]), taps=1)


def test_dct_is_an_orthonormal_row_basis():
    basis = dct(25, 6)
    torch.testing.assert_close(basis @ basis.T, torch.eye(6))


def test_demo_constructs_distinct_feasible_paths():
    report = experiment()
    assert report["midpoint_separation"] > 4
    assert report["max_endpoint_error"] < 1e-5
    assert report["max_abs_action"] <= 1
