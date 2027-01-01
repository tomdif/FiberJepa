"""Domain-free actor transfer, action weighting and frozen reference invariants."""

import ast
import importlib.util
from pathlib import Path

import pytest
import torch

from experiments.multimodal import omni_v12_foundation_actor as actor

bench = pytest.mark.skipif(
    any(importlib.util.find_spec(k) is None for k in ["h5py", "hdf5plugin", "omegaconf"]),
    reason="requires benchmark replay readers",
)


@pytest.mark.parametrize("horizon", [2, 3, 6, 8])
@pytest.mark.parametrize("axes", [2, 5, 8])
def test_action_support_and_control(axes, horizon):
    rng = torch.Generator().manual_seed(167)

    def draw(*shape):
        x = torch.rand(*shape, 8, generator=rng) * 2 - 1
        x[..., axes:] = 0.0
        return x

    flow = draw(3, 7, horizon, 4)
    extra = draw(3, 19, horizon, 4)
    prev = draw(3, 4)
    orig = [x.clone() for x in [extra, flow, prev]]

    def apply(kind, age=8):
        return actor.revise(extra, flow, prev, kind, torch.tensor([True, False, False]), age)

    ref = apply("reference")
    bank = apply("cycles")
    late = apply("rescue")
    assert torch.equal(ref, extra) and torch.equal(late[:1], bank[:1]) and torch.equal(late[1:], ref[1:])
    assert torch.equal(apply("rescue", age=24), bank)
    assert bank.shape == ref.shape and not torch.equal(bank, ref)
    assert torch.isfinite(bank).all() and bank.abs().amax() <= 1.0 and not bank[..., axes:].any()
    ctrl = apply("control")
    assert torch.equal(bank.flatten(2, 3).sort(2).values, ctrl.flatten(2, 3).sort(2).values)
    assert all(torch.equal(x, y) for x, y in zip(orig, [extra, flow, prev]))
    # A signed relabeling of motors must preserve proposal order.
    perm = torch.randperm(8, generator=rng)
    signs = torch.tensor([-1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0])

    def swap(x):
        return x[..., perm] * signs

    torch.testing.assert_close(
        actor.pulses(swap(flow), swap(extra), swap(prev)), swap(bank), rtol=2.0e-5, atol=2.0e-6
    )


def test_reference_plan_identical_except_intervention_and_fixed_budget():
    # Compare syntax without importing heavyweight evaluation dependencies.
    path = Path(actor.__file__)

    def plan(f):
        module = ast.parse(f.read_text())
        return next(fn for fn in ast.walk(module) if isinstance(fn, ast.FunctionDef) and fn.name == "plan")

    base = plan(path.with_name("omni_v5_eval_world.py"))
    target = plan(path)
    removed = []

    class Clean(ast.NodeTransformer):
        def visit_Assign(self, node):
            if (
                isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "revise"
            ):
                removed.append(node)
                return None
            return self.generic_visit(node)

        def visit_Attribute(self, node):
            if ast.unparse(node) == "goal_run.BUDGET":
                return ast.Constant(50)
            return self.generic_visit(node)

    assert ast.dump(Clean().visit(base)) == ast.dump(Clean().visit(target))
    assert len(removed) == 1
    assert not (
        {"task", "domain", "env", "case", "seed"}
        & {i.id for i in ast.walk(target) if isinstance(i, ast.Name)}
    )


@bench
def test_action_negatives_stay_within_each_replay():
    from experiments.multimodal import omni_v12_shared_rgb as shared

    x = torch.arange(128).reshape(128, 1, 1)
    out = shared.candidates(x, 32)
    assert out.shape == (128, 4, 1, 1) and torch.equal(out[:, 0], x)
    assert torch.equal(out // 32, (x // 32)[:, None].expand_as(out))
    assert not torch.any(out.sort(1).values.diff(dim=1) == 0)
    assert shared.pad(x.expand(128, 5, 2)).shape == (128, 5, 5)


@bench
def test_integral_loss_is_equivariant_to_action_units_and_source_order():
    from experiments.multimodal import omni_v12_integral as u

    rng = torch.Generator().manual_seed(127)
    a, b = [torch.rand(128, 5, 5, generator=rng) for _ in range(2)]
    a[:96, :, 2:] = 0.0
    b[:96, :, 2:] = 0.0
    scale = torch.tensor([0.3, 1.1, 0.6, 1.2, 2.0])

    def score(x, y):
        return u.cost(x, y, "integral")

    torch.testing.assert_close(score(a, b), score(a * scale, b * scale))
    torch.testing.assert_close(score(a, b), score(a.roll(32, 0), b.roll(32, 0)))
    assert score(b, b) == 0
    a.requires_grad_(True)
    score(a, b).backward()
    assert torch.isfinite(a.grad).all() and not a.grad[:96, :, 2:].any()
    assert (a.grad.view(4, -1).abs().sum(1) > 0).all()
