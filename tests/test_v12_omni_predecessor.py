import torch
from torch.nn import functional as F

from experiments.multimodal import omni_v12_meet as meet
from experiments.multimodal import omni_v12_predecessor as reverse


def test_commands_involution():
    u = torch.randn(3, 4, 8)
    a = reverse.command(u)
    assert torch.equal(a[:, 0], -u[:, -1])
    assert torch.equal(reverse.command(a), u)


def test_no_preceding_state_leak():
    s = torch.randn(10, 11, 4, 9)
    u = torch.randn(10, 10, 4, 8)
    mask = torch.ones(10, 8)
    t = torch.arange(10)

    def extract():
        return reverse.training_pairs(s, u, mask, t, t, (t + 2) % 10, t != 4)

    a = extract()
    s[t, t] += 777
    b = extract()
    for j in (0, 1, 3, 4, 5):
        assert torch.equal(a[j], b[j])
    assert not torch.equal(a[2], b[2])
    assert (a[1][[4, 9]] == 0).all()
    assert torch.equal(a[1][0], s[0, 1] - s[0, 2])
    assert torch.equal(a[4][9], u[9, 1])


def test_ordering_gradients_and_stationary_inputs():
    left = torch.ones(3, 4, 2)
    right = left + 1.0
    matched = (left * 0.9).requires_grad_()
    alt = (left * 0.5).requires_grad_()
    u = torch.ones(3, 4, 8)
    ok, v = reverse.objective(right, left, matched, alt, u, -u)
    bad, _ = reverse.objective(right, left, alt, matched, u, -u)
    assert ok < bad and v[1] < v[3]
    ok.backward()
    assert (matched.grad < 0).all() and (alt.grad > 0).all()
    equal, x = reverse.objective(left, left, left, left, u, u)
    assert equal == 0 and x.isfinite().all()


class Echo:
    def step_twin(self, now, vel, u, mask):
        assert torch.equal(vel, torch.zeros_like(now))
        change = (u * mask[:, None]).mean(1)[:, None]
        return now + change, now + change


def test_meeting_at_correct_predecessor():
    goal = F.layer_norm(torch.randn(1, 4, 8), (8,))
    z = goal.clone()
    a = torch.randn(4, 4, 4, 8)
    mask = torch.ones(1, 8)
    a[:, 0] = 0.0
    states = F.layer_norm(goal - a.mean(2)[:, :, None], (8,))
    pred = torch.cat((states[:, 1:], goal[None].expand(4, -1, -1, -1)), 1)
    p, b = meet.both(z, goal, pred, a, mask, Echo(), "meet")
    f, u = meet.both(z, goal, pred, a, mask, Echo(), "shuffled")
    assert torch.equal(f, p) and b.max() < 1.0e-7 and u.max() > 0.01
    assert p[:, -1].max() == 0
    assert torch.isfinite(meet.score(Echo(), z, goal, pred, torch.zeros(4), a, mask, "meet")).all()
