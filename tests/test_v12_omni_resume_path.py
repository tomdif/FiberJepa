import torch

from experiments.multimodal import omni_v12_resume_path as p


def test_resume_time():
    for j in range(4):
        e = torch.arange(4).sub(j).square()
        assert p.position("open", e) is None
        assert p.position("shift", e) == 1
        assert p.position("resume", e) == j
        assert p.position("mirror", e) == 3 - j
    assert p.position("resume", torch.ones(4)) == 0


def test_suffix():
    x = torch.arange(128).reshape(4, 4, 8)
    t = x.clone()
    for j in range(4):
        y = p.candidate(x, j)
        assert torch.equal(y[: 4 - j], x[j:])
        assert not y[4 - j :].any()
        assert torch.equal(t, x)


def test_duplicate_only_drops_one_from_flow():
    torch.manual_seed(200)
    x = torch.randn(32, 4, 4, 8)
    x[17:] = x[0]
    x[12] = x[3]
    assert p.redundant(x) == 12
    assert p.redundant(torch.zeros_like(x)) == 1
    x = x * torch.tensor([1, 1, 1, 1, 0, 0, 0, 0])
    assert p.redundant(x) == 12
