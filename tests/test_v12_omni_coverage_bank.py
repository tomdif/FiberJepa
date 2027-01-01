import torch

from experiments.multimodal import omni_v12_coverage_bank as method


def test_nearest_preserves_anchors_and_brake():
    torch.manual_seed(177)
    a = torch.randn(40, 13)
    a[32:] = a[:8]
    k = method.thin(a)
    assert torch.equal(k, torch.arange(32))
    a[39] = torch.randn(13)
    a[8] = a[18]
    assert 8 not in method.thin(a) and 18 in method.thin(a)
    k = method.thin(a * 0)
    assert len(k) == len(set(k.tolist())) == 32 and {0, 1, 18}.issubset(k.tolist())


def test_independent_oracle():
    torch.manual_seed(861)
    for dim in [1, 9, 128]:
        a = torch.randn(40, dim)
        k = method.thin(a).tolist()
        b = list(range(40))
        for _ in range(8):
            _, i, j = min(
                (float((a[i] - a[j]).square().sum()), i, j)
                for i in b
                for j in b
                if i < j and not {i, j}.issubset([0, 1, 18])
            )
            b.remove(i if j in [0, 1, 18] else j)
        assert k == b


def test_select_masks_and_never_mutates_open():
    torch.manual_seed(68441)
    pool = method.base.pool
    samples = torch.randn(16, 8, 4, 8).clamp(-1, 1)
    mask = torch.arange(8) < 3
    args = (samples, torch.randn(4, 8), mask, torch.randn(4, 2, 8))
    u, tail = pool(*args)
    primary = torch.cat((u[:, None], tail), 1)
    paths = torch.cat([primary, method.speed.bank("tempo", primary)])

    def encode(a, b):
        assert a.shape == (160, 4, 8) and b.shape == (160, 8)
        assert b.eq(mask).all()
        return a.flatten(1)

    raw = None
    for kind in method.KINDS:
        x, k = method.select(pool, *args, kind, encode)
        assert torch.equal(x, paths[k])
        assert torch.count_nonzero(x[..., 3:]) == 0
        assert k.diff().min() > 0 and len(k) == 32
        if kind == "raw":
            raw = k
        if kind == "latent":
            assert torch.equal(raw, k)
        if kind == "open":
            assert torch.equal(primary, x)
    assert torch.equal(method.coordinates(paths, "integral"), paths.flatten(1, 2).cumsum(1).flatten(1))
