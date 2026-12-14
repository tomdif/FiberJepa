"""Large-gallery derivatives against the original dense training loss."""

import pytest
import torch
from torch.nn import functional as F

from experiments.multimodal import objective, spoken_objective
from fiber.multimodal import Config, FiberJEPA, Signal
from fiber.multimodal.training import paired
from fiber.multimodal.utterance import sentences


def fixture(n):
    torch.manual_seed(581)
    model = FiberJEPA(
        Config(
            width=48,
            depth=1,
            slots=3,
            latent=24,
            heads=3,
            temporal=True,
            paths="area",
            motion=True,
            stereo=True,
            response=True,
        )
    )
    signals = dict(
        rgb=Signal.now(torch.randint(256, (n, 64, 64, 3), dtype=torch.uint8)),
        text=sentences(["a very long caption. " * 6] + [str(i) for i in range(n - 1)]),
        audio=Signal(torch.randint(256, (n, 4, 64, 64), dtype=torch.uint8)),
    )
    return model, signals


@pytest.mark.parametrize("tile", [1, 4, 32])
@pytest.mark.parametrize("kind", ["random", "collapse", "mixed"])
def test_two_sided_scores_and_gradients(tile, kind):
    torch.manual_seed(738)
    raw = torch.randn(17, 8, 2)
    if kind == "collapse":
        # Exact one-hot products keep ties independent of matrix multiplication
        # shape. Near-ties can change the integer hit count across BLAS kernels.
        raw.zero_()
        raw[:, 0] = 1
    elif kind == "mixed":
        raw[:, :, 1] = raw[:, :, 0]
        raw[6] = raw[0]
    x, y = [F.normalize(t, dim=1).requires_grad_() for t in raw.unbind(2)]
    loss, correct, _ = objective.match(x, y)
    loss.backward()
    cache = torch.stack([x.detach(), y.detach()], dim=1)
    grad, values = paired._differentiate(cache, [(0, 1, 1.0, "positive")], tile, 0.07, None)
    torch.testing.assert_close(values["loss"], loss, atol=3e-6, rtol=1e-6)
    torch.testing.assert_close(grad[:, 0], x.grad, atol=3e-6, rtol=1e-5)
    torch.testing.assert_close(grad[:, 1], y.grad, atol=3e-6, rtol=1e-5)
    torch.testing.assert_close(values["positive"], correct)


@pytest.mark.parametrize("omit", ["rgb", "text", "audio"])
def test_cached_caption_objective_matches_end_to_end(omit):
    model, signals = fixture(7)
    original, stats = spoken_objective.batch(model, signals, omit=omit)
    original.backward()
    expected = {k: p.grad for k, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    actual = paired.backward_paired(model, signals, omit=omit, tile=3, microbatch=4)
    assert stats.keys() == actual.keys()
    for k in stats:
        torch.testing.assert_close(actual[k], stats[k], atol=5e-6, rtol=1e-5)
    diff, norm = 0.0, 0.0
    for name, p in model.named_parameters():
        if expected[name] is None:
            assert p.grad is None
        else:
            assert p.grad is not None
            diff += (p.grad - expected[name]).square().sum()
            norm += expected[name].square().sum()
    assert (diff / norm).sqrt() < 2e-5


def test_masked_numeric_and_text_pair():
    net, signals = fixture(5)
    times = torch.arange(-5.0, 1.0).expand(5, -1)
    measured = torch.randn(5, 6, 3)
    channels = torch.ones_like(measured, dtype=torch.bool)
    channels[:, 0, 0] = False
    observed = {"state": Signal(measured, times=times, channels=channels), "text": signals["text"]}
    first = paired.backward_paired(net, observed, tile=4, microbatch=3)
    net.zero_grad(set_to_none=True)
    measured[:, 0, 0] = float("nan")
    second = paired.backward_paired(net, observed, tile=3, microbatch=5)
    assert first.keys() == {"state_to_text", "text_to_state", "loss"}
    torch.testing.assert_close(first, second, atol=5e-6, rtol=1e-5)


def test_check_for_incomplete_positives_and_invalid_settings():
    model, signals = fixture(3)
    for options in [
        dict(microbatch=0),
        dict(omit="state"),
        dict(tile=-3),
        dict(temperature=float("nan")),
    ]:
        with pytest.raises(ValueError):
            paired.backward_paired(model, signals, **options)
    with torch.no_grad(), pytest.raises(ValueError, match="gradient mode"):
        paired.backward_paired(model, signals)
    signals["rgb"] = Signal(signals["rgb"].values, torch.tensor([[False], [True], [True]]))
    with pytest.raises(ValueError, match="missing"):
        paired.backward_paired(model, signals)


def sharded(rank, example):
    from datetime import timedelta

    import torch.distributed as dist

    from experiments.multimodal import distributed, gallery_parallel

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=example.as_uri(), timeout=timedelta(seconds=45)
    )
    try:
        model, signals = fixture(10)
        peer = gallery_parallel.Gather(distributed.Replicas(torch.device("cpu"), 2))
        loss, _ = spoken_objective.batch(model, signals, omit="text")
        loss.backward()
        active, expected = gallery_parallel.gradient(model)
        model.zero_grad(set_to_none=True)
        local = {k: paired._sample(v, slice(5 * rank, 5 * (rank + 1))) for k, v in signals.items()}
        actual = peer.backward(model, local, omit="text", microbatch=3, tile=4)
        names, observed = gallery_parallel.gradient(model)
        assert names == active
        assert (expected - observed).norm() / expected.norm() < 2e-5
        torch.testing.assert_close(actual["loss"], loss, atol=2e-6, rtol=2e-6)
        peer.replicas.check(observed.sum().item())
        with pytest.raises(ValueError, match="Clear"):
            peer.backward(model, local, omit="text", microbatch=3, tile=4)
        model.zero_grad(set_to_none=True)
        with pytest.raises(ValueError, match="disagree"):
            peer.backward(model, local, omit="text" if rank else "audio", microbatch=3, tile=4)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason="Gloo required",
)
def test_gradient_partitions_include_remote_targets(tmp_path, monkeypatch):
    import sys

    if sys.platform in ("linux", "darwin"):
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    torch.multiprocessing.spawn(sharded, args=(tmp_path / "exchange",), nprocs=2, join=True)
