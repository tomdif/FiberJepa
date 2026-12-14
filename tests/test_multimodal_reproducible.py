"""A restart must identify the exact runtime and the most recent local snapshot."""

from types import SimpleNamespace

import pytest
import torch

from experiments.multimodal import reproducible as run


def trial(tmp_path):
    args = SimpleNamespace(name="trial", work=tmp_path, resume=False, sha256="a" * 64)
    return (
        args,
        run.environment(torch.device("cpu")),
        tmp_path / "trial.pt",
        tmp_path / "trial.strict.json",
    )


def test_recovery_receipts(tmp_path):
    args, info, state, stamp = trial(tmp_path)
    assert not run.recover(args, info)
    run.stamp(stamp, dict(runtime=info, events=[]))
    assert not run.recover(args, info)
    torch.save(dict(steps=104, config=dict(parent=args.sha256)), state)
    sha = run.digest(state)
    events = [dict(step=104, planned=True, snapshot=sha)]
    run.stamp(stamp, dict(runtime=info, step=104, snapshot=sha, events=events))
    with pytest.raises(ValueError, match="State exists"):
        run.recover(args, info)
    args.resume = True
    assert run.recover(args, info) == events
    with pytest.raises(ValueError, match="environment changed"):
        run.recover(args, dict(info, attention="other"))
    torch.save(dict(steps=104, config=dict(parent=args.sha256), different=True), state)
    with pytest.raises(ValueError, match="Unexpected restart"):
        run.recover(args, info)


def test_restart_after_atomic_checkpoint(tmp_path):
    args, info, state, stamp = trial(tmp_path)
    args.resume = True
    torch.save(dict(steps=52, config=dict(parent=args.sha256)), state)
    with pytest.raises(ValueError, match="matching state"):
        run.recover(args, info)
    run.stamp(stamp, dict(runtime=info, events=[]))
    assert run.recover(args, info) == [dict(step=52, planned=False, snapshot=run.digest(state))]
    args.sha256 = "b" * 64
    with pytest.raises(ValueError, match="Unexpected restart"):
        run.recover(args, info)


def test_strict_cuda_setting_is_explicit(monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    with pytest.raises(ValueError, match="CUBLAS_WORKSPACE_CONFIG"):
        run.environment(torch.device("cuda"))
