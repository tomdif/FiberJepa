"""A distributed update sees complete groups and averages before clipping."""

import json
import sys
from datetime import timedelta

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from experiments.multimodal import audit, parallel_check, shear, train
from experiments.multimodal import distributed as d
from experiments.multimodal.download import digest
from experiments.multimodal.robot_data import store
from fiber.multimodal import load_checkpoint


def fixture(root):
    rng = np.random.default_rng(458)
    for key, arr, meta in [
        ("shear", shear.generate(48, 61), dict(windows=96)),
        (
            "speech",
            dict(
                audio=rng.integers(256, size=(128, 64, 64), dtype=np.uint8),
                label=np.arange(128) % 4,
            ),
            dict(utterances=128),
        ),
    ]:
        path = root / key / "train.npz"
        store(path, **arr)
        entry = dict(sha256=digest(path), **meta)
        (path.parent / "index.json").write_text(json.dumps(dict(train=entry)))
    (root / "speech" / "labels.json").write_text(json.dumps(["right", "left", "down", "up"]))


def args(root, name, *more, n=2):
    return d.parser().parse_args(
        [
            "--name",
            name,
            "--root",
            str(root),
            "--device",
            "cpu",
            "--batch",
            "8",
            "--precision",
            "fp32",
            "--seed",
            "5",
            "--logs",
            str(root / "logs"),
            "--output",
            str(root / "weights"),
            "--work",
            str(root / "work"),
            "--batches-per-step",
            str(n),
            "--steps",
            "6",
            "--save",
            "3",
            "--probe",
            "2",
            "--domains",
            "speech",
            "shear",
            "--repacked",
            "--temporal",
            "--motion",
            "--response",
            "--reciprocal",
            *more,
        ]
    )


def compare(root, name, other):
    left, right = [load_checkpoint(root / "weights" / (k + ".pt")) for k in (name, other)]
    assert left.calibration == right.calibration
    for k, v in left.model.state_dict().items():
        torch.testing.assert_close(v, right.model.state_dict()[k], rtol=0, atol=0, msg=k)
    records = [
        json.loads((root / "logs" / (k + ".json")).read_text())["trace"] for k in (name, other)
    ]
    for a, b in zip(*records, strict=True):
        for key in ("loss", "gradient", "relative_update"):
            assert a.get(key) == b.get(key)


def worker(rank, root):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=(root / "exchange").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        engine = d.Replicas(torch.device("cpu"), 2)
        pair = [torch.nn.Parameter(torch.arange(4.0)) for _ in range(3)]
        pair[rank].grad = torch.ones_like(pair[rank]) * (rank + 3)
        engine.average(pair)
        assert pair[-1].grad is None
        assert torch.equal(pair[0].grad, torch.full((4,), 1.5))
        assert torch.equal(pair[1].grad, torch.full((4,), 2.0))
        with pytest.raises(ValueError, match="disagree"):
            engine.check({"wrong": rank})
        train.fit(args(root, "distributed"), replicas=engine)
        train.fit(args(root, "interrupted", "--stop", "3"), replicas=engine)
    finally:
        dist.destroy_process_group()


def test_partition_and_buffers():
    assert [list(d.partition(4, 2, i)) for i in range(2)] == [[0, 2], [1, 3]]
    for invalid in [(0, 2, 0), (3, 2, 0), (3, 3, 3), (2, 0, 0)]:
        with pytest.raises(ValueError):
            d.partition(*invalid)
    params = [torch.empty(n) for n in (1, 2, 6, 1, 4, 2)]
    assert [sum(p.numel() for p in g) for g in d.buckets(params, 5)] == [3, 6, 5, 2]


def test_single_batch_keeps_original_optimizer(tmp_path):
    fixture(tmp_path)
    a = args(tmp_path, "original", n=1)
    train.fit(a)
    d.launch(args(tmp_path, "one", n=1))
    compare(tmp_path, "one", "original")


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Needs Gloo")
def test_two_ranks_disjoint_modalities_and_resume(tmp_path, monkeypatch):
    fixture(tmp_path)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    if sys.platform in ("darwin", "linux"):
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    d.launch(args(tmp_path, "serial"))
    mp.spawn(worker, args=(tmp_path,), nprocs=2, join=True)
    # World size may change on recovery. The effective batch must not.
    with pytest.raises(ValueError, match="Different training run"):
        d.launch(args(tmp_path, "interrupted", "--resume", n=1))
    d.launch(args(tmp_path, "interrupted", "--resume"))
    compare(tmp_path, "serial", "distributed")
    compare(tmp_path, "serial", "interrupted")
    trace = json.loads((tmp_path / "logs" / "interrupted.json").read_text())["trace"]
    assert [r["workers"] for r in trace] == [2] * 3 + [1] * 3
    assert any(len({b["source"] for b in r["batches"]}) == 2 for r in trace)


def test_signed_batch_ledger(monkeypatch, tmp_path):
    monkeypatch.setattr(audit.streams, "DATA", tmp_path)
    spec = dict(
        steps=3,
        bs=4,
        seed=10,
        training={"shear": "aa", "speech": "bb"},
        distributed=dict(
            batches_per_step=2,
            effective_batch=8,
            contrastive_batch=4,
            reduction="mean_before_global_clip",
            label_sha256={},
        ),
    )
    order = train.order(10, 6, list(spec["training"]))
    log = [
        dict(
            step=i + 1,
            workers=2,
            source=order[2 * i][0],
            secondary=order[2 * i][1],
            batches=[dict(source=s, secondary=j) for s, j in order[2 * i : 2 * i + 2]],
            loss_0=i,
            loss_1=10 + i,
            loss=5 + i,
        )
        for i in range(3)
    ]
    grouped = audit.batch_losses(spec, log)
    assert len(grouped["shear"]) == 2 and len(grouped["speech"]) == 4
    assert sorted(grouped["shear"] + grouped["speech"]) == [0, 1, 2, 10, 11, 12]
    serial = [{**r, "workers": 1} for r in log]
    parallel_check.compare(log, serial, [2] * 3)
    for wrong in [{"workers": 3}, {"loss": 0}, {"loss_1": 99}, {"batches": []}, {"loss_2": 0}]:
        changed = [{**log[0], **wrong}, *log[1:]]
        with pytest.raises(ValueError):
            audit.batch_losses(spec, changed)
        with pytest.raises(ValueError):
            parallel_check.compare(changed, serial, [2] * 3)
