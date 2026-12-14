"""First-step diagnostics should compare signs and exact zeros separately."""

import torch

from experiments.multimodal import mixed_precision as p


def test_first_step_and_flip_counts():
    x = torch.tensor([0.1, -0.2, 0.3, 0.0, 0.01])
    y = torch.tensor([0.1, 0.2, 0.3, 0.1, 0.01])
    w = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]))
    before = w.detach().clone()
    opt = torch.optim.AdamW([w], lr=p.LR, weight_decay=p.WD, eps=p.EPS[0])
    w.grad = x
    opt.step()
    a = p.first(before, x, p.EPS[0])
    b = p.first(before, y, p.EPS[0])
    torch.testing.assert_close(w.detach(), (before + a).float(), atol=5e-7, rtol=1e-7)
    record = p.compare(before, (x, x, a), (y, y, b))
    assert record["sign"]["coordinates"] == 1
    assert record["zero"]["coordinates"] == 1
    assert sum(v["coordinates"] for v in record["bins"]) == len(x)
    assert record["sign"]["squared_difference"] > record["zero"]["squared_difference"]
    assert record["sweep"][0]["shift"] > record["sweep"][-1]["shift"]
