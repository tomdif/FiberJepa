"""Compare evidence for control reinterpretation on withheld recordings."""

import torch

from . import omni_v12_control_permutation as prior


@torch.inference_mode()
def decide(net, flow, u, mask):
    assert flow.shape == (12, 4, 7, 7, 8) and u.shape == (12, 4, 4, 8)
    assert mask.shape == (8,) and torch.equal(mask > 0, torch.arange(8) < int(mask.sum()))
    y = net.observe(flow)
    eye = torch.eye(8)
    proof = []
    for training, check in [
        (slice(0, 4), slice(4, 8)),
        (slice(4, 8), slice(0, 4)),
        (slice(0, 8), slice(8, 12)),
    ]:
        m = prior.propose(net, u[training], y[training], mask)
        base, candidate = prior.measures(net, u[check], y[check], mask, torch.stack([eye, m]))
        proof.append(dict(matrix=m.tolist(), change=(candidate - base).tolist()))
    # Each half must independently support a change when tested on the other.
    a, b, v = (sum(item["change"]) for item in proof)
    approve = min(a, b) > 0.0 and v > prior.CUTOFF and sum(x > 0 for x in proof[-1]["change"]) >= 3
    return (m if approve else eye), dict(take=approve, proof=proof)
