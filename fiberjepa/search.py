"""Exhaustive cosine search with a bounded working set and one pass over candidates."""

from __future__ import annotations

from collections.abc import Iterable
from typing import NamedTuple

import torch
from torch import Tensor


class Ranking(NamedTuple):
    """Per query, descending cosine scores and zero-based positions across all blocks."""

    scores: Tensor
    indices: Tensor
    count: int


def _positive(**sizes):
    for name, size in sizes.items():
        if type(size) is not int or size < 1:
            raise ValueError(f"{name} must be a positive integer")


def _blocks(source, axis, size, rank):
    stream = (source,) if isinstance(source, Tensor) else source
    for block in stream:
        if (
            not isinstance(block, Tensor)
            or block.ndim != rank
            or min(block.shape) < 1
            or not block.is_floating_point()
        ):
            raise ValueError(f"Expected a nonempty rank-{rank} floating-point tensor")
        # Slice on the source device, even when the whole gallery lives on CPU.
        yield from block.split(size, dim=axis)


def _unit(x):
    # Scaling first prevents overflow in the sum of squares. Check for zero and
    # invalid rows after the loop to avoid a GPU synchronization on every block.
    y = x.float()
    y = y / y.abs().amax(dim=-1, keepdim=True)
    return y / torch.linalg.vector_norm(y, dim=-1, keepdim=True)


def _merge(best, scores, offset, k):
    # Old ties are already ordered by original position. New candidates are
    # consecutive and come after all previous ones. Stable sorting therefore also
    # resolves ties that span the cutoff or a boundary in a one-shot generator.
    ids = torch.arange(offset, offset + scores.size(1), device=scores.device).expand_as(scores)
    if best is not None:
        scores = torch.cat((best[0], scores), 1)
        ids = torch.cat((best[1], ids), 1)
    if k == 1:
        # max returns the first occurrence, even at the cutoff.
        top = scores.max(1, keepdim=True).indices
    elif scores.device.type == "cpu" and scores.size(1) > 4 * k:
        # CPU sorting dominates small-k searches. Partial selection is safe
        # unless a tie straddles the boundary. Revisit only those rows.
        ranked, idx = scores.topk(k + 1)
        boundary = ranked[:, k - 1] == ranked[:, k]
        selected = idx[:, :k].sort(1).values
        order = scores.gather(1, selected).argsort(dim=1, descending=True, stable=True)
        top = selected.gather(1, order)
        if boundary.any():
            top[boundary] = scores[boundary].argsort(dim=1, descending=True, stable=True)[:, :k]
    else:
        top = scores.argsort(dim=1, descending=True, stable=True)[:, :k]
    return scores.gather(1, top), ids.gather(1, top)


def _finish(best, valid, count, k):
    if count < k:
        raise ValueError("Fewer candidates than requested")
    if not valid:
        raise ValueError("Every vector must be finite and nonzero in float32")
    return Ranking(*best, count)


@torch.inference_mode()
def nearest(
    query: Tensor,
    gallery: Tensor | Iterable[Tensor],
    *,
    k: int = 1,
    block_size: int = 4096,
    query_block_size: int = 256,
) -> Ranking:
    """Return top k for each query [..., D] against rows [N, D] in one or more blocks.

    No approximate index or [queries, candidates] allocation is required. All
    queries and final answers live on the query device. The gallery can stream
    from CPU. Input vectors must be finite, nonzero and representable in float32.
    Equal computed scores prefer earlier entries. Floating-point roundoff can
    affect very close scores when matrix shapes or devices change.
    """
    _positive(k=k, block_size=block_size, query_block_size=query_block_size)
    if (
        not isinstance(query, Tensor)
        or query.ndim < 1
        or min(query.shape) < 1
        or not query.is_floating_point()
    ):
        raise ValueError("Expected floating query vectors [..., D]")
    dim = query.size(-1)
    with torch.autocast(device_type=query.device.type, enabled=False):
        vectors = _unit(query.reshape(-1, dim))
        valid = torch.isfinite(vectors).all()
        pieces = vectors.split(query_block_size)
        best = [None] * len(pieces)
        count = 0
        for block in _blocks(gallery, 0, block_size, 2):
            if block.size(1) != dim:
                raise ValueError("Query and candidate dimensions must agree")
            keys = _unit(block.to(query.device))
            valid = valid & torch.isfinite(keys).all()
            for j, part in enumerate(pieces):
                best[j] = _merge(best[j], part @ keys.T, count, k)
            count += len(keys)
        if count < k:
            raise ValueError("Fewer candidates than requested")
        out = tuple(torch.cat(group).reshape(*query.shape[:-1], k) for group in zip(*best))
        return _finish(out, valid, count, k)
