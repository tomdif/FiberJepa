"""Evaluate Spectrum-JEPA v2 checkpoints on SpokenCOCO dev/val with exact tie handling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal
from fiberjepa import spectrum

from . import spoken, spoken_data, train
from .download import digest
from .robot_data import ensure


@torch.inference_mode()
def encode_corpus(model, ds: spoken.Corpus, device: torch.device, batch: int = 256):
    """Encode photos, text, audio, and mixed pairs once independently (cacheable)."""
    n_img = len(ds.rgb)
    n_row = len(ds.owner)
    spec = model.spectrum
    d_ex = model.config.latent
    m, d_sc = spec.slots, spec.dim

    key_ex = {k: torch.empty((n_row, d_ex), dtype=torch.float32) for k in ("text", "audio")}
    pred_ex = {
        ("audio", "text"): torch.empty((n_row, d_ex), dtype=torch.float32),
        ("text", "audio"): torch.empty((n_row, d_ex), dtype=torch.float32),
        ("both", "text"): torch.empty((n_row, d_ex), dtype=torch.float32),
        ("both", "audio"): torch.empty((n_row, d_ex), dtype=torch.float32),
    }
    key_sc = {
        "rgb": torch.empty((n_img, m, d_sc), dtype=torch.float32),
        "text": torch.empty((n_row, m, d_sc), dtype=torch.float32),
        "audio": torch.empty((n_row, m, d_sc), dtype=torch.float32),
    }
    pred_sc = {
        ("rgb", "text"): torch.empty((n_img, m, d_sc), dtype=torch.float32),
        ("rgb", "audio"): torch.empty((n_img, m, d_sc), dtype=torch.float32),
        ("text", "rgb"): torch.empty((n_row, m, d_sc), dtype=torch.float32),
        ("audio", "rgb"): torch.empty((n_row, m, d_sc), dtype=torch.float32),
        ("both", "rgb"): torch.empty((n_row, m, d_sc), dtype=torch.float32),
    }

    lo = (spoken_data.SIZE - 64) // 2
    # 1. Encode each unique photo once (with optional 8x8 fine RGB pyramid)
    for start in range(0, n_img, batch):
        stop = min(start + batch, n_img)
        crop = ds.rgb[start:stop, lo : lo + 64, lo : lo + 64]
        rgb = Signal.now(torch.from_numpy(np.ascontiguousarray(crop)).to(device))
        mem, fine = spectrum.observe_scene(model, {"rgb": rgb})
        key_sc["rgb"][start:stop] = spec.key(mem, fine_rgb=fine).cpu()
        pred_sc["rgb", "text"][start:stop] = spec.predict(mem, "text", fine_rgb=fine).cpu()
        pred_sc["rgb", "audio"][start:stop] = spec.predict(mem, "audio", fine_rgb=fine).cpu()

    # 2. Encode each text & audio row + 2-input mixed queries
    for start in range(0, n_row, batch):
        stop = min(start + batch, n_row)
        rows = np.arange(start, stop)
        txt = ds.signal("text", rows, device)
        aud = ds.signal("audio", rows, device)
        rgb = ds.signal("rgb", rows, device)

        m_t = model.observe({"text": txt}, check=False)
        key_ex["text"][start:stop] = model.encoder.embed(m_t).cpu()
        pred_ex["text", "audio"][start:stop] = (
            model.predict(m_t, [("audio", 0)], check=False).latent[:, 0].cpu()
        )
        key_sc["text"][start:stop] = spec.key(m_t).cpu()
        pred_sc["text", "rgb"][start:stop] = spec.predict(m_t, "rgb").cpu()

        m_a = model.observe({"audio": aud}, check=False)
        key_ex["audio"][start:stop] = model.encoder.embed(m_a).cpu()
        pred_ex["audio", "text"][start:stop] = (
            model.predict(m_a, [("text", 0)], check=False).latent[:, 0].cpu()
        )
        key_sc["audio"][start:stop] = spec.key(m_a).cpu()
        pred_sc["audio", "rgb"][start:stop] = spec.predict(m_a, "rgb").cpu()

        # Two-input mixed predictions
        m_ta = model.observe({"text": txt, "audio": aud}, check=False)
        pred_sc["both", "rgb"][start:stop] = spec.predict(m_ta, "rgb").cpu()
        m_ra = model.observe({"rgb": rgb, "audio": aud}, check=False)
        pred_ex["both", "text"][start:stop] = (
            model.predict(m_ra, [("text", 0)], check=False).latent[:, 0].cpu()
        )
        m_rt = model.observe({"rgb": rgb, "text": txt}, check=False)
        pred_ex["both", "audio"][start:stop] = (
            model.predict(m_rt, [("audio", 0)], check=False).latent[:, 0].cpu()
        )

    return key_ex, pred_ex, key_sc, pred_sc


@torch.inference_mode()
def rank_matrix(
    queries: torch.Tensor,
    gallery: torch.Tensor,
    truth: np.ndarray,
    device: torch.device,
    multi_slot: bool,
    chunk: int = 256,
) -> dict[str, float]:
    """Exact tie-preserving R@1 / R@5 / R@10 matching spoken_eval.py conventions."""
    n = len(queries)
    g = gallery.to(device)
    truth_t = torch.as_tensor(truth, dtype=torch.long, device=device)
    if truth_t.ndim == 1:
        truth_t = truth_t[:, None]
    hits = {k: 0.0 for k in (1, 5, 10)}
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        q = queries[start:stop].to(device)
        scores = spectrum.maxsim(q, g) if multi_slot else (q.float() @ g.float().T)
        rows = torch.arange(stop - start, device=device)[:, None]
        pos = scores[rows, truth_t[start:stop]].amax(dim=-1, keepdim=True)
        better = (scores > pos).sum(dim=-1)
        tied = (scores == pos).sum(dim=-1)
        pos_tied = (scores[rows, truth_t[start:stop]] == pos).sum(dim=-1)
        for k in (1, 5, 10):
            # Expected hit credit under uniform tie-breaking
            slots_left = (k - better).clamp(min=0)
            p_hit = torch.where(
                better >= k,
                torch.zeros_like(better, dtype=torch.float64),
                torch.where(
                    slots_left >= tied,
                    torch.ones_like(better, dtype=torch.float64),
                    1.0 - _hypergeom_zero(tied, pos_tied, slots_left),
                ),
            )
            hits[k] += float(p_hit.sum().item())
    return {f"r{k}": round(100.0 * hits[k] / n, 3) for k in (1, 5, 10)}


def _rank_reciprocal(
    q_pred: torch.Tensor,
    g_key: torch.Tensor,
    q_key: torch.Tensor,
    g_pred: torch.Tensor,
    truth: np.ndarray,
    device: torch.device,
    chunk: int = 256,
) -> dict[str, float]:
    """Reciprocal score 0.5*(maxsim(q_pred, g_key) + maxsim(q_key, g_pred)) using independent vectors."""
    n = len(q_pred)
    gk, gp = g_key.to(device), g_pred.to(device)
    truth_t = torch.as_tensor(truth, dtype=torch.long, device=device)
    if truth_t.ndim == 1:
        truth_t = truth_t[:, None]
    hits = {k: 0.0 for k in (1, 5, 10)}
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        scores = 0.5 * (
            spectrum.maxsim(q_pred[start:stop].to(device), gk)
            + spectrum.maxsim(q_key[start:stop].to(device), gp)
        )
        rows = torch.arange(stop - start, device=device)[:, None]
        pos = scores[rows, truth_t[start:stop]].amax(dim=-1, keepdim=True)
        better = (scores > pos).sum(dim=-1)
        tied = (scores == pos).sum(dim=-1)
        pos_tied = (scores[rows, truth_t[start:stop]] == pos).sum(dim=-1)
        for k in (1, 5, 10):
            slots_left = (k - better).clamp(min=0)
            p_hit = torch.where(
                better >= k,
                torch.zeros_like(better, dtype=torch.float64),
                torch.where(
                    slots_left >= tied,
                    torch.ones_like(better, dtype=torch.float64),
                    1.0 - _hypergeom_zero(tied, pos_tied, slots_left),
                ),
            )
            hits[k] += float(p_hit.sum().item())
    return {f"r{k}": round(100.0 * hits[k] / n, 3) for k in (1, 5, 10)}


def _hypergeom_zero(total: torch.Tensor, good: torch.Tensor, draws: torch.Tensor) -> torch.Tensor:
    """Probability of drawing 0 good items out of `draws` from `total` containing `good`."""
    tot = total.double()
    gd = good.double()
    dr = draws.double()
    bad = (tot - gd).clamp(min=0.0)
    # Exact log-factorial ratio via lgamma where draws <= bad, else 0
    valid = (dr <= bad) & (tot > 0)
    log_p = (
        torch.lgamma(bad + 1.0)
        - torch.lgamma((bad - dr).clamp(min=0.0) + 1.0)
        + torch.lgamma((tot - dr).clamp(min=0.0) + 1.0)
        - torch.lgamma(tot + 1.0)
    )
    return torch.where(valid, torch.exp(log_p.clamp(max=0.0)), torch.zeros_like(tot))


def effective_rank(x: torch.Tensor) -> float:
    xf = x.float()
    if xf.ndim == 3:
        xf = xf.flatten(0, 1)
    xc = xf - xf.mean(0, keepdim=True)
    cov = (xc.T @ xc) / max(1, len(xc))
    ev = torch.linalg.eigvalsh(cov).clamp_min(1e-12)
    p = ev / ev.sum()
    return float(torch.exp(-(p * p.log()).sum()).item())


def evaluate(model, ds: spoken.Corpus, device: torch.device, batch: int = 256):
    key_ex, pred_ex, key_sc, pred_sc = encode_corpus(model, ds, device, batch=batch)
    n_img = len(ds.rgb)
    # Map each unique photo to all its caption row indices (padded with first valid index)
    by_img = [[] for _ in range(n_img)]
    for row_idx, img_idx in enumerate(ds.owner):
        by_img[int(img_idx)].append(row_idx)
    max_cap = max(len(v) for v in by_img)
    img_truth = np.array([v + [v[0]] * (max_cap - len(v)) for v in by_img], dtype=np.int64)
    # Map each phrase to all rows sharing that exact normalized phrase
    by_phrase: dict[int, list[int]] = {}
    for row_idx, p_id in enumerate(ds.phrase):
        by_phrase.setdefault(int(p_id), []).append(row_idx)
    max_phr = max(len(v) for v in by_phrase.values())
    row_truth = np.array(
        [
            by_phrase[int(p)] + [by_phrase[int(p)][0]] * (max_phr - len(by_phrase[int(p)]))
            for p in ds.phrase
        ],
        dtype=np.int64,
    )

    results = {}
    # Exact directions
    for src, dst in (("audio", "text"), ("text", "audio"), ("both", "text"), ("both", "audio")):
        results[f"predict_{src}_to_{dst}"] = rank_matrix(
            pred_ex[src, dst], key_ex[dst], row_truth, device, multi_slot=False
        )
    results["direct_audio_to_text"] = rank_matrix(
        key_ex["audio"], key_ex["text"], row_truth, device, multi_slot=False
    )
    results["direct_text_to_audio"] = rank_matrix(
        key_ex["text"], key_ex["audio"], row_truth, device, multi_slot=False
    )

    # Scene directions (multi-slot MaxSim or M=1 dot product)
    for src in ("text", "audio", "both"):
        results[f"predict_{src}_to_rgb"] = rank_matrix(
            pred_sc[src, "rgb"], key_sc["rgb"], ds.owner, device, multi_slot=True
        )
    for dst in ("text", "audio"):
        results[f"predict_rgb_to_{dst}"] = rank_matrix(
            pred_sc["rgb", dst], key_sc[dst], img_truth, device, multi_slot=True
        )
    results["direct_text_to_rgb"] = rank_matrix(
        key_sc["text"], key_sc["rgb"], ds.owner, device, multi_slot=True
    )
    results["direct_audio_to_rgb"] = rank_matrix(
        key_sc["audio"], key_sc["rgb"], ds.owner, device, multi_slot=True
    )
    results["direct_rgb_to_text"] = rank_matrix(
        key_sc["rgb"], key_sc["text"], img_truth, device, multi_slot=True
    )
    results["direct_rgb_to_audio"] = rank_matrix(
        key_sc["rgb"], key_sc["audio"], img_truth, device, multi_slot=True
    )
    # Reciprocal independent-encoding score: average forward pred(a->b)·key(b) and key(a)·pred(b->a)
    for src, dst, truth in (
        ("text", "rgb", ds.owner),
        ("audio", "rgb", ds.owner),
        ("rgb", "text", img_truth),
        ("rgb", "audio", img_truth),
    ):
        results[f"reciprocal_{src}_to_{dst}"] = _rank_reciprocal(
            pred_sc[src, dst], key_sc[dst], key_sc[src], pred_sc[dst, src], truth, device
        )

    diag = dict(
        rgb_scene_erank=round(effective_rank(key_sc["rgb"]), 2),
        text_scene_erank=round(effective_rank(key_sc["text"]), 2),
        text_exact_erank=round(effective_rank(key_ex["text"]), 2),
        slots=model.spectrum.slots,
        scene_dim=model.spectrum.dim,
        fine_rgb=model.spectrum.fine_rgb,
    )
    return results, diag


def run(a):
    device = torch.device(a.device)
    train.setup(device, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    bundle = spectrum.load(a.model, device=device)
    if a.split == "flickr":
        from . import flickr_data

        ds, _ = flickr_data.load(a.flickr)
    else:
        ds = spoken.load(a.split, a.spoken)
    ensure(len(ds.owner) > 0, "Empty evaluation corpus")
    results, diag = evaluate(bundle.model, ds, device, batch=a.batch)
    out = a.out or (Path("results/multimodal/spectrum") / f"{a.model.stem}_{a.split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        model=a.model.stem,
        checkpoint=digest(a.model),
        split=a.split,
        count=bundle.info["count"],
        diagnostics=diag,
        scores=results,
    )
    out.write_text(json.dumps(payload, indent=2) + "\n")
    headline = {
        k: results[f"predict_{k}"]["r1"]
        for k in (
            "audio_to_text",
            "text_to_audio",
            "text_to_rgb",
            "audio_to_rgb",
            "rgb_to_text",
            "rgb_to_audio",
            "both_to_rgb",
        )
    }
    print(a.model.stem, a.split, diag, headline, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--split", choices=("dev", "val", "flickr"), default="dev")
    p.add_argument("--spoken", type=Path, default=Path("scratch/spoken"))
    p.add_argument("--flickr", type=Path, default=Path("scratch/flickr"))
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path)
    run(p.parse_args())
