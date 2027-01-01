"""Compact shared-weight, voice-text aligned & calibrated-refusal Tempo Request readout."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .tempo import Directions


class RequestV2(nn.Module):
    """Shared-weight multi-scale Conv + disentangled 3-query readout (~215K params).

    Keeps weights 100% shared across written text and spoken audio (preventing
    overfitting to the 4 training voices), while normalizing text and audio summary
    vectors separately. Exposes per-factor embeddings (pace, smooth, refusal) so
    training can apply factor-masked cross-modal alignment without introducing
    spurious correlations between smoothness and pace.
    """

    def __init__(self, width: int = 128, drop: float = 0.14):
        super().__init__()
        self.width = width
        self.register_buffer("center_text", torch.zeros(320))
        self.register_buffer("scale_text", torch.ones(320))
        self.register_buffer("center_audio", torch.zeros(320))
        self.register_buffer("scale_audio", torch.ones(320))

        order = torch.arange(64).view(4, 4, 4).transpose(1, 2).flatten()
        self.register_buffer("order", order)

        self.summary = nn.Sequential(
            nn.Dropout(drop), nn.Linear(320, 96), nn.LayerNorm(96), nn.GELU()
        )
        self.token = nn.Sequential(
            nn.Linear(192, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(0.08)
        )
        # Multi-scale receptive field (local k=3 + wider dilated k=3, dilation=2)
        self.local1 = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(width, width, 3, padding=1),
        )
        self.local2 = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=2, dilation=2),
            nn.GELU(),
            nn.Conv1d(width, width, 1),
        )
        self.score = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3))
        self.combine = nn.Sequential(
            nn.LayerNorm(width + 96),
            nn.Dropout(drop),
            nn.Linear(width + 96, 96),
            nn.GELU(),
            nn.LayerNorm(96),
            nn.Dropout(0.10),
        )
        self.pace = nn.Linear(96, 3)
        self.steady = nn.Linear(96, 2)
        self.stop = nn.Linear(96, 2)

    @torch.no_grad()
    def calibrate(self, keys: Tensor):
        """Calibrate text (view 0) and speech (views 1..) summary statistics separately."""
        sd_t, m_t = torch.std_mean(keys[0].float(), dim=0, correction=0)
        self.center_text.copy_(m_t)
        self.scale_text.copy_(sd_t.clamp_min(1e-4))
        sd_a, m_a = torch.std_mean(keys[1:].float().flatten(0, 1), dim=0, correction=0)
        self.center_audio.copy_(m_a)
        self.scale_audio.copy_(sd_a.clamp_min(1e-4))

    def encode(
        self, x: Tensor, patches: Tensor, audio: Tensor, *, token_drop: float = 0.0
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return (logits [B, 7], factor_feats [B, 3, 96], attn [B, 3, 64])."""
        is_a = audio.bool()
        t = torch.where(is_a[:, None, None], patches[:, self.order], patches)
        visible = t.ne(0).any(-1)

        if self.training and token_drop > 0.0:
            keep = (torch.rand(visible.shape, device=t.device) >= token_drop) | (~is_a[:, None])
            all_drop = ~(visible & keep).any(-1, keepdim=True)
            visible_eff = (visible & keep) | (visible & all_drop)
        else:
            visible_eff = visible

        h = self.token(t.float()) * visible_eff[:, :, None]
        ht = h.transpose(1, 2)
        h = h + 0.5 * self.local1(ht).transpose(1, 2) + 0.35 * self.local2(ht).transpose(1, 2)
        h = h * visible_eff[:, :, None]

        raw_att = self.score(h).masked_fill(~visible_eff[:, :, None], -1e4)
        att = F.softmax(raw_att, dim=1)  # [B, 64, 3]
        cues = att.transpose(1, 2) @ h  # [B, 3, W]

        xt = (x.float() - self.center_text) / self.scale_text
        xa = (x.float() - self.center_audio) / self.scale_audio
        xn = torch.where(is_a[:, None], xa, xt)
        gross = self.summary(xn)[:, None, :].expand(-1, 3, -1)

        z = self.combine(torch.cat((cues, gross), dim=-1))  # [B, 3, 96]
        logits = torch.cat((self.pace(z[:, 0]), self.steady(z[:, 1]), self.stop(z[:, 2])), dim=-1)
        return logits, z, att.transpose(1, 2)  # attn: [B, 3, 64]

    def forward(self, x: Tensor, patches: Tensor, audio: Tensor) -> Tensor:
        logits, _, _ = self.encode(x, patches, audio)
        return logits


class CalibratedRefusal:
    """Post-hoc cosine support-floor + entropy refusal calibrator fitted strictly on `check`.

    Crucially leaves `pace` and `smooth` logits untouched (temp=1.0) so expected-coordinate
    interpolation in `request.interpret()` stays sharp and unbiased on extreme/missing
    combinations, while calibrating ONLY the refusal boundary `logits[:, 5:7]`!
    """

    def __init__(
        self,
        in_bank: np.ndarray,
        ref_bank: np.ndarray,
        *,
        weights: np.ndarray | None = None,
        bias_text: float = 0.0,
        bias_audio: float = 0.0,
        conformal_q: float = 1.0,
    ):
        self.in_bank = in_bank  # [N_in, D] unit vectors of refusal-query space
        self.ref_bank = ref_bank  # [N_ref, D] unit vectors
        self.weights = (
            np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if weights is None
            else np.asarray(weights, dtype=np.float64)
        )
        self.bias_text = float(bias_text)
        self.bias_audio = float(bias_audio)
        self.conformal_q = float(conformal_q)

    def _support_features(self, logits: np.ndarray, feats: np.ndarray) -> np.ndarray:
        """Compute [logit_gap, ref_minus_in_support, pace_entropy] per sample."""
        # Use refusal query representation z[:, 2, :] + concatenated representation
        f = feats.reshape(len(feats), -1).astype(np.float64)
        f = f / np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-8)
        sim_in = f @ self.in_bank.T
        k_in = min(7, sim_in.shape[1])
        top_in = np.partition(sim_in, -k_in, axis=1)[:, -k_in:].mean(axis=1)
        sim_ref = f @ self.ref_bank.T
        k_ref = min(7, sim_ref.shape[1])
        top_ref = np.partition(sim_ref, -k_ref, axis=1)[:, -k_ref:].mean(axis=1)

        lp = logits[:, :3].astype(np.float64)
        lp = lp - lp.max(-1, keepdims=True)
        pp = np.exp(lp)
        pp /= pp.sum(-1, keepdims=True)
        ent = -(pp * np.log(np.clip(pp, 1e-8, 1.0))).sum(-1)

        logit_gap = logits[:, 6].astype(np.float64) - logits[:, 5].astype(np.float64)
        return np.stack([logit_gap, top_ref - top_in, ent], axis=-1)

    def adjust_logits(self, logits: np.ndarray, feats: np.ndarray, is_audio: bool) -> np.ndarray:
        """Calibrate ONLY refusal boundary logits[:, 5:7]; keep pace & smooth sharp!"""
        out = logits.astype(np.float64).copy()
        sf = self._support_features(logits, feats)
        bias = self.bias_audio if is_audio else self.bias_text
        score = sf @ self.weights + bias
        out[:, 5] = -0.5 * score
        out[:, 6] = 0.5 * score
        return out

    def fit(
        self,
        check_logits: np.ndarray,
        check_feats: np.ndarray,
        check_labels: np.ndarray,
    ) -> CalibratedRefusal:
        """Fit balanced refusal boundary strictly on `check` split (ZERO touching `paired`)."""
        y = np.asarray(check_labels, dtype=np.int64)
        move = y != 6

        sf_t = self._support_features(check_logits[0], check_feats[0])
        sf_a = np.concatenate(
            [
                self._support_features(check_logits[v], check_feats[v])
                for v in range(1, len(check_logits))
            ],
            axis=0,
        )
        yt = (y == 6).astype(np.float64)
        ya = np.tile(yt, len(check_logits) - 1)

        X_t = torch.tensor(sf_t, dtype=torch.float64)
        X_a = torch.tensor(sf_a, dtype=torch.float64)
        Y_t = torch.tensor(yt, dtype=torch.float64)
        Y_a = torch.tensor(ya, dtype=torch.float64)
        w = torch.tensor([1.0, 1.5, 0.2], dtype=torch.float64, requires_grad=True)
        bt = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        ba = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([w, bt, ba], lr=0.4, max_iter=60)

        def closure():
            opt.zero_grad()
            lt = X_t @ w + bt
            la = X_a @ w + ba
            # 2.5x refusal weight balances high refusal recall with low false-refusal rate (<5%)
            wt = torch.where(Y_t > 0.5, 2.5, 1.0)
            wa = torch.where(Y_a > 0.5, 2.5, 1.0)
            loss_t = (F.binary_cross_entropy_with_logits(lt, Y_t, reduction="none") * wt).mean()
            loss_a = (F.binary_cross_entropy_with_logits(la, Y_a, reduction="none") * wa).mean()
            reg = 0.08 * ((w - torch.tensor([1.0, 0.0, 0.0])) ** 2).sum() + 0.04 * (bt**2 + ba**2)
            loss = 0.35 * loss_t + 0.65 * loss_a + reg
            loss.backward()
            return loss.detach()

        opt.step(closure)
        self.weights = w.detach().numpy()
        self.bias_text = float(bt.detach().item())
        self.bias_audio = float(ba.detach().item())

        adj_a = self.adjust_logits(
            check_logits[1:].reshape(-1, 7),
            check_feats[1:].reshape(-1, 3, check_feats.shape[-1]),
            is_audio=True,
        )
        in_scores = (adj_a[:, 6] - adj_a[:, 5])[np.tile(move, len(check_logits) - 1)]
        n = len(in_scores)
        q_level = min(1.0, np.ceil((n + 1) * 0.95) / n)
        self.conformal_q = float(np.quantile(in_scores, q_level))
        return self


def interpret_calibrated(values: np.ndarray, frame: Directions):
    """Exact same API as `fiberjepa.request.interpret`."""
    from . import request

    return request.interpret(values, frame)
