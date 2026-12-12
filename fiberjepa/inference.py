"""Single-camera inference with explicit checkpoint and episode boundaries."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from fiber.pro.policy import Policy

# Pre-test registry. Never trust a downloaded file on the basis of its name alone.
PRO_DIGESTS = {
    0: "be8cc7b91b6f2e4fe3309d0d355fd876cfe595b8d72c6de2ab87b965123238f8",
    42: "8794c3d75f681f54a2ee1c0a0b681a625e519d9b9f53f244432daf72ed587fc2",
    3072: "ab7debb26420e608dd41ebf35d73689bd33a07056f5c6d2c478fcbabd6deb0cf",
}


def checkpoint_digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _image(rgb: np.ndarray | torch.Tensor) -> torch.Tensor:
    if tuple(rgb.shape) != (224, 224, 3):
        raise ValueError(f"Expected one 224×224 RGB image in HWC order, got {tuple(rgb.shape)}")
    if isinstance(rgb, np.ndarray):
        if rgb.dtype != np.uint8:
            raise TypeError("Use an RGB uint8 image with values in [0, 255].")
        rgb = torch.from_numpy(rgb.copy())
    if rgb.dtype != torch.uint8:
        raise TypeError("Use an RGB uint8 image with values in [0, 255].")
    return rgb.unsqueeze(0)


class PushTProController:
    """Wrap the reference Push-T Pro policy for one simulated episode at a time.

    The camera uses the benchmark palette, image dimensions and viewpoint.
    Supply one current observation after each executed action. Calling `reset`
    clears history and the warm start. The research policy sets PyTorch's global
    random seed, CPU thread count and matmul precision at construction.
    """

    def __init__(self, checkpoint: str | Path, *, device: str = "cpu", verify: bool = True):
        path = Path(checkpoint)
        if verify and checkpoint_digest(path) not in PRO_DIGESTS.values():
            raise ValueError("Unknown checkpoint SHA-256. Check the file against the registry.")
        backend = torch.device(device)
        if backend.type not in {"cpu", "cuda"}:
            raise ValueError("The controller supports CPU and CUDA devices.")
        # An eager, batch-of-one call differs from the 500-task CUDA graph evaluation.
        self._policy = Policy(n_envs=1, device=backend, path=path, graph=0)
        self._ready = False

    def reset(self, goal: np.ndarray | torch.Tensor) -> None:
        """Start an episode with the 224×224 goal observation."""
        self._ready = False
        self._policy.reset(_image(goal))
        self._ready = True

    def act(self, observation: np.ndarray | torch.Tensor) -> np.ndarray:
        """Return one relative [x, y] command in the simulator's normalized action space."""
        if not self._ready:
            raise RuntimeError("Call reset(goal) before asking for a command.")
        action = self._policy.act(_image(observation))[0].cpu().numpy()
        if not np.isfinite(action).all() or np.max(np.abs(action)) > 1.0:
            raise RuntimeError("The planner produced an invalid simulator action.")
        return action.copy()
