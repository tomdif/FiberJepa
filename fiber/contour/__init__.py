"""Image-conditioned contact-frame prediction and deadline-aware planning."""

from .model import FrameJEPA

__all__ = ["FrameJEPA", "make_policy"]


def make_policy(n_envs, device, arg=None):
    """Load a contour checkpoint. Pass a path or use the first released fit."""
    from .controller import ContourPolicy

    return ContourPolicy(n_envs, device, checkpoint=arg or "models/contour_0.pt")
