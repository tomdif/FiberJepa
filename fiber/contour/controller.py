"""An image-only controller for a bordered, planar pushing workspace."""

import torch

from fiber.pro.model import initial, load, next_state, point_command
from fiber.pro.optics import Moments
from fiber.pro.policy import Packed, Policy
from fiber.pro.search import error

from .board import Board
from .model import FrameJEPA
from .outline import read
from .pose import PhaseSensor
from .search import DeadlineSearch


def vertices(centers, sizes):
    """Use the same six rim descriptors as the original two-box predictor."""
    lo, hi = centers - sizes, centers + sizes
    return torch.stack(
        [
            lo[:, 0],
            torch.stack([hi[:, 0, 0], lo[:, 0, 1]], 1),
            torch.stack([lo[:, 0, 0], hi[:, 0, 1]], 1),
            hi[:, 0],
            torch.stack([lo[:, 1, 0], hi[:, 1, 1]], 1),
            hi[:, 1],
        ],
        1,
    )


def checkpoint_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["step"] + 1 != ck["steps"]:
        raise ValueError("An incomplete training run cannot be evaluated")
    if "signs" not in ck["model"]:
        return load(path, device)
    model = FrameJEPA(**ck["config"])
    model.load_state_dict(ck["model"], strict=True)
    return model.eval().requires_grad_(False).to(device)


class ContourPolicy(Policy):
    """Reset with [B,224,224,3] uint8 goal images, then act on current images.

    Input and output batch order are fixed for the whole trajectory. The
    caller provides no scene metadata. A benchmark wrapper can supply aligned
    RGB by setting rectify=False. Use graph=False for regular eager mode.
    """

    @torch.no_grad()
    def __init__(
        self,
        n_envs,
        device,
        checkpoint="models/contour_0.pt",
        *,
        method="fiber",
        fast=True,
        rectify=True,
        graph=True,
        rng=98257,
        entry=16,
    ):
        if n_envs < 1 or entry < 1:
            raise ValueError("Expected positive batch size and latest entry time")
        self.device = torch.device(device)
        self.n = n_envs
        self.entry = entry
        self.rectify = rectify
        self.trace = ""
        self.stuck = 17
        self.escape = 8
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision("high")
        torch.manual_seed(rng)
        self.model = checkpoint_model(checkpoint, self.device)
        self.sensor = PhaseSensor(Moments(self.device, trim=42), self.device)
        self.search = DeadlineSearch(self.model, method=method, fast=fast)
        # CUDA graph replay needs stable addresses. Each batch member has
        # its own geometry, repeated over that member's 192 proposals.
        for key in ("offset", "radius", "rim"):
            old = getattr(self.model, key)
            setattr(self.model, key, old.repeat(self.n * self.search.n, 1, 1))
        self.solver = Packed(self.search, self.n, graph)

    def images(self, im):
        if im.shape != (self.n, 224, 224, 3) or im.dtype != torch.uint8:
            raise ValueError("Expected a uint8 RGB image for each environment")
        return im.to(self.device)

    @torch.no_grad()
    def reset(self, goal_images):
        goals = self.images(goal_images)
        self.board = Board(goals) if self.rectify else None
        if self.board:
            goals = self.board(goals)
        self.geometry = torch.as_tensor(read(goals.cpu().numpy()), device=self.device)
        self.sensor.calibrate(goals, self.geometry)
        boxes = self.geometry[:, 2:10].reshape(self.n, 2, 4)
        centers, radii = boxes[:, :, :2], boxes[:, :, 2:]
        for key, value in zip(
            ("offset", "radius", "rim"), (centers, radii, vertices(centers, radii)), strict=True
        ):
            getattr(self.model, key).copy_(value.repeat_interleave(self.search.n, dim=0))
        super().reset(goals)

    @torch.no_grad()
    def act(self, images):
        if not hasattr(self, "goal"):
            raise RuntimeError("Call reset with the goal images first")
        rgb = self.images(images)
        z = self.sensor(self.board(rgb) if self.board else rgb)
        x = initial(z) if self.xyz is None else next_state(self.xyz, z, self.u)
        self.xyz = x
        dist, yaw = error(z, self.goal)
        # Same inner threshold, braking override and warm starts as Pro.
        self.braking = (dist <= 8.25) & (yaw < 0.33)
        objective = self.target(x, (dist.square() + (yaw * 30.0).square()).sqrt())
        brake = point_command(x, z[:, :2], self.model.kernel).clamp_(-1.0, 1.0)
        self.search.left.fill_(self.entry - self.tick)
        seq, self.last_cost = self.solver.solve(x, objective, self.warm, self.scale)
        self.u = torch.where(self.braking[:, None], brake, seq[:, 0, 0])
        self.warm[:, :, :-1] = torch.where(
            self.braking[:, None, None, None], self.warm[:, :, :-1], seq[:, :, 1:]
        )
        self.tick += 1
        return self.u
