"""Body and camera adapters for JEPA Dojo's Warp contact solver and renderer.

The upstream code is by Haddy Alchaer (2026), MIT, see licenses/jepa-dojo.txt.
We keep the original solver, source-pixel function and illumination. A different
pair of boxes determines the contacts, mass properties and RGB silhouette.
"""

from __future__ import annotations

import numpy as np
import torch
import warp as wp
from jepa_dojo.pusht_pro.render_fast import FastRenderer, source_pixel
from jepa_dojo.pusht_pro.warp_sim import WarpPushT

from .design import Body, Camera


class Simulator(WarpPushT):
    def __init__(self, body: Body, n, device):
        super().__init__(n, device=device, kernel="active")
        self.body = body
        self.boxes = torch.as_tensor(body.boxes, device=device, dtype=torch.float32)
        self.corners = torch.as_tensor(body.corners, device=device, dtype=torch.float32)
        self.center = torch.as_tensor(body.com, device=device, dtype=torch.float32)
        self.properties = [*body.com.tolist(), 1.0, body.inertia]

    def _physics(self):
        # The active solver already accepts a center, mass and inertia as arguments.
        return [*super()._physics()[:-4], *self.properties]

    def rotate_center(self, angle):
        x, y = self.center.unbind()
        c, s = angle.cos(), angle.sin()
        return torch.stack((x * c - y * s, x * s + y * c), -1)

    def scene(self, values):
        """Convert the shared mass-centered scene to the simulator's body frame."""
        uv = torch.as_tensor(values, device=self.tdev, dtype=torch.float32)
        theta = uv[:, 4]
        pos = uv[:, :2].contiguous()
        origin = uv[:, 2:4] - self.rotate_center(theta)
        return pos, torch.zeros_like(pos), torch.cat((origin, theta[:, None]), 1)

    def center_pose(self, pose):
        pos = pose[:, :2] + self.rotate_center(pose[:, 2])
        return torch.cat((pos, pose[:, 2:]), 1)


@wp.kernel
def sample_table(
    pos: wp.array(dtype=wp.vec2),
    pose: wp.array(dtype=wp.vec3),
    lookup: wp.array3d(dtype=float),
    shape: wp.array2d(dtype=float),
    wall: wp.array2d(dtype=float),
    colors: wp.array2d(dtype=float),
    rgb: wp.array4d(dtype=wp.uint8),
):
    i, y, x = wp.tid()
    sx, sy = lookup[y, x, 0], lookup[y, x, 1]
    x0 = wp.floor(sx)
    y0 = wp.floor(sy)
    dx = sx - x0
    dy = sy - y0
    p = pos[i]
    q = pose[i]
    # Sample the actual boxes on the table plane at the four neighboring
    # source pixels. The upstream function paints the scene in depth order.
    a = source_pixel(x0, y0, p, q, q, 0, shape, wall, colors)
    b = source_pixel(x0 + 1.0, y0, p, q, q, 0, shape, wall, colors)
    c = source_pixel(x0, y0 + 1.0, p, q, q, 0, shape, wall, colors)
    d = source_pixel(x0 + 1.0, y0 + 1.0, p, q, q, 0, shape, wall, colors)
    top = a * (1.0 - dx) + b * dx
    bottom = c * (1.0 - dx) + d * dx
    for j in range(3):
        pixel = top[j] * (1.0 - dy) + bottom[j] * dy
        rgb[i, y, x, j] = wp.uint8(int(wp.clamp(wp.rint(pixel), 0.0, 255.0)))


def pixel_map(camera: Camera, size=224):
    """Inverse project target pixel centers to the 512-unit tabletop."""
    u = (np.arange(size, dtype=np.float64) + 0.5) * (512 / size) - 0.5
    uv = np.stack(np.meshgrid(u, u), -1)
    inverse = np.linalg.inv(camera.projection())
    h = uv @ inverse[:, :2].T + inverse[:, 2]
    return np.ascontiguousarray(h[..., :2] / h[..., 2:], dtype=np.float32)


class Renderer(FastRenderer):
    def __init__(self, body: Body, camera: Camera, device):
        super().__init__(size=224, device=device)
        self.boxes = wp.array(body.boxes.astype(np.float32), device=self.wdev)
        self.lookup = wp.array(pixel_map(camera), device=self.wdev)
        self.identity = camera.distance == 0

    def render(self, pusher_pos, block_pose):
        if self.identity:
            return super().render(pusher_pos, block_pose)
        return self.projected(pusher_pos, block_pose)

    def projected(self, pusher_pos, block_pose):
        p = pusher_pos.contiguous()
        q = block_pose.contiguous()
        rgb = torch.empty((len(p), self.size, self.size, 3), device=self.device, dtype=torch.uint8)
        wp.launch(
            sample_table,
            dim=rgb.shape[:3],
            device=self.wdev,
            inputs=[
                wp.from_torch(p, dtype=wp.vec2),
                wp.from_torch(q, dtype=wp.vec3),
                self.lookup,
                self.boxes,
                self.walls,
                self.pal,
                wp.from_torch(rgb),
            ],
        )
        return rgb
