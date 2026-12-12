"""Exercise physics, imaging, search and replay only on the disjoint development seed."""

from __future__ import annotations

import time

import numpy as np
import torch
from jepa_dojo.pusht_pro.render_fast import FastRenderer
from jepa_dojo.pusht_pro.warp_sim import WarpPushT

from fiber.anchor import operators
from fiber.pro.model import initial

from .design import BODIES, CAMERAS, CHUNK, DEV_RNG, METHODS, SEEDS, sample
from .planners import Controller, Proposals
from .records import require
from .run import replay, simulate
from .scene import Renderer, Simulator


@torch.no_grad()
def preflight(device):
    torch.set_num_threads(2)
    cases = sample(CHUNK, DEV_RNG)
    for label, body in BODIES.items():
        sim = Simulator(body, CHUNK, device)
        state = sim.scene(cases[:, 0])
        p, v, pose = state
        torch.testing.assert_close(
            sim.center_pose(pose), torch.tensor(cases[:, 0, 2:], device=device)
        )
        for name, camera in CAMERAS.items():
            eye = Renderer(body, camera, device)
            view = eye.render(p, pose)
            require(view.shape == (CHUNK, 224, 224, 3), "Image dimensions")
            if name == "original":
                diff = (eye.projected(p, pose).int() - view.int()).abs()
                require(diff.max().item() <= 1, "Identity projection")
                if label == "tee":
                    require(torch.equal(FastRenderer(224, device).render(p, pose), view), "T image")
        if label == "tee":
            reference = WarpPushT(CHUNK, device=device, kernel="active")
            rng = torch.Generator(device=device).manual_seed(DEV_RNG)
            for _ in range(25):
                a = torch.rand((CHUNK, 2), generator=rng, device=device) * 2 - 1
                r = reference.step(*state, a)
                state = sim.step(*state, a)
                require(all(torch.equal(j, k) for j, k in zip(state, r)), "Original T dynamics")
        # One push on an exposed upper edge must move the physical object.
        pos = p.new_tensor([[240.0, 220.0]])
        pose = p.new_tensor([[240.0, 238.0, 0.0]])
        _, _, moved = sim.step(pos, torch.zeros_like(pos), pose, p.new_tensor([[0.0, 1.0]]))
        require((sim.center_pose(moved) - sim.center_pose(pose))[0, 1].item() > 3, "Contact failed")
    print("Verified rendering, identity projection, mass frames and original physics", flush=True)

    seed = SEEDS[0]
    # This deliberately uses a new outline and view, on development starts only.
    body = BODIES["step"]
    sim = Simulator(body, CHUNK, device)
    renderer = Renderer(body, CAMERAS["B"], device)
    first = None
    for arm in METHODS:
        start = time.monotonic()
        agent = Controller(CHUNK, device, f"models/pro_{seed}.pt", arm)
        t1 = time.monotonic()
        identity, out = simulate(sim, renderer, agent, cases)
        replay(sim, cases, out)
        if first is None:
            first = identity
        require(identity == first, "Unmatched RNG or camera inputs")
        pos, _, pose = sim.scene(cases[:, 0])
        x = initial(agent.sensor(renderer.render(pos, pose)))
        torch.manual_seed(161)
        full = Proposals(agent.model, "fiber").approach(x, agent.goal, 144)
        torch.manual_seed(161)
        flat = Proposals(agent.model, "chord").approach(x, agent.goal, 144)
        kernel = agent.model.kernel[:3].cpu().numpy()
        end = operators(kernel, 14)[1]
        residual = np.abs((full - flat).cpu().numpy().reshape(-1, 28) @ end).max()
        require(residual < 0.0003, "Unmatched predicted endpoints")
        print(
            arm,
            "max endpoint difference",
            round(float(residual), 7),
            "setup sec",
            round(t1 - start, 2),
            "trial sec",
            round(time.monotonic() - t1, 2),
            "peak GB",
            round(torch.cuda.max_memory_allocated() / 1e9, 3),
            flush=True,
        )
        del agent
        torch.cuda.empty_cache()


if __name__ == "__main__":
    preflight(torch.device("cuda"))
