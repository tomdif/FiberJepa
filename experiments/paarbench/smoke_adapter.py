"""Test episode isolation with generated RGB and commands in upstream PAARBench."""

from __future__ import annotations

import argparse

import numpy as np
import torch


def check(method, setting, batch):
    from paarbench import methods
    from paarbench.settings import SETTINGS
    from paarbench.world_model import load_world_model
    from preprocessor import Preprocessor

    if batch < 2:
        raise ValueError("Need at least two rows to test isolation")
    torch.manual_seed(3)
    rng = np.random.default_rng(3)
    wm = load_world_model(SETTINGS[setting].base_path)
    pre = Preprocessor(
        torch.zeros(2), torch.ones(2), None, None, torch.zeros(4), torch.ones(4), lambda x: x
    )
    adapter = methods.load(method).build(wm=wm, preprocessor=pre)
    adapter.on_episode_start({}, {})
    for i in range(7):
        actions = torch.randn((batch, 1, 10), device="cuda")
        obs = {
            "proprio": rng.normal(size=(batch, 6, 4)).astype("f"),
            "visual": rng.integers(0, 255, size=(batch, 6, 224, 224, 3), dtype="uint8"),
        }
        adapter.on_transition({}, actions, obs, 5)
        adapter.before_plan({})
        last = pre.transform_obs({k: v[:, -1:] for k, v in obs.items()})
        images = {k: v.to("cuda") for k, v in last.items()}
        commands = torch.randn((batch, 5, 10), device="cuda", requires_grad=True)
        forecast, _ = wm.rollout(images, commands)
        (grad,) = torch.autograd.grad(forecast["visual"][0, -1].square().mean(), commands)
        peak, other = grad[0].abs().max().item(), grad[1:].abs().max().item()
        if not torch.isfinite(grad).all() or peak <= 0 or other != 0:
            raise ValueError("Invalid gradient or cross-episode dependence")
        print(setting, i, peak, other, flush=True)
    adapter.on_episode_start({}, {})
    if adapter.raw or adapter.coef is not None or not adapter.guard.is_pristine():
        raise ValueError("Adaptation not reset")
    if any(q.module.lora_A is not None for q in adapter.lora_targets):
        raise ValueError("Low-rank updates not cleared")
    print("Verified gradients and reset", method, setting, batch, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("method", choices=("fiber_chart", "fiber_delta", "fiber_bridge"))
    cli.add_argument("setting", choices=("pushobj", "pusht"))
    cli.add_argument("--batch", type=int, default=8)
    args = cli.parse_args()
    torch.set_num_threads(2)
    check(args.method, args.setting, args.batch)
