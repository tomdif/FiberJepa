"""Trainable capacity of the four full-mixture variants with zero memory allocation."""

from dataclasses import replace

import torch

from fiber.multimodal import SIZES, FiberJEPA


def test_multimodal_capacity():
    sizes = {}
    with torch.device("meta"):
        for size, config in SIZES.items():
            net = FiberJEPA(replace(config, motion=True, stereo=True, response=True))
            sizes[size] = sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert sizes == dict(micro=1035048, small=4436016, base=17086608, large=56327584)
