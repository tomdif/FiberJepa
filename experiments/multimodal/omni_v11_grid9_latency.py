"""Time batch-one Grid9 with real changing RGB frames and a CUDA graph.
The caller caches the goal embedding and the last history on device. The CPU
round trip includes copying the current image and returning a two-axis command.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .omni_v11_grid9_imagined_dagger import CARDINAL_5, LEVEL_FILES
from .omni_v11_grid9_recovery import restore, sha, write_report


def direct(policy, rgb, goal, history, actions, directions):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        x = policy.base.encoder(rgb)
        h = torch.cat((history[:, 1:], x[:, None]), dim=1)
        hc = policy.base.encode_history(h, actions)
        _, logits = policy.forward_logits(x, goal, hc)
    action = directions.index_select(0, logits.argmax(-1))
    return logits, action, h


class RealtimeGrid9:
    """Static buffers for one inference stream. Returned GPU history is valid until the next call."""

    @torch.inference_mode()
    def __init__(self, policy, sample):
        self.model = policy.eval()
        self.directions = torch.tensor(CARDINAL_5, device="cuda", dtype=torch.float32)
        self.buffers = [t.to("cuda", copy=True).contiguous() for t in sample]
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(5):
                direct(self.model, *self.buffers, self.directions)
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph):
            self.logits, self.command, self.history = direct(self.model, *self.buffers, self.directions)

    @torch.inference_mode()
    def act(self, rgb, goal, history, actions):
        for dst, src in zip(self.buffers, (rgb, goal, history, actions), strict=True):
            if dst.shape != src.shape or dst.dtype != src.dtype:
                raise ValueError("Incompatible graph input")
            dst.copy_(src, non_blocking=True)
        self.graph.replay()
        return self.command.cpu().numpy()[0], self.history


@torch.inference_mode()
def examples(policy, count=16):
    from cleanjepa.worlds import Grid9PlanningWorld

    frames = []
    goals = []
    for level in LEVEL_FILES:
        world = Grid9PlanningWorld(level, num_tasks=count, seed=62494)
        world.reset()
        frames.append(world.render().permute(0, 2, 3, 1))
        goals.append(world.goal_frames().permute(0, 2, 3, 1))
    rgb = torch.cat(frames).contiguous()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        goal = policy.base.encoder(torch.cat(goals).contiguous().cuda()).float()
        p = policy.base.encoder(rgb.cuda()).float()
    hist = p[:, None].repeat(1, policy.base.hist_len, 1, 1)
    act = torch.zeros((len(p), policy.base.hist_len - 1, 2), device="cuda")
    return [(rgb[i : i + 1], goal[i : i + 1], hist[i : i + 1], act[i : i + 1]) for i in range(len(rgb))]


@torch.inference_mode()
def benchmark(policy, iters=1000):
    samples = examples(policy)
    fast = RealtimeGrid9(policy, samples[0])
    maxerr = 0.0
    for x, g, h, a in samples:
        logits, action, h2 = direct(policy, x.cuda(), g, h, a, fast.directions)
        got, h_graph = fast.act(x, g, h, a)
        maxerr = max(maxerr, float((logits - fast.logits).abs().max().item()))
        torch.testing.assert_close(logits, fast.logits, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(h2, h_graph, atol=1e-5, rtol=1e-5)
        np.testing.assert_array_equal(got, action[0].cpu().numpy())
    for i in range(100):
        fast.act(*samples[i % len(samples)])
    torch.cuda.synchronize()
    durations = []
    for i in range(iters):
        ts = time.perf_counter()
        fast.act(*samples[i % len(samples)])
        torch.cuda.synchronize()
        durations.append(1e3 * (time.perf_counter() - ts))
    summary = {f"p{n}_ms": round(float(np.percentile(durations, n)), 4) for n in (50, 95, 99)}
    return dict(
        summary,
        device=torch.cuda.get_device_name(),
        iters=iters,
        batch_size=1,
        graph=True,
        includes_rgb_upload=True,
        cached_goal_and_history=True,
        includes_cpu_command=True,
        checked_examples=len(samples),
        max_logit_error=maxerr,
        action_mismatches=0,
        samples_ms=np.round(durations, 5).tolist(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, default=Path("models/multimodal/grid9_recovery"))
    p.add_argument("--clean", type=Path, default=Path("/root/CleanJepa"))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 42, 3072])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    sys.path.insert(0, str(a.clean))
    a.out.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(0.12)
    for seed in a.seeds:
        path = a.models / f"recovered_s{seed}.pt"
        result = benchmark(restore(path).cuda())
        result.update(seed=seed, ckpt_sha256=sha(path), source_sha256=sha(Path(__file__)))
        write_report(a.out / f"graph_s{seed}.json", result)
        print({k: v for k, v in result.items() if k != "samples_ms"}, flush=True)


if __name__ == "__main__":
    main()
