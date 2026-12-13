"""Optional batch-one CUDA graphs for the fixed shared policy.

The source policy remains the authority. This is an inference adapter for one
caller at a time. Every graph receives fresh RGB observations, actuator history,
the previous observation code and the unused suffix of the last plan. Route
search, if enabled, runs on the host for each new pair. State returned to the
caller is independent of all capture buffers.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from .shared.interface import SIZE, controls, history, images
from .shared.model import STATE
from .shared.passage import Passage
from .shared.policy import PRIMARY


def phase(elapsed):
    # Feedback changes at 35 and 45. From 45 onward only the five-phase
    # horizon and the five-phase visibility probe depend on the clock.
    if elapsed < 0 or elapsed % 5:
        raise ValueError("Use whole blocks of five commands")
    return elapsed if elapsed < 45 else 45 + (elapsed - 45) % 25


class Captured:
    step = 5

    @torch.inference_mode()
    def __init__(self, agent):
        self.agent = agent
        self.device = torch.device(agent.device)
        self.guided = hasattr(agent, "field")
        if self.device.type != "cuda":
            raise ValueError("CUDA graph replay requires a CUDA controller")
        self.limit = None
        if self.guided:
            from .learned_paths import TRIALS
            from .mobility import Guided, Settings
            from .receding import CONFIGS
            from .retry import DEFAULT, Flexible

            if "decide" in vars(agent):
                raise ValueError("Graph replay requires the original decision rule")
            if type(agent) is Flexible:
                if agent.update != DEFAULT or agent.sampling != TRIALS["prior_focus"]:
                    raise ValueError("Unsupported retry schedule")
                self.limit = agent.update.after
            if (
                type(agent) not in (Guided, Flexible)
                or agent.recipe != CONFIGS["medium"]
                or agent.field.settings != Settings()
            ):
                raise ValueError("Unsupported calibrated controller")
        elif type(agent) is not Passage or agent.rule != PRIMARY:
            raise ValueError("Only the default shared policy can be replayed")
        self.allocate()

    @staticmethod
    def clock(t):
        return phase(t)

    @staticmethod
    def length(t):
        return 25 - t % 25

    @staticmethod
    def carry_count(t):
        return 25 - t % 25 if t % 25 else 0

    def allocate(self):
        self.meta = {**self.agent.meta, "cuda_graph": True}
        self.graphs = {}
        self.times = {}
        with torch.cuda.device(self.device):
            self.stream = torch.cuda.Stream(device=self.device)
            self.rgb = torch.zeros(1, SIZE, SIZE, 3, dtype=torch.uint8, device=self.device)
            self.goal = torch.zeros_like(self.rgb)
            self.actions = torch.zeros(1, 5, 5, device=self.device)
            self.last = torch.zeros(1, STATE, device=self.device)
            self.suffix = torch.zeros(1, 25, 5, device=self.device)
            self.route = torch.zeros_like(self.suffix)
            self.weight = torch.zeros(1, device=self.device)

    def forward(self, t):
        p = self.agent
        view = p.lens.read(self.rgb, self.goal)
        x, g = p.net.obs(torch.cat((self.rgb, self.goal))).chunk(2)
        old = self.last if t else x
        count = self.length(t)
        n = self.carry_count(t)
        prior = self.suffix[:, :n] if n else None
        known = torch.full_like(x[:, :1], float(t > 0))
        m = p.net.observe(x, old, self.actions, known)
        args = (x, g, self.actions, m, view, t, prior, old)
        if self.guided:

            def shift(base):
                w = self.weight * (1.0 - 2.0 * view.active).clamp(0, 1)
                return torch.lerp(base, self.route[:, :count], w[:, None, None])

            plan = p.decide(*args, guide=shift)
        else:
            plan = p.decide(*args)
        return x, plan

    @torch.inference_mode()
    def prepare(self, elapsed):
        if self.limit is not None and elapsed >= self.limit:
            raise ValueError("Long retries use eager inference")
        k = self.clock(elapsed)
        if k in self.graphs:
            return
        with torch.cuda.device(self.device):
            start = time.perf_counter()
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                for _ in range(3):
                    self.forward(k)
            self.stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.stream):
                code, plan = self.forward(k)
            self.graphs[k] = (graph, code, plan)
            self.times[k] = time.perf_counter() - start

    def calibrate(self, t, m, first, last, recent):
        count = self.length(t)
        measurement = self.agent.lens.measure(torch.cat((self.rgb, self.goal))).cpu().numpy()
        moved = self.agent.field.movement(
            first[0], last[0], measurement, m[3] if t else None, recent[0], count
        )
        if moved is None:
            self.weight.zero_()
            self.route.zero_()
            return None
        route, confidence, carry = moved
        self.weight.fill_(float(np.float32(confidence)))
        self.route[0, :count].copy_(torch.from_numpy(np.asarray(route, np.float32)))
        return carry

    @torch.inference_mode()
    def recurrent(self, obs, memory):
        if any(len(z) != 1 for z in (obs.current, obs.goal, obs.history, memory)):
            raise ValueError("Batch one only")
        m = memory[0]
        t = m[0] if m is not None else 0
        # The longer retry changes both the plan length and the proposal
        # noise. Keep its full clock and unmodified state in eager mode.
        if self.limit is not None and t >= self.limit:
            return self.agent.recurrent(obs, memory)
        k = self.clock(t)
        if bool(t) != obs.replan:
            raise ValueError("Incorrect reset or clock")
        first, last, recent = images(obs.current), images(obs.goal), history(obs.history)
        with torch.cuda.device(self.device):
            self.rgb.copy_(torch.from_numpy(first))
            self.goal.copy_(torch.from_numpy(last))
            self.actions.copy_(torch.from_numpy(recent))
            if t:
                self.last[0].copy_(m[1])
                count = self.carry_count(t)
                if m[2].shape != (count, 5):
                    raise ValueError("Incorrect suffix")
                if count:
                    self.suffix[0, :count].copy_(m[2])
            carry = self.calibrate(t, m, first, last, recent) if self.guided else None
            self.prepare(k)
            graph, code, plan = self.graphs[k]
            graph.replay()
            state = (t + 5, code[0].clone(), plan[0, 5:].clone())
            if self.guided:
                state = (*state, carry)
            return controls(plan, obs.history.shape[-1], 1), [state]
