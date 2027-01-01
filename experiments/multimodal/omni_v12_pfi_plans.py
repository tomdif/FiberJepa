"""Open-loop at 25 real commands between images, and a separate frequent
feedback control. All actors observe only the current and goal RGB.
"""

from pathlib import Path
from unittest.mock import patch

import torch

from . import omni_v12_ham_eval as push
from .omni_v12_cache import file_digest
from .omni_v12_control import DirectJEPA
from .omni_v12_cycle import read
from .omni_v12_evaluate import VisualAgent
from .omni_v12_pfi_filtered import NEW
from .omni_v12_pfi_split import OUT
from .omni_v12_shoot import limit


class DirectOpen(VisualAgent):
    @torch.inference_mode()
    def decide(self, rgb):
        z = self.encode(rgb)
        history = torch.from_numpy(self.prev)[None].to(self.device)
        actions = []
        for _ in range(5):
            u = self.model.commands(z, self.goal, history).clamp(-1, 1)
            z = self.model.next_state(z, u, history)
            actions.append(u)
            history = u[:, -self.model.history :]
        path = torch.cat(actions, dim=1)[0, :25].cpu().numpy()
        self.prev = path[-self.model.history :].copy()
        return path


class PushOpen(push.CleanPlan):
    @torch.inference_mode()
    def decide(self, rgb):
        z = self.actor.encode(rgb)
        if self.actor.last is not None and z[0, 7] < 250:
            z[:, :2] = self.actor.last[:, :2]
        self.actor.last = z
        prev = self.actor.prev
        g = self.actor.goal
        n = self.width
        center = self.guess(z, prev)
        u = center + torch.randn((n, self.h, 2), generator=self.rng) * 0.23
        u[n // 3 :] = torch.randn((n - n // 3, self.h, 2), generator=self.rng) * 0.28
        u[0] = center[0]
        u[1] = 0.0
        for j in range(self.rounds):
            u = limit(u, 0.52)
            score = self.score(z, prev[:, -1], g, u)
            elite = u[score.topk(n // 12, largest=False).indices]
            if j + 1 == self.rounds:
                break
            # Vary entire continuous proposals as well as individual controls.
            noise = torch.randn(u.shape, generator=self.rng)
            u = elite[torch.randint(len(elite), (n,), generator=self.rng)] + noise * (0.17 * 0.74**j)
            u[: len(elite)] = elite
            u[len(elite)] = elite[:6].mean(0)
        path = elite[:1].repeat_interleave(3, dim=1)
        path = torch.cat((path, torch.zeros(1, 1, 2)), dim=1)
        assert path.shape == (1, 25, 2)
        self.actor.prev = path[:, -3:]
        return path[0].numpy()


def load(task, method, s):
    if task == "pusht":
        assert method in ["feedback", "open"]
        with patch.object(push, "NEW", NEW):
            agent, weights = push.checkpoint(s)
        if method == "open":
            with patch.object(push, "NEW", NEW):
                agent = PushOpen(agent.actor.model, agent.impulse)
            agent.h = 8
            agent.width = 240
            agent.rounds = 8
        weights["calibration"] = file_digest(NEW / "motor_color.json")
        return agent, weights
    root = OUT / task
    folder = root / f"{'inverse' if method == 'inverse' else 'joint'}_{s}"
    cfg = read(folder / "run.json")
    assert cfg["split"] == file_digest(root / "panels.json") and cfg["seed"] == s
    assert cfg["driver"] == file_digest(Path(__file__).with_name("omni_v12_pfi_direct.py"))
    assert cfg["forward"] == (0.0 if method == "inverse" else 0.25)
    ck = folder / f"model_{cfg['steps']}.pt"
    state = torch.load(ck, map_location="cpu", weights_only=True)
    assert (
        state["step"] == cfg["steps"]
        and state["meta"]["seed"] == s
        and state["meta"]["split"] == cfg["split"]
    )
    m = DirectJEPA(**state["cfg"])
    m.load_state_dict(state["state"])
    cls = DirectOpen if method == "open" else VisualAgent
    return cls(m.eval().to(memory_format=torch.channels_last), "cpu"), dict(
        sha=file_digest(ck), train=file_digest(folder / "run.json")
    )
