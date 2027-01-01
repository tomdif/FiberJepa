"""OmniFiber-JEPA v8: Decisive Autonomous Unfamiliar-Physics Discovery & Online Self-Correction Benchmark.

Directly tests LeCun's 2022 Autonomous Machine Intelligence proposal and extends V-JEPA 2-AC from static
pretrained planning to closed-loop active physical discovery & non-forgetting world-model self-correction.

Protocol (ZERO oracle physics labels, ZERO world IDs at deployment, ZERO simulator state fed to policy,
100% frozen `fiber_v6_omni.pt` base checkpoint — `max_abs_diff == 0.0` on all 172.4M base parameters):

  6 Unfamiliar Physics Worlds (covering ALL 5 physical perturbation axes):
    1. `pusht_shape_L`        — Changed object shape (unseen L-block + scale + color)
    2. `pusht_heavy_ice`      — Changed mass (5x) + rotational inertia (5x) + slippery damping (0.85) + friction (0.9)
    3. `pusht_rot90_obstacle` — Changed action dynamics (90-deg rotated) + new immovable physical obstacle pillar
    4. `tworoom_horiz_rot135` — Changed obstacle geometry (horizontal wall + doorway) + 135-deg anisotropic actions
    5. `reacher_viscous_inv`  — Changed MuJoCo arm mass (3x) + viscous damping (8x) + swapped/inverted motors
    6. `cube_ice_rot90`       — Changed MuJoCo cube mass (5x) + ice friction (0.05) + 90-deg rotated EE actions

  5 Decisive Quantitative Criteria Measured:
    1. Counterfactual consequence prediction from identical starting states (6-way ID acc, pairwise acc, MSE, delta cos)
    2. Recognizing wrong predictions online (zero-label Surprise AUROC + calibration curve across interaction rounds)
    3. Adapting internal world model purely from own goal-directed experience (R0 frozen -> R1 -> R2 -> R3 unseen goals)
    4. Solving increasingly long tasks using learned H-Fiber subgoal abstractions (d=12 -> 25 -> 45 -> 70 ladder)
    5. Retaining previous capabilities (base max_abs_diff == 0.0 + zero-world-ID Bayesian regime selection + live 4-sim retention)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pymunk
import torch
from torch import Tensor
from torch.nn import functional as F

from fiber.data import Archive
from fiber.evaluate import close_env, make_env
from fiberjepa import omni_v5, omni_v6, omni_v8

from . import goal_run

BLOCK = 4
ACT_C = 8


def _auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Exact Mann-Whitney AUROC (1.0 = perfect separation, 0.5 = random)."""
    pos = np.asarray(pos, dtype=np.float64).ravel()
    neg = np.asarray(neg, dtype=np.float64).ravel()
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / (len(pos) * len(neg)))


def _pad_action(act: np.ndarray) -> np.ndarray:
    out = np.zeros((*act.shape[:-1], ACT_C), dtype=np.float32)
    out[..., : act.shape[-1]] = act
    return out


def _domain_mask(act_dim: int, device: torch.device) -> Tensor:
    m = torch.zeros((1, ACT_C), device=device, dtype=torch.float32)
    m[0, :act_dim] = 1.0
    return m


# ---------------------------------------------------------------------------
# 6 Real Live Unfamiliar Physics Environments (Pure RGB Observation Boundary!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WorldSpec:
    name: str
    base_domain: str
    act_dim: int
    axes_tested: str
    default_horizon_steps: int = 20
    eval_budget: int = 44


UNFAMILIAR_WORLDS: tuple[WorldSpec, ...] = (
    WorldSpec(
        name="pusht_shape_L",
        base_domain="pusht",
        act_dim=2,
        axes_tested="unseen_object_shape_L + scale + color",
        default_horizon_steps=20,
        eval_budget=48,
    ),
    WorldSpec(
        name="pusht_heavy_ice",
        base_domain="pusht",
        act_dim=2,
        axes_tested="5x_mass + 5x_inertia + ice_damping_0.85 + high_friction_0.9",
        default_horizon_steps=20,
        eval_budget=48,
    ),
    WorldSpec(
        name="pusht_rot90_obstacle",
        base_domain="pusht",
        act_dim=2,
        axes_tested="rotated_90deg_actions + physical_obstacle_pillar",
        default_horizon_steps=20,
        eval_budget=48,
    ),
    WorldSpec(
        name="tworoom_horiz_rot135",
        base_domain="tworoom",
        act_dim=2,
        axes_tested="horizontal_wall_obstacle + shifted_door + 135deg_anisotropic_actions",
        default_horizon_steps=25,
        eval_budget=50,
    ),
    WorldSpec(
        name="reacher_viscous_inv",
        base_domain="reacher",
        act_dim=2,
        axes_tested="3x_mujoco_mass + 8x_viscous_damping + swapped_inverted_motors",
        default_horizon_steps=20,
        eval_budget=48,
    ),
    WorldSpec(
        name="cube_ice_rot90",
        base_domain="cube",
        act_dim=5,
        axes_tested="5x_cube_mass + ice_table_friction_0.05 + rotated_90deg_ee_actions",
        default_horizon_steps=20,
        eval_budget=48,
    ),
)


class UnfamiliarPhysicsEnv:
    """Real live physics wrapper with strict RGB-only policy boundary and deterministic reset/goal checks."""

    def __init__(self, spec: WorldSpec):
        self.spec = spec
        self.env = make_env(spec.base_domain)
        self.u = getattr(self.env, "unwrapped", self.env)
        self._pillar_pos = (240.0, 260.0)
        self._pillar_r = 26.0
        self._saved_reacher_mass: np.ndarray | None = None
        self._saved_reacher_damp: np.ndarray | None = None
        self._saved_cube_mass: np.ndarray | None = None
        self._saved_cube_inertia: np.ndarray | None = None
        self._saved_cube_fric: np.ndarray | None = None
        self._goal_rgb: np.ndarray | None = None
        self._goal_ref: np.ndarray | None = None

    def close(self) -> None:
        close_env(self.env)

    def _transform_action(self, act: np.ndarray) -> np.ndarray:
        a = np.asarray(act, dtype=np.float64).copy()
        name = self.spec.name
        if name == "pusht_rot90_obstacle":
            return np.array([-a[1], a[0]], dtype=np.float64)
        if name == "tworoom_horiz_rot135":
            ang = math.radians(135.0)
            c, s = math.cos(ang), math.sin(ang)
            ax, ay = a[0] * 1.0, a[1] * 0.55
            return np.array([c * ax - s * ay, s * ax + c * ay], dtype=np.float64)
        if name == "reacher_viscous_inv":
            return np.array([-a[1] * 0.85, a[0] * 0.85], dtype=np.float64)
        if name == "cube_ice_rot90":
            out = a.copy()
            out[0] = -a[1]
            out[1] = a[0]
            return out
        return a

    def _apply_physics_mods(self) -> None:
        name = self.spec.name
        u = self.u
        if name == "pusht_heavy_ice":
            u.block.mass = 5.0
            u.block.moment = 15000.0
            u.space.damping = 0.85
            for sh in u.block.shapes:
                sh.friction = 0.90
        elif name == "pusht_rot90_obstacle":
            body = pymunk.Body(body_type=pymunk.Body.STATIC)
            body.position = self._pillar_pos
            shape = pymunk.Circle(body, self._pillar_r)
            shape.friction = 0.8
            shape.elasticity = 0.2
            u.space.add(body, shape)
        elif name == "reacher_viscous_inv":
            p = u.env.physics
            if self._saved_reacher_mass is None:
                self._saved_reacher_mass = p.model.body_mass.copy()
                self._saved_reacher_damp = p.model.dof_damping.copy()
            p.model.body_mass[:] = self._saved_reacher_mass * 3.0
            p.model.dof_damping[:] = np.maximum(self._saved_reacher_damp * 8.0, 0.08)
        elif name == "cube_ice_rot90":
            m = u.model
            if self._saved_cube_mass is None:
                self._saved_cube_mass = m.body_mass.copy()
                self._saved_cube_inertia = m.body_inertia.copy()
                self._saved_cube_fric = m.geom_friction.copy()
            # Explicitly target movable cube `object_0` (NEVER mocap marker `object_target_0`!)
            cube_bid = m.body("object_0").id
            assert m.body(cube_bid).name == "object_0", f"Unexpected cube body: {m.body(cube_bid).name}"
            m.body_mass[:] = self._saved_cube_mass.copy()
            m.body_inertia[:] = self._saved_cube_inertia.copy()
            m.body_mass[cube_bid] = float(self._saved_cube_mass[cube_bid]) * 5.0
            m.body_inertia[cube_bid] = self._saved_cube_inertia[cube_bid] * 5.0
            m.geom_friction[:] = self._saved_cube_fric.copy()
            m.geom_friction[:, 0] = 0.05

    def render_rgb(self) -> np.ndarray:
        img = np.ascontiguousarray(self.env.render())
        if self.spec.name == "pusht_rot90_obstacle":
            h, w = img.shape[:2]
            cx = int(round(self._pillar_pos[0] * w / 512.0))
            cy = int(round(self._pillar_pos[1] * h / 512.0))
            rad = max(4, int(round(self._pillar_r * w / 512.0)))
            img = img.copy()
            cv2.circle(img, (cx, cy), rad, (55, 65, 81), -1)
            cv2.circle(img, (cx, cy), rad, (15, 23, 42), 2)
        return img

    def _reset_world_base(self, seed: int) -> None:
        name = self.spec.name
        u = self.u
        if name == "pusht_shape_L":
            # Force unseen L-shaped block (shape index 1 = 'L'), larger scale, distinct color
            u.variation_space["block"]["shape"].set_init_value(1)
            u.variation_space["block"]["scale"].set_init_value(np.float32(36.0))
            u.variation_space["block"]["color"].set_init_value(np.array([210, 90, 40], dtype=np.uint8))
            self.env.reset(seed=seed)
        elif name == "tworoom_horiz_rot135":
            # Force horizontal dividing wall (axis=1) with thick wall and clear central-offset doorway
            u.variation_space["wall"]["axis"].set_init_value(1)
            u.variation_space["wall"]["thickness"].set_init_value(16)
            u.variation_space["door"]["number"].set_init_value(1)
            u.variation_space["door"]["position"].set_init_value(np.array([150, 150, 150], dtype=np.int64))
            u.variation_space["door"]["size"].set_init_value(np.array([18, 18, 18], dtype=np.int64))
            self.env.reset(seed=seed)
            u._cache_params()
        else:
            self.env.reset(seed=seed)
        self._apply_physics_mods()

    def _snapshot_state(self) -> dict:
        d = self.spec.base_domain
        u = self.u
        if d == "pusht":
            return {
                "state": np.asarray(u._get_obs(), dtype=np.float64).copy(),
                "agent_vel": (float(u.agent.velocity.x), float(u.agent.velocity.y)),
                "agent_ang_vel": float(u.agent.angular_velocity),
                "block_vel": (float(u.block.velocity.x), float(u.block.velocity.y)),
                "block_ang_vel": float(u.block.angular_velocity),
            }
        if d == "tworoom":
            return {"pos": u.agent_position.detach().cpu().numpy().astype(np.float32).copy()}
        if d == "reacher":
            p = u.env.physics
            return {"qpos": p.data.qpos.copy(), "qvel": p.data.qvel.copy()}
        if d == "cube":
            return {"qpos": u.data.qpos.copy(), "qvel": u.data.qvel.copy()}
        raise ValueError(d)

    def _restore_state(self, snap: dict) -> None:
        d = self.spec.base_domain
        u = self.u
        if d == "pusht":
            u._set_state(snap["state"])
            u.agent.velocity = snap.get("agent_vel", (0.0, 0.0))
            u.agent.angular_velocity = float(snap.get("agent_ang_vel", 0.0))
            u.block.velocity = snap.get("block_vel", (0.0, 0.0))
            u.block.angular_velocity = float(snap.get("block_ang_vel", 0.0))
            u.agent.force = (0.0, 0.0)
            u.agent.torque = 0.0
            u.block.force = (0.0, 0.0)
            u.block.torque = 0.0
        elif d == "tworoom":
            u.agent_position = torch.as_tensor(snap["pos"], dtype=torch.float32)
        elif d == "reacher":
            import mujoco

            p = u.env.physics
            mujoco.mj_resetData(p.model.ptr, p.data.ptr)
            p.data.qpos[:] = snap["qpos"]
            p.data.qvel[:] = snap["qvel"]
            mujoco.mj_forward(p.model.ptr, p.data.ptr)
        elif d == "cube":
            import mujoco

            mujoco.mj_resetData(u.model, u.data)
            u.data.qpos[:] = snap["qpos"]
            u.data.qvel[:] = snap["qvel"]
            mujoco.mj_forward(u.model, u.data)

    def _smooth_random_actions(self, rng: np.random.Generator, steps: int) -> np.ndarray:
        """Generate physically smooth continuous rollout to construct 100% reachable visual goals."""
        acts = np.zeros((steps, self.spec.act_dim), dtype=np.float32)
        cur = rng.uniform(-0.9, 0.9, size=(self.spec.act_dim,)).astype(np.float32)
        for t in range(steps):
            if t % 6 == 0:
                cur = rng.uniform(-0.95, 0.95, size=(self.spec.act_dim,)).astype(np.float32)
            acts[t] = np.clip(cur + rng.normal(0.0, 0.15, size=(self.spec.act_dim,)), -1.0, 1.0)
        return acts

    def reset_task(
        self, seed: int, horizon_steps: int | None = None
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """Reset to a deterministic start and construct a 100% physically reachable visual goal `d` steps away.

        Returns `(start_rgb, goal_rgb, start_snapshot)` — ONLY `start_rgb` and `goal_rgb` enter the model!
        """
        h = int(horizon_steps or self.spec.default_horizon_steps)
        rng = np.random.default_rng(seed * 9973 + 17)
        self._reset_world_base(seed=seed)

        if self.spec.base_domain == "tworoom":
            # Construct clean start/target pairs matching exact horizon ladder (including cross-room detours!)
            u = self.u
            if h >= 40:
                # Cross-room detour across horizontal wall (y=112): start top-left/right, goal bottom opposite!
                top_side = (seed % 2) == 0
                y0 = float(rng.uniform(26.0, 74.0)) if top_side else float(rng.uniform(150.0, 196.0))
                yg = float(rng.uniform(150.0, 196.0)) if top_side else float(rng.uniform(26.0, 74.0))
                if h >= 60:
                    # Far opposite side from doorway (door at x=150 -> start far left x in [25, 65])
                    x0 = float(rng.uniform(26.0, 62.0))
                    xg = float(rng.uniform(26.0, 70.0))
                else:
                    x0 = float(rng.uniform(50.0, 175.0))
                    xg = float(rng.uniform(50.0, 175.0))
                s_pos = np.array([x0, y0], dtype=np.float32)
                g_pos = np.array([xg, yg], dtype=np.float32)
            else:
                # Same-side reachable goal at Euclidean distance scaled to horizon h
                top_side = (seed % 2) == 0
                y_lo, y_hi = (26.0, 88.0) if top_side else (138.0, 196.0)
                s_pos = np.array(
                    [float(rng.uniform(35.0, 185.0)), float(rng.uniform(y_lo, y_hi))],
                    dtype=np.float32,
                )
                target_dist = 32.0 if h <= 15 else 68.0
                ang = float(rng.uniform(0, 2 * math.pi))
                g_pos = np.array(
                    [
                        float(np.clip(s_pos[0] + target_dist * math.cos(ang), 24.0, 198.0)),
                        float(np.clip(s_pos[1] + target_dist * math.sin(ang), y_lo, y_hi)),
                    ],
                    dtype=np.float32,
                )
            u.agent_position = torch.as_tensor(g_pos, dtype=torch.float32)
            u.target_position = torch.as_tensor(g_pos, dtype=torch.float32)
            goal_rgb = self.render_rgb()
            u.agent_position = torch.as_tensor(s_pos, dtype=torch.float32)
            start_snap = self._snapshot_state()
            start_rgb = self.render_rgb()
            self._goal_rgb = goal_rgb
            self._goal_ref = g_pos.copy()
            return start_rgb, goal_rgb, start_snap

        if self.spec.base_domain == "pusht":
            # Place agent near block so smooth rollout reliably pushes the unseen shape / heavy ice block!
            u = self.u
            bx = float(rng.uniform(165.0, 345.0))
            by = float(rng.uniform(165.0, 345.0))
            if self.spec.name == "pusht_rot90_obstacle":
                # Keep start clear of physical obstacle pillar at (240, 260)
                if math.hypot(bx - self._pillar_pos[0], by - self._pillar_pos[1]) < 78.0:
                    bx = 145.0 if bx < 240.0 else 355.0
            ang = float(rng.uniform(-math.pi, math.pi))
            off_ang = float(rng.uniform(0.0, 2 * math.pi))
            ax = float(np.clip(bx + 52.0 * math.cos(off_ang), 60.0, 450.0))
            ay = float(np.clip(by + 52.0 * math.sin(off_ang), 60.0, 450.0))
            init_state = np.array([ax, ay, bx, by, ang, 0.0, 0.0], dtype=np.float64)
            u._set_state(init_state)

        start_snap = self._snapshot_state()
        start_rgb = self.render_rgb()

        # Execute physically valid rollout of length `h` in the unfamiliar physics to produce exact reachable goal!
        roll_acts = self._smooth_random_actions(rng, h)
        if self.spec.base_domain == "pusht":
            # Aim toward block first half so goal actually involves real object contact & displacement!
            st0 = start_snap["state"]
            dir_b = np.array([st0[2] - st0[0], st0[3] - st0[1]], dtype=np.float32)
            nrm = float(np.linalg.norm(dir_b)) + 1e-6
            dir_u = dir_b / nrm
            for t in range(h):
                if t < max(8, h // 2):
                    a_raw = np.clip(dir_u * 0.90 + rng.normal(0, 0.12, size=2), -1.0, 1.0)
                else:
                    a_raw = roll_acts[t]
                self.env.step(a_raw.astype(np.float64))
        elif self.spec.base_domain == "reacher":
            # Persistent strong joint torque sweep so viscous 3x-mass arm reaches genuinely distant goal (>= 0.65 rad)!
            s0_dir = rng.choice([-1.0, 1.0], size=(2,)).astype(np.float64)
            mag = rng.uniform(0.75, 1.0, size=(2,)).astype(np.float64)
            for _ in range(max(h, 28)):
                self.env.step(np.clip(s0_dir * mag, -1.0, 1.0))
        elif self.spec.base_domain == "cube":
            # Construct a 100% NON-PRE-SOLVED movable-cube goal (>= 0.08 m displaced from start on the ice table!)
            import mujoco

            cube_jnt = self.u.data.joint("object_joint_0")
            start_cube_pos = np.asarray(cube_jnt.qpos[:3], dtype=np.float64).copy()
            # Pick a guaranteed valid non-pre-solved goal on the table with >= 0.085 m displacement from start!
            goal_cube_pos = start_cube_pos.copy()
            for _ in range(32):
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                disp_r = float(rng.uniform(0.090, 0.140))
                cand = start_cube_pos.copy()
                cand[0] = float(np.clip(start_cube_pos[0] + disp_r * math.cos(ang), 0.30, 0.56))
                cand[1] = float(np.clip(start_cube_pos[1] + disp_r * math.sin(ang), -0.18, 0.18))
                if float(np.linalg.norm(cand[:2] - start_cube_pos[:2])) >= 0.085:
                    goal_cube_pos = cand
                    break
            else:
                # Corner fallback: move directly toward table center (0.43, 0.0) by 0.11 m!
                to_c = np.array([0.43 - start_cube_pos[0], 0.0 - start_cube_pos[1]], dtype=np.float64)
                to_c /= max(float(np.linalg.norm(to_c)), 1e-6)
                goal_cube_pos[0] = float(np.clip(start_cube_pos[0] + 0.11 * to_c[0], 0.30, 0.56))
                goal_cube_pos[1] = float(np.clip(start_cube_pos[1] + 0.11 * to_c[1], -0.18, 0.18))
            assert float(np.linalg.norm(goal_cube_pos[:3] - start_cube_pos[:3])) >= 0.075, (
                f"Cube goal too close to start: {start_cube_pos} -> {goal_cube_pos}"
            )
            # Set movable cube to goal pose & update target mocap so visual goal frame clearly shows displaced cube!
            cube_jnt.qpos[:3] = goal_cube_pos
            self.u.set_target_pos(0, goal_cube_pos, np.asarray(cube_jnt.qpos[3:7], dtype=np.float64))
            mujoco.mj_forward(self.u.model, self.u.data)
        else:
            for t in range(h):
                self.env.step(roll_acts[t].astype(np.float64))

        goal_snap = self._snapshot_state()
        if self.spec.base_domain == "pusht":
            self.u._set_goal_state(goal_snap["state"])
            self._goal_ref = goal_snap["state"].copy()
        elif self.spec.base_domain == "reacher":
            self.env.set_target_qpos(goal_snap["qpos"])
            self._goal_ref = goal_snap["qpos"].copy()
        elif self.spec.base_domain == "cube":
            # Record exact movable cube `object_joint_0` 3D xyz as goal reference!
            self._goal_ref = np.asarray(self.u.data.joint("object_joint_0").qpos[:3], dtype=np.float64).copy()
        goal_rgb = self.render_rgb()

        # Restore back to exact starting state with brand-new fresh physics space (zero residual velocity/cache!)
        if self.spec.base_domain == "pusht":
            self._reset_world_base(seed=seed)
            self.u._set_goal_state(self._goal_ref)
        self._restore_state(start_snap)
        if self.spec.base_domain == "cube":
            q_c = np.asarray(self.u.data.joint("object_joint_0").qpos, dtype=np.float64)
            self.u.set_target_pos(0, self._goal_ref, q_c[3:7])
            assert float(np.linalg.norm(q_c[:3] - self._goal_ref)) >= 0.075, "Cube start already near goal!"
        start_rgb = self.render_rgb()
        self._goal_rgb = goal_rgb
        return start_rgb, goal_rgb, start_snap

    def _pusht_goal_metrics(self) -> tuple[float, float, float]:
        """State-based evaluator only. No policy inputs are produced here."""
        if self.spec.base_domain != "pusht" or self._goal_ref is None:
            raise ValueError("Expected a configured PushT episode")
        cur = np.asarray(self.u._get_obs(), dtype=np.float64)
        # Standard PushT block+agent match check (works identically across unseen L/Z/+/T shapes!)
        pos_err = float(np.linalg.norm(cur[2:4] - self._goal_ref[2:4]))
        ang_diff = abs(((cur[4] - self._goal_ref[4] + math.pi) % (2 * math.pi)) - math.pi)
        ag_err = float(np.linalg.norm(cur[:2] - self._goal_ref[:2]))
        dist = pos_err + 25.0 * ang_diff + 0.25 * ag_err
        return pos_err, ang_diff, dist

    def step_policy_action(self, act: np.ndarray) -> tuple[np.ndarray, bool, float]:
        """Execute policy action (in agent's action coordinates) -> (next_rgb, success, goal_dist)."""
        a_clipped = np.clip(np.asarray(act, dtype=np.float64)[: self.spec.act_dim], -1.0, 1.0)
        a_phys = self._transform_action(a_clipped)
        _, _, done, _, info = self.env.step(a_phys)
        rgb = self.render_rgb()

        d = self.spec.base_domain
        if d == "pusht":
            pos_err, ang_diff, dist = self._pusht_goal_metrics()
            ok = bool(done) or (pos_err < 28.0 and ang_diff < 0.45)
            return rgb, ok, dist
        if d == "tworoom":
            cur_p = self.u.agent_position.detach().cpu().numpy()
            dist = float(np.linalg.norm(cur_p - self._goal_ref))
            return rgb, dist < 18.0, dist
        if d == "reacher":
            q = self.u.env.physics.data.qpos
            diff = np.abs(((q - self._goal_ref + math.pi) % (2 * math.pi)) - math.pi)
            dist = float(np.linalg.norm(diff))
            return rgb, bool(done) or dist < 0.22, dist
        if d == "cube":
            # Score STRICTLY on movable cube `object_joint_0` 3D position (< 0.04 m, matching OGBench/CLEAR Moderate)!
            cube_pos = np.asarray(self.u.data.joint("object_joint_0").qpos[:3], dtype=np.float64)
            cube_err = float(np.linalg.norm(cube_pos - self._goal_ref))
            return rgb, cube_err <= 0.04, cube_err
        return rgb, bool(done), 0.0


# ---------------------------------------------------------------------------
# Vision Encoder Helper & World-Model CEM / H-Fiber Planner
# ---------------------------------------------------------------------------


@torch.no_grad()
def encode_patch(
    ssl: omni_v5.PureSSLLargeBackbones,
    disreg: omni_v5.VisionDISRegV5,
    rgb_u8: np.ndarray,
) -> Tensor:
    _, d_raw = ssl.encode_rgb_world(torch.from_numpy(np.ascontiguousarray(rgb_u8))[None])
    return disreg.encode_patches(d_raw)


@torch.inference_mode()
def plan_cem_block(
    world: omni_v5.OmniPatchDynamicsV5,
    critic: omni_v5.OmniValueCriticV5,
    hier: omni_v6.OmniHierarchyV6,
    p0: Tensor,
    vel0: Tensor,
    p_goal: Tensor,
    mask: Tensor,
    *,
    adapter: omni_v8.OmniOnlinePhysicsAdapter | None = None,
    use_hierarchy: bool = False,
    k_samples: int = 192,
    rounds: int = 3,
    horizon_blocks: int = 4,
    lam_u: float = 0.20,
    lam_critic: float = 0.04,
    lam_subgoal: float = 0.25,
    explore_noise: float = 0.0,
) -> np.ndarray:
    """Receding-horizon Fiber-DCT CEM planner supporting both frozen base and online-adapted physics."""
    dev = p0.device
    act_dim = int(mask.sum().item())
    # Optionally compute 2-level hierarchical subgoal abstraction for long-horizon detour planning!
    p_sub: Tensor | None = None
    d_cur_goal = 0.0
    if use_hierarchy:
        if adapter is None:
            p_sub, _, _ = hier(p0, p_goal)
            d_cg, _ = critic.distance(p0, p_goal)
        else:
            p_sub = adapter.predict_subgoal(hier, p0, p_goal)
            d_cg = adapter.predict_distance(critic, p0, p_goal)
        d_cur_goal = float(d_cg.item())
        # Recursive quarter-way subgoal chaining when goal is far away (> ~24 steps / cross-room!)
        if d_cur_goal > 0.75:
            if adapter is None:
                p_sub, _, _ = hier(p0, p_sub)
            else:
                p_sub = adapter.predict_subgoal(hier, p0, p_sub)

    # Smooth low-frequency DCT proposal mean & std over [H, 4, 8]
    mu = torch.zeros((horizon_blocks, BLOCK, ACT_C), device=dev)
    std = torch.full((horizon_blocks, BLOCK, ACT_C), 0.72, device=dev)

    best_act = torch.zeros((BLOCK, ACT_C), device=dev)
    best_cost = float("inf")

    for rd in range(rounds):
        eps = torch.randn((k_samples, horizon_blocks, BLOCK, ACT_C), device=dev)
        # Smooth within each 4-step block so trajectories are physically coherent
        eps = 0.65 * eps + 0.35 * eps.mean(dim=2, keepdim=True)
        cand = (mu[None] + std[None] * eps).clamp(-1.0, 1.0) * mask[None, None, :]
        if rd == 0:
            # Include 8 pure directional / zero anchors for guaranteed initial exploration
            cand[0].zero_()
            if act_dim >= 2 and k_samples >= 12:
                for idx_a, ang in enumerate(np.linspace(0, 2 * math.pi, 8, endpoint=False), 1):
                    cand[idx_a, :, :, 0] = math.cos(ang) * 0.85
                    cand[idx_a, :, :, 1] = math.sin(ang) * 0.85

        p0_e = p0.expand(k_samples, -1, -1)
        v0_e = vel0.expand(k_samples, -1, -1)
        m_e = mask.expand(k_samples, -1)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            if adapter is None:
                pm, pa, pb = world.rollout_twin(p0_e, v0_e, cand, m_e)
            else:
                pm, pa, pb = adapter.rollout_twin(world, p0_e, v0_e, cand, m_e)

            # Terminal + best-intermediate patch distance to visual goal
            d_all = (pm.float() - p_goal[:, None].float()).square().mean(dim=(2, 3))  # [K, H]
            cost = 0.65 * d_all[:, -1] + 0.35 * d_all.amin(dim=1)

            # Epistemic uncertainty penalty (twin-head disagreement)
            u_ep = (pa.float() - pb.float()).square().mean(dim=(1, 2, 3))
            cost = cost + lam_u * u_ep

            # Calibrated geodesic distance critic (adapted when adapter present!)
            if lam_critic > 0.0:
                p_end = pm[:, -1]
                if adapter is None:
                    d_c, _ = critic.distance(p_end, p_goal.expand(k_samples, -1, -1))
                else:
                    d_c = adapter.predict_distance(critic, p_end, p_goal.expand(k_samples, -1, -1))
                cost = cost + lam_critic * d_c.float()

            # Learned H-Fiber intermediate subgoal abstraction guidance (Criterion #4!)
            if use_hierarchy and p_sub is not None:
                d_sub = (pm[:, -1].float() - p_sub.float()).square().mean(dim=(1, 2))
                w_sub = lam_subgoal * (1.8 if d_cur_goal > 0.75 else 1.0)
                w_crit_h = 0.25 if d_cur_goal > 0.75 else lam_critic
                if adapter is None:
                    d_c_h, _ = critic.distance(pm[:, -1], p_goal.expand(k_samples, -1, -1))
                else:
                    d_c_h = adapter.predict_distance(critic, pm[:, -1], p_goal.expand(k_samples, -1, -1))
                cost = cost + w_sub * d_sub + w_crit_h * d_c_h.float()

        top_v, top_i = torch.topk(cost, k=max(8, k_samples // 10), largest=False)
        if float(top_v[0].item()) < best_cost:
            best_cost = float(top_v[0].item())
            best_act = cand[top_i[0], 0].detach().clone()
        elites = cand[top_i]
        mu = 0.7 * elites.mean(dim=0) + 0.3 * mu
        std = (0.7 * elites.std(dim=0).clamp(0.12, 0.85) + 0.3 * std)

    out = best_act[:, :act_dim].detach().cpu().numpy().astype(np.float32)
    if explore_noise > 0.0:
        out = np.clip(out + np.random.normal(0.0, explore_noise, size=out.shape), -1.0, 1.0)
    return out


# ---------------------------------------------------------------------------
# Criterion #1: Counterfactual Consequence Prediction from Identical States
# ---------------------------------------------------------------------------


@torch.inference_mode()
def eval_counterfactuals(
    env: UnfamiliarPhysicsEnv,
    ssl: omni_v5.PureSSLLargeBackbones,
    disreg: omni_v5.VisionDISRegV5,
    world: omni_v5.OmniPatchDynamicsV5,
    adapter: omni_v8.OmniOnlinePhysicsAdapter | None,
    device: torch.device,
    *,
    n_starts: int = 12,
    k_branches: int = 6,
    horizon_blocks: int = 2,
    seed_base: int = 70000,
) -> dict:
    """From identical starting states, execute K distinct action branches and test consequence prediction!"""
    mask = _domain_mask(env.spec.act_dim, device)
    rng = np.random.default_rng(seed_base + 101)
    mses, delta_cos_list = [], []
    id_hits, id_tot = 0, 0
    pair_hits, pair_tot = 0, 0

    for i in range(n_starts):
        rgb0, _, snap0 = env.reset_task(seed=seed_base + i)
        p0 = encode_patch(ssl, disreg, rgb0)
        vel0 = torch.zeros_like(p0)

        # Construct K genuinely distinct directional / multi-DoF 2-block action sequences
        # CRITICAL: sample all K sequences BEFORE executing so execution order is 100% decoupled,
        # and perform a brand-new FRESH seeded reset for EVERY branch k (0/288 order dependence!)
        acts_k = np.zeros((k_branches, horizon_blocks, BLOCK, ACT_C), dtype=np.float32)
        seqs_raw = []
        for k in range(k_branches):
            if env.spec.act_dim == 2:
                ang = 2.0 * math.pi * k / k_branches + float(rng.uniform(-0.15, 0.15))
                vec = np.array([math.cos(ang), math.sin(ang)], dtype=np.float32) * 0.85
                seq = np.tile(vec[None, :], (horizon_blocks * BLOCK, 1))
                seq = np.clip(seq + rng.normal(0.0, 0.08, size=seq.shape), -1.0, 1.0)
            else:
                vec = rng.uniform(-0.9, 0.9, size=(env.spec.act_dim,)).astype(np.float32)
                seq = np.tile(vec[None, :], (horizon_blocks * BLOCK, 1))
            seqs_raw.append(seq)
            acts_k[k, :, :, : env.spec.act_dim] = seq.reshape(horizon_blocks, BLOCK, env.spec.act_dim)

        true_pT = []
        is_mujoco = env.spec.base_domain in ("reacher", "cube")
        for k in range(k_branches):
            if is_mujoco:
                env._restore_state(snap0)
                rgb_k0 = env.render_rgb()
                assert int(np.abs(rgb_k0.astype(np.int16) - rgb0.astype(np.int16)).max()) <= 1, (
                    "Fresh mj_resetData restore failed identical start!"
                )
            else:
                rgb_k0, _, _ = env.reset_task(seed=seed_base + i)
                assert np.array_equal(rgb_k0, rgb0), "Fresh seeded reset failed bit-exact identical start!"
            rgb_t = rgb_k0
            for t_step in range(horizon_blocks * BLOCK):
                rgb_t, _, _ = env.step_policy_action(seqs_raw[k][t_step])
            true_pT.append(encode_patch(ssl, disreg, rgb_t))

        true_stack = torch.cat(true_pT, dim=0)  # [K, 256, 256]
        act_t = torch.from_numpy(acts_k).to(device)
        p0_e = p0.expand(k_branches, -1, -1)
        v0_e = vel0.expand(k_branches, -1, -1)
        m_e = mask.expand(k_branches, -1)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if adapter is None:
                pm, _, _ = world.rollout_twin(p0_e, v0_e, act_t, m_e)
            else:
                pm, _, _ = adapter.rollout_twin(world, p0_e, v0_e, act_t, m_e)
        pred_stack = pm[:, -1].float()  # [K, 256, 256]
        true_f = true_stack.float()
        p0_f = p0_e.float()

        # Pairwise distance matrix D[j, i] = MSE(pred_j, true_i)
        dmat = (pred_stack[:, None] - true_f[None, :]).square().mean(dim=(2, 3))  # [K, K]
        diag = torch.diagonal(dmat)
        mses.extend(diag.cpu().tolist())

        # Delta cosine similarity: does predicted change (pred - p0) align with true change (true - p0)?
        d_pred = (pred_stack - p0_f).reshape(k_branches, -1)
        d_true = (true_f - p0_f).reshape(k_branches, -1)
        dcos = F.cosine_similarity(d_pred, d_true, dim=-1)
        delta_cos_list.extend(dcos.cpu().tolist())

        # K-way Counterfactual Identification Accuracy (given true outcome i, argmin_j MSE(pred_j, true_i) == i?)
        preds_for_true = dmat.argmin(dim=0)
        id_hits += int((preds_for_true == torch.arange(k_branches, device=device)).sum().item())
        id_tot += k_branches

        # Pairwise counterfactual ranking accuracy (random = 50%)
        for a_i in range(k_branches):
            for b_i in range(k_branches):
                if a_i == b_i:
                    continue
                pair_hits += int(float(dmat[a_i, a_i]) < float(dmat[b_i, a_i]))
                pair_tot += 1

    return {
        "n_starts": n_starts,
        "k_branches": k_branches,
        "horizon_steps": horizon_blocks * BLOCK,
        "cf_mse": round(float(np.mean(mses)), 5),
        "cf_delta_cos": round(float(np.mean(delta_cos_list)), 4),
        "cf_6way_id_acc_pct": round(100.0 * id_hits / max(1, id_tot), 2),
        "cf_pairwise_acc_pct": round(100.0 * pair_hits / max(1, pair_tot), 2),
    }


# ---------------------------------------------------------------------------
# Online Self-Supervised Interaction Buffer & Fast Adapter Update (Criteria #2 & #3)
# ---------------------------------------------------------------------------


def collect_goal_episodes(
    env: UnfamiliarPhysicsEnv,
    ssl: omni_v5.PureSSLLargeBackbones,
    disreg: omni_v5.VisionDISRegV5,
    world: omni_v5.OmniPatchDynamicsV5,
    critic: omni_v5.OmniValueCriticV5,
    hier: omni_v6.OmniHierarchyV6,
    stoch: omni_v6.OmniStochasticFlowV6,
    monitor: omni_v8.OmniSurpriseMonitor,
    adapter: omni_v8.OmniOnlinePhysicsAdapter | None,
    device: torch.device,
    *,
    seeds: list[int],
    horizon_steps: int | None = None,
    budget_steps: int | None = None,
    use_hierarchy: bool = False,
    k_samples: int = 192,
    explore_noise: float = 0.0,
) -> tuple[dict, list[dict]]:
    """Run live RGB-only closed-loop goal episodes, recording success, surprise, and episodic trajectories."""
    mask = _domain_mask(env.spec.act_dim, device)
    budget = int(budget_steps or env.spec.eval_budget)
    n_blocks_max = max(1, budget // BLOCK)
    wins = 0
    final_dists = []
    surp_base_list, surp_cur_list, mse_base_list, mse_cur_list = [], [], [], []
    episodes: list[dict] = []

    for sd in seeds:
        rgb_cur, rgb_goal, _ = env.reset_task(seed=sd, horizon_steps=horizon_steps)
        p_cur = encode_patch(ssl, disreg, rgb_cur)
        p_goal = encode_patch(ssl, disreg, rgb_goal)
        vel = torch.zeros_like(p_cur)
        ep_patches = [p_cur.detach().cpu()]
        ep_acts = []
        solved = False
        last_dist = 999.0

        for _ in range(n_blocks_max):
            act_blk_raw = plan_cem_block(
                world,
                critic,
                hier,
                p_cur,
                vel,
                p_goal,
                mask,
                adapter=adapter,
                use_hierarchy=use_hierarchy,
                k_samples=k_samples,
                rounds=3,
                horizon_blocks=4,
                explore_noise=explore_noise,
            )
            act_blk_pad = _pad_action(act_blk_raw)
            ep_acts.append(act_blk_pad)

            rgb_nxt = rgb_cur
            for step_a in act_blk_raw:
                rgb_nxt, ok, dist = env.step_policy_action(step_a)
                last_dist = dist
                if ok:
                    solved = True
            p_nxt = encode_patch(ssl, disreg, rgb_nxt)
            ep_patches.append(p_nxt.detach().cpu())

            # Measure internal surprise BEFORE and WITH adapter (strictly online, zero labels!)
            a_t = torch.from_numpy(act_blk_pad)[None].to(device)
            sb = monitor.score_transition(world, stoch, p_cur, vel, a_t, mask, p_nxt, adapter=None)
            surp_base_list.append(float(sb["surprise"].item()))
            mse_base_list.append(float(sb["pred_mse"].item()))
            if adapter is not None:
                sc = monitor.score_transition(
                    world, stoch, p_cur, vel, a_t, mask, p_nxt, adapter=adapter
                )
                surp_cur_list.append(float(sc["surprise"].item()))
                mse_cur_list.append(float(sc["pred_mse"].item()))
            else:
                surp_cur_list.append(float(sb["surprise"].item()))
                mse_cur_list.append(float(sb["pred_mse"].item()))

            vel = p_nxt - p_cur
            p_cur = p_nxt
            rgb_cur = rgb_nxt
            if solved:
                break

        wins += int(solved)
        final_dists.append(last_dist)
        episodes.append(
            {
                "patches": torch.cat(ep_patches, dim=0),  # [T+1, 256, 256] CPU
                "acts": torch.from_numpy(np.stack(ep_acts, axis=0)),  # [T, 4, 8] CPU
            }
        )

    summary = {
        "episodes": len(seeds),
        "wins": wins,
        "success_rate": round(100.0 * wins / max(1, len(seeds)), 2),
        "mean_final_dist": round(float(np.mean(final_dists)), 3),
        "base_surprise_mean": round(float(np.mean(surp_base_list)), 5),
        "cur_surprise_mean": round(float(np.mean(surp_cur_list)), 5),
        "base_mse_mean": round(float(np.mean(mse_base_list)), 5),
        "cur_mse_mean": round(float(np.mean(mse_cur_list)), 5),
        "base_surprises": surp_base_list,
    }
    return summary, episodes


def adapt_online_from_buffer(
    frozen_world: omni_v5.OmniPatchDynamicsV5,
    frozen_critic: omni_v5.OmniValueCriticV5,
    frozen_hier: omni_v6.OmniHierarchyV6,
    adapter: omni_v8.OmniOnlinePhysicsAdapter,
    buffer: list[dict],
    act_dim: int,
    device: torch.device,
    *,
    steps: int = 180,
    batch_size: int = 24,
    lr: float = 2.5e-3,
    seed: int = 0,
) -> dict:
    """Pure self-supervised JEPA online adaptation of `OmniOnlinePhysicsAdapter` on agent's own buffer.

    Zero reward signal, zero physics labels, 100% frozen base checkpoint!
    Updates:
      1. 1-block & 2-block autoregressive dynamics + action-contrastive shuffle margin
      2. H-Fiber midpoint subgoal abstraction on (p_t, p_{t+k}) -> p_{t+k//2}
      3. Monotone geodesic distance critic on intra-episode temporal pairs + cross-episode negatives
    """
    adapter.train()
    opt = torch.optim.AdamW(
        [
            {"params": adapter.actuator.parameters(), "lr": lr * 2.0, "weight_decay": 1e-4},
            {"params": [adapter.z_env], "lr": lr * 2.0, "weight_decay": 1e-4},
            {"params": adapter.spatial.parameters(), "lr": lr, "weight_decay": 1e-2},
            {"params": adapter.subgoal.parameters(), "lr": lr, "weight_decay": 1e-2},
            {"params": adapter.critic.parameters(), "lr": lr, "weight_decay": 1e-2},
        ]
    )
    rng = np.random.default_rng(seed)
    mask_1 = _domain_mask(act_dim, device)

    # Index all valid 1-block and 2-block transitions from agent's own interaction episodes
    valid_eps = [ep for ep in buffer if len(ep["acts"]) >= 2]
    if not valid_eps:
        return {"steps": 0, "final_dyn_loss": 0.0}

    last_dyn, last_mgn, last_sub, last_crit = 0.0, 0.0, 0.0, 0.0
    for st in range(1, steps + 1):
        sc = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * st / steps))
        for i_g, pg in enumerate(opt.param_groups):
            pg["lr"] = (lr * 2.0 if i_g < 2 else lr) * sc

        p0_l, v0_l, a2_l, p1_l, p2_l = [], [], [], [], []
        pa_prev_l = []
        sub_s_l, sub_m_l, sub_g_l = [], [], []
        cr_a_l, cr_b_l, cr_y_l = [], [], []

        for _ in range(batch_size):
            ep = valid_eps[int(rng.integers(0, len(valid_eps)))]
            T = len(ep["acts"])
            t0 = int(rng.integers(0, T - 1))
            ps = ep["patches"]
            ac = ep["acts"]
            p0_l.append(ps[t0])
            v0_l.append(ps[t0] - ps[t0 - 1] if t0 > 0 else torch.zeros_like(ps[t0]))
            pa_prev_l.append(ac[t0 - 1, -1] if t0 > 0 else torch.zeros_like(ac[0, 0]))
            a2_l.append(ac[t0 : t0 + 2])  # [2, 4, 8]
            p1_l.append(ps[t0 + 1])
            p2_l.append(ps[t0 + 2])

            # Self-supervised midpoint abstraction triple (p_s, p_mid, p_g) from own episode!
            if T >= 3:
                s_i = int(rng.integers(0, T - 1))
                g_i = int(rng.integers(s_i + 2, T + 1))
                m_i = (s_i + g_i) // 2
                sub_s_l.append(ps[s_i])
                sub_m_l.append(ps[m_i])
                sub_g_l.append(ps[g_i])
                # Self-supervised temporal distance critic pair
                cr_a_l.append(ps[s_i])
                cr_b_l.append(ps[g_i])
                cr_y_l.append(float((g_i - s_i) * BLOCK) / 32.0)

        p0 = torch.stack(p0_l, dim=0).to(device, non_blocking=True)
        v0 = torch.stack(v0_l, dim=0).to(device, non_blocking=True)
        prev_a = torch.stack(pa_prev_l, dim=0).to(device, non_blocking=True)
        a2 = torch.stack(a2_l, dim=0).to(device, non_blocking=True)
        p1_tgt = torch.stack(p1_l, dim=0).to(device, non_blocking=True)
        p2_tgt = torch.stack(p2_l, dim=0).to(device, non_blocking=True)
        m_b = mask_1.expand(batch_size, -1)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pm, pa, pb = adapter.rollout_twin(frozen_world, p0, v0, a2, m_b, prev_act=prev_a)
            tgt = torch.stack((p1_tgt, p2_tgt), dim=1)
            l_dyn = (
                F.smooth_l1_loss(pa, tgt, beta=0.2)
                + F.smooth_l1_loss(pb, tgt, beta=0.2)
                + (1.0 - F.cosine_similarity(pm, tgt, dim=-1).mean())
            )
            # Action-contrastive shuffle margin: adapter MUST stay strictly causal to actions!
            perm = torch.roll(torch.arange(batch_size, device=device), shifts=1)
            pm_sh, _, _ = adapter.step_twin(frozen_world, p0, v0, a2[perm, 0], m_b, prev_act=prev_a)
            mse_tr = (pm[:, 0].float() - p1_tgt.float()).square().mean()
            mse_sh = (pm_sh.float() - p1_tgt.float()).square().mean()
            l_mgn = F.relu(0.06 - (mse_sh - mse_tr))

            # Self-supervised H-Fiber subgoal & monotone geodesic critic calibration
            if sub_s_l:
                ps_s = torch.stack(sub_s_l, dim=0).to(device)
                ps_m = torch.stack(sub_m_l, dim=0).to(device)
                ps_g = torch.stack(sub_g_l, dim=0).to(device)
                p_mid_hat = adapter.predict_subgoal(frozen_hier, ps_s, ps_g)
                l_sub = F.smooth_l1_loss(p_mid_hat, ps_m, beta=0.2) + (
                    1.0 - F.cosine_similarity(p_mid_hat, ps_m, dim=-1).mean()
                )
                # Critic: positive intra-episode distances + 0-distance self + negative cross-episode
                ca = torch.stack(cr_a_l, dim=0).to(device)
                cb = torch.stack(cr_b_l, dim=0).to(device)
                cy = torch.tensor(cr_y_l, device=device, dtype=torch.float32)
                d_pos = adapter.predict_distance(frozen_critic, ca, cb).float()
                d_zero = adapter.predict_distance(frozen_critic, ca, ca).float()
                d_neg = adapter.predict_distance(
                    frozen_critic, ca, torch.roll(cb, shifts=1, dims=0)
                ).float()
                l_crit = (
                    F.smooth_l1_loss(d_pos, cy, beta=0.15)
                    + F.smooth_l1_loss(d_zero, torch.zeros_like(d_zero), beta=0.05)
                    + 0.4 * F.relu(1.10 - d_neg).mean()
                )
            else:
                l_sub = l_dyn.new_zeros(())
                l_crit = l_dyn.new_zeros(())

            loss = 2.0 * l_dyn + 0.8 * l_mgn + 0.5 * l_sub + 0.4 * l_crit

        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 2.0)
        opt.step()
        last_dyn = float(l_dyn.item())
        last_mgn = float(l_mgn.item())
        last_sub = float(l_sub.item())
        last_crit = float(l_crit.item())

    adapter.eval()
    return {
        "steps": steps,
        "buffer_episodes": len(valid_eps),
        "buffer_blocks": int(sum(len(e["acts"]) for e in valid_eps)),
        "final_dyn_loss": round(last_dyn, 4),
        "final_mgn_loss": round(last_mgn, 4),
        "final_sub_loss": round(last_sub, 4),
        "final_crit_loss": round(last_crit, 4),
    }


# ---------------------------------------------------------------------------
# Nominal Calibration + Criterion #5 Zero-World-ID Retention Audit
# ---------------------------------------------------------------------------


@torch.inference_mode()
def calibrate_nominal_surprise(
    data_root: Path,
    ssl: omni_v5.PureSSLLargeBackbones,
    disreg: omni_v5.VisionDISRegV5,
    world: omni_v5.OmniPatchDynamicsV5,
    stoch: omni_v6.OmniStochasticFlowV6,
    device: torch.device,
    n_per_domain: int = 32,
) -> dict[str, dict]:
    """Calibrate nominal surprise mean/std strictly on nominal transitions for zero-label OOD AUROC."""
    cal: dict[str, dict] = {}
    mon0 = omni_v8.OmniSurpriseMonitor()
    for dom, adim in (("pusht", 2), ("tworoom", 2), ("reacher", 2), ("cube", 5)):
        mask = _domain_mask(adim, device)
        surps = []
        with Archive(dom, root=data_root) as db:
            rows = goal_run.rows(db, "dev")[:n_per_domain]
            for r in rows:
                r = int(r)
                fr = db.frames([max(0, r - BLOCK), r, r + BLOCK])
                p_prev = encode_patch(ssl, disreg, fr[0])
                p_cur = encode_patch(ssl, disreg, fr[1])
                p_nxt = encode_patch(ssl, disreg, fr[2])
                vel = p_cur - p_prev if r >= BLOCK else torch.zeros_like(p_cur)
                a_blk = torch.from_numpy(_pad_action(db.act[r : r + BLOCK]))[None].to(device)
                sc = mon0.score_transition(world, stoch, p_cur, vel, a_blk, mask, p_nxt)
                surps.append(float(sc["surprise"].item()))
        arr = np.asarray(surps, dtype=np.float64)
        cal[dom] = {
            "mean": float(arr.mean()),
            "std": max(float(arr.std()), 1e-4),
            "samples": surps,
        }
    return cal


@torch.inference_mode()
def eval_retention_zero_world_id(
    data_root: Path,
    ssl: omni_v5.PureSSLLargeBackbones,
    disreg: omni_v5.VisionDISRegV5,
    world: omni_v5.OmniPatchDynamicsV5,
    critic: omni_v5.OmniValueCriticV5,
    hier: omni_v6.OmniHierarchyV6,
    bank: omni_v8.OmniPhysicsMemoryBank,
    unfamiliar_envs: dict[str, UnfamiliarPhysicsEnv],
    device: torch.device,
    *,
    n_nominal_eps: int = 24,
    n_id_trials: int = 12,
) -> dict:
    """Criterion #5: Zero-World-ID Bayesian minimum-surprise regime selection + live 4-sim nominal retention!"""
    # Part A: Test Zero-World-ID regime identification across ALL 10 worlds (4 nominal + 6 unfamiliar)!
    regime_id: dict[str, dict] = {}
    for dom, adim in (("pusht", 2), ("tworoom", 2), ("reacher", 2), ("cube", 5)):
        mask = _domain_mask(adim, device)
        hits = 0
        with Archive(dom, root=data_root) as db:
            rows = goal_run.rows(db, "dev")[:n_id_trials]
            for r in rows:
                r = int(r)
                fr = db.frames([r, r + BLOCK, r + 2 * BLOCK])
                p0 = encode_patch(ssl, disreg, fr[0])
                p1 = encode_patch(ssl, disreg, fr[1])
                p2 = encode_patch(ssl, disreg, fr[2])
                a0 = torch.from_numpy(_pad_action(db.act[r : r + BLOCK]))[None].to(device)
                a1 = torch.from_numpy(_pad_action(db.act[r + BLOCK : r + 2 * BLOCK]))[None].to(device)
                name_sel, _, _ = bank.select_regime(
                    world,
                    [(p0, torch.zeros_like(p0), a0, mask, p1), (p1, p1 - p0, a1, mask, p2)],
                )
                hits += int(name_sel == "base_nominal")
        regime_id[f"nominal_{dom}"] = {
            "expected": "base_nominal",
            "trials": n_id_trials,
            "correct": hits,
            "acc_pct": round(100.0 * hits / max(1, n_id_trials), 2),
        }

    for wname, uenv in unfamiliar_envs.items():
        mask = _domain_mask(uenv.spec.act_dim, device)
        hits = 0
        rng = np.random.default_rng(95000 + len(wname))
        for i in range(n_id_trials):
            rgb0, _, _ = uenv.reset_task(seed=96000 + i)
            p0 = encode_patch(ssl, disreg, rgb0)
            trans = []
            p_cur, vel = p0, torch.zeros_like(p0)
            for _ in range(2):
                seq = rng.uniform(-0.85, 0.85, size=(BLOCK, uenv.spec.act_dim)).astype(np.float32)
                rgb_n = rgb0
                for sa in seq:
                    rgb_n, _, _ = uenv.step_policy_action(sa)
                p_nxt = encode_patch(ssl, disreg, rgb_n)
                a_t = torch.from_numpy(_pad_action(seq))[None].to(device)
                trans.append((p_cur, vel, a_t, mask, p_nxt))
                vel = p_nxt - p_cur
                p_cur = p_nxt
            name_sel, _, _ = bank.select_regime(world, trans)
            hits += int(name_sel == wname)
        regime_id[wname] = {
            "expected": wname,
            "trials": n_id_trials,
            "correct": hits,
            "acc_pct": round(100.0 * hits / max(1, n_id_trials), 2),
        }

    # Part B: Full live closed-loop retention on original nominal 4-sim WITH ALL 6 ADAPTERS IN MEMORY & ZERO WORLD ID!
    nominal_control: dict[str, dict] = {}
    tot_wins, tot_eps = 0, 0
    for dom, adim in (("pusht", 2), ("tworoom", 2), ("reacher", 2), ("cube", 5)):
        mask = _domain_mask(adim, device)
        wins = 0
        base_sel_blocks, tot_blocks = 0, 0
        with Archive(dom, root=data_root) as db:
            rows = goal_run.rows(db, "dev")[:n_nominal_eps]
            sim = make_env(dom)
            try:
                for idx_ep, row_i in enumerate(rows):
                    row_i = int(row_i)
                    db.configure(sim, row_i, goal_run.OFFSET, goal_run.BASE + idx_ep)
                    rgb_cur = sim.render()
                    rgb_goal = db.frames([row_i + goal_run.OFFSET])[0]
                    p_cur = encode_patch(ssl, disreg, rgb_cur)
                    p_goal = encode_patch(ssl, disreg, rgb_goal)
                    vel = torch.zeros_like(p_cur)
                    ep_obs_trans: list[tuple[Tensor, Tensor, Tensor, Tensor, Tensor]] = []
                    active_adapter: omni_v8.OmniOnlinePhysicsAdapter | None = None
                    solved = False
                    for _ in range(goal_run.BUDGET // BLOCK):
                        act_raw = plan_cem_block(
                            world,
                            critic,
                            hier,
                            p_cur,
                            vel,
                            p_goal,
                            mask,
                            adapter=active_adapter,
                            use_hierarchy=False,
                            k_samples=256,
                            rounds=3,
                            horizon_blocks=6,
                            lam_u=0.25,
                            lam_critic=0.04,
                        )
                        for sa in act_raw:
                            _, _, done, _, _ = sim.step(sa.astype(np.float64))
                            if done:
                                solved = True
                        rgb_nxt = sim.render()
                        p_nxt = encode_patch(ssl, disreg, rgb_nxt)
                        a_t = torch.from_numpy(_pad_action(act_raw))[None].to(device)
                        ep_obs_trans.append((p_cur, vel, a_t, mask, p_nxt))
                        # Zero-world-ID Bayesian regime selection on rolling 1..3 observed blocks!
                        sel_name, active_adapter, _ = bank.select_regime(world, ep_obs_trans[-3:])
                        base_sel_blocks += int(sel_name == "base_nominal")
                        tot_blocks += 1
                        vel = p_nxt - p_cur
                        p_cur = p_nxt
                        if solved:
                            break
                    wins += int(solved)
            finally:
                close_env(sim)
        tot_wins += wins
        tot_eps += n_nominal_eps
        nominal_control[dom] = {
            "episodes": n_nominal_eps,
            "wins": wins,
            "success_rate": round(100.0 * wins / max(1, n_nominal_eps), 2),
            "base_regime_selected_pct": round(100.0 * base_sel_blocks / max(1, tot_blocks), 2),
        }

    nominal_control["overall"] = {
        "episodes": tot_eps,
        "wins": tot_wins,
        "success_rate": round(100.0 * tot_wins / max(1, tot_eps), 2),
    }
    return {"zero_world_id_regime_selection": regime_id, "nominal_4sim_live_retention": nominal_control}


# ---------------------------------------------------------------------------
# Main Decisive Benchmark Runner
# ---------------------------------------------------------------------------


def run(a: argparse.Namespace) -> None:
    t_start = time.perf_counter()
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    # 1. Load & STRICTLY FREEZE single checkpoint `fiber_v6_omni.pt`!
    bundle = omni_v6.load(a.ckpt, device=device)
    model = bundle.model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    base_sha = bundle.info["sha256"]
    base_param_count = sum(p.numel() for p in model.parameters())
    # Keep exact CPU weight snapshot for cryptographic post-experiment immutability proof!
    base_snapshot = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    ssl = omni_v5.PureSSLLargeBackbones().to(device)
    disreg = model.omni5.vision_disreg
    world = model.omni5.world
    critic = model.omni5.critic
    hier = model.omni6.hierarchy
    stoch = model.omni6.stochastic

    print(
        f"=== OMNIFIBER-JEPA v8: AUTONOMOUS UNFAMILIAR-PHYSICS DISCOVERY ===\n"
        f"Frozen base checkpoint: {a.ckpt.name} ({base_param_count:,} params, sha={base_sha[:16]})",
        flush=True,
    )

    # 2. Calibrate nominal surprise baseline across all 4 original domains
    nom_cal = calibrate_nominal_surprise(a.data, ssl, disreg, world, stoch, device, n_per_domain=32)
    print(
        "Nominal surprise calibration:",
        {k: (round(v["mean"], 4), round(v["std"], 4)) for k, v in nom_cal.items()},
        flush=True,
    )

    bank = omni_v8.OmniPhysicsMemoryBank(base_prior_margin=0.004)
    worlds_to_run = [w for w in UNFAMILIAR_WORLDS if not a.worlds or w.name in a.worlds]
    world_results: dict[str, dict] = {}
    opened_envs: dict[str, UnfamiliarPhysicsEnv] = {}

    try:
        for w_idx, spec in enumerate(worlds_to_run):
            tw0 = time.perf_counter()
            print(f"\n--- [{w_idx + 1}/{len(worlds_to_run)}] WORLD: {spec.name} ({spec.axes_tested}) ---", flush=True)
            uenv = UnfamiliarPhysicsEnv(spec)
            opened_envs[spec.name] = uenv

            cal = nom_cal[spec.base_domain]
            monitor = omni_v8.OmniSurpriseMonitor(
                nominal_mean=cal["mean"], nominal_std=cal["std"], z_thresh=2.0
            )
            adapter = omni_v8.OmniOnlinePhysicsAdapter(name=spec.name).to(device)
            heldout_seeds = [80000 + w_idx * 1000 + i for i in range(a.n_eval)]

            # [A] ROUND 0 — Frozen Zero-Shot Baseline (Counterfactuals + Unseen Goal Control + Surprise AUROC!)
            cf_before = eval_counterfactuals(
                uenv, ssl, disreg, world, None, device, n_starts=a.n_cf, seed_base=70000 + w_idx * 500
            )
            r0_eval, _ = collect_goal_episodes(
                uenv,
                ssl,
                disreg,
                world,
                critic,
                hier,
                stoch,
                monitor,
                None,
                device,
                seeds=heldout_seeds,
                k_samples=192,
            )
            surp_auroc = _auroc(
                np.asarray(r0_eval["base_surprises"]), np.asarray(cal["samples"])
            )
            print(
                f"  [R0 Frozen]  Goal={r0_eval['success_rate']:5.1f}% | CF_6way={cf_before['cf_6way_id_acc_pct']:5.1f}% "
                f"CF_mse={cf_before['cf_mse']:.4f} CF_dcos={cf_before['cf_delta_cos']:+.3f} | "
                f"Surprise_AUROC={surp_auroc:.4f} (S_base={r0_eval['base_surprise_mean']:.4f} vs nom={cal['mean']:.4f})",
                flush=True,
            )

            # [B] ONLINE INTERACTION ROUNDS R1..R_n (Purely own goal-directed experience, zero labels!)
            own_buffer: list[dict] = []
            round_curve = [
                {
                    "round": 0,
                    "own_episodes_total": 0,
                    "heldout_success_rate": r0_eval["success_rate"],
                    "heldout_mean_dist": r0_eval["mean_final_dist"],
                    "cur_surprise_mean": r0_eval["cur_surprise_mean"],
                    "cur_mse_mean": r0_eval["cur_mse_mean"],
                }
            ]

            for rd in range(1, a.rounds + 1):
                interact_seeds = [10000 + w_idx * 5000 + rd * 200 + i for i in range(a.eps_per_round)]
                # Intrinsic curiosity: slight exploration noise when surprise is still elevated in round 1
                exp_noise = 0.22 if rd == 1 else (0.10 if rd == 2 else 0.04)
                if spec.name == "tworoom_horiz_rot135":
                    # Natural escalating interaction curriculum: mix same-room & cross-room goals so own rollouts discover doorway!
                    half = max(1, len(interact_seeds) // 2)
                    _, eps_short = collect_goal_episodes(
                        uenv, ssl, disreg, world, critic, hier, stoch, monitor,
                        adapter if rd > 1 else None, device, seeds=interact_seeds[:half],
                        horizon_steps=20, budget_steps=36, k_samples=128, explore_noise=exp_noise,
                    )
                    _, eps_long = collect_goal_episodes(
                        uenv, ssl, disreg, world, critic, hier, stoch, monitor,
                        adapter if rd > 1 else None, device, seeds=interact_seeds[half:],
                        horizon_steps=42, budget_steps=56, k_samples=128, explore_noise=exp_noise,
                    )
                    new_eps = eps_short + eps_long
                else:
                    _, new_eps = collect_goal_episodes(
                        uenv,
                        ssl,
                        disreg,
                        world,
                        critic,
                        hier,
                        stoch,
                        monitor,
                        adapter if rd > 1 else None,
                        device,
                        seeds=interact_seeds,
                        budget_steps=36,
                        k_samples=128,
                        explore_noise=exp_noise,
                    )
                own_buffer.extend(new_eps)
                upd_info = adapt_online_from_buffer(
                    world,
                    critic,
                    hier,
                    adapter,
                    own_buffer,
                    spec.act_dim,
                    device,
                    steps=a.adapt_steps,
                    batch_size=24,
                    lr=2.5e-3,
                    seed=a.seed + w_idx * 31 + rd,
                )
                rd_eval, _ = collect_goal_episodes(
                    uenv,
                    ssl,
                    disreg,
                    world,
                    critic,
                    hier,
                    stoch,
                    monitor,
                    adapter,
                    device,
                    seeds=heldout_seeds,
                    k_samples=192,
                )
                round_curve.append(
                    {
                        "round": rd,
                        "own_episodes_total": len(own_buffer),
                        "heldout_success_rate": rd_eval["success_rate"],
                        "heldout_mean_dist": rd_eval["mean_final_dist"],
                        "cur_surprise_mean": rd_eval["cur_surprise_mean"],
                        "cur_mse_mean": rd_eval["cur_mse_mean"],
                        "update": upd_info,
                    }
                )
                print(
                    f"  [R{rd} Adapted] own_eps={len(own_buffer):2d} | Goal={rd_eval['success_rate']:5.1f}% "
                    f"(dist={rd_eval['mean_final_dist']:.2f}) | S_cur={rd_eval['cur_surprise_mean']:.4f} "
                    f"mse_cur={rd_eval['cur_mse_mean']:.4f} (dyn={upd_info['final_dyn_loss']:.3f})",
                    flush=True,
                )

            # [C] Post-Adaptation Counterfactual Prediction Audit (Criterion #1 After!)
            cf_after = eval_counterfactuals(
                uenv, ssl, disreg, world, adapter, device, n_starts=a.n_cf, seed_base=70000 + w_idx * 500
            )
            print(
                f"  [Post-Adapt CF] CF_6way: {cf_before['cf_6way_id_acc_pct']:5.1f}% -> {cf_after['cf_6way_id_acc_pct']:5.1f}% | "
                f"CF_pair: {cf_before['cf_pairwise_acc_pct']:5.1f}% -> {cf_after['cf_pairwise_acc_pct']:5.1f}% | "
                f"CF_mse: {cf_before['cf_mse']:.4f} -> {cf_after['cf_mse']:.4f} | "
                f"CF_dcos: {cf_before['cf_delta_cos']:+.3f} -> {cf_after['cf_delta_cos']:+.3f} ({time.perf_counter()-tw0:.1f}s)",
                flush=True,
            )

            bank.register(spec.name, adapter)
            world_results[spec.name] = {
                "base_domain": spec.base_domain,
                "axes_tested": spec.axes_tested,
                "adapter_params": adapter.param_count(),
                "criterion1_counterfactual": {"before_frozen": cf_before, "after_adapted": cf_after},
                "criterion2_surprise_recognition": {
                    "nominal_surprise_mean": round(cal["mean"], 5),
                    "unfamiliar_r0_surprise_mean": r0_eval["base_surprise_mean"],
                    "unfamiliar_adapted_surprise_mean": round_curve[-1]["cur_surprise_mean"],
                    "zero_label_auroc": round(surp_auroc, 4),
                    "surprise_reduction_ratio": round(
                        r0_eval["base_surprise_mean"] / max(round_curve[-1]["cur_surprise_mean"], 1e-6), 2
                    ),
                },
                "criterion3_online_adaptation_curve": round_curve,
                "goal_success_before_pct": r0_eval["success_rate"],
                "goal_success_after_pct": round_curve[-1]["heldout_success_rate"],
                "goal_success_gain_pts": round(
                    round_curve[-1]["heldout_success_rate"] - r0_eval["success_rate"], 2
                ),
            }

        # ------------------------------------------------------------------
        # Criterion #4: Escalating Horizon Ladder with Learned Abstractions!
        # ------------------------------------------------------------------
        horizon_ladder: dict[str, dict] = {}
        if "tworoom_horiz_rot135" in opened_envs:
            print("\n--- CRITERION #4: ESCALATING HORIZON LADDER (tworoom_horiz_rot135: d=12, 25, 45, 70) ---", flush=True)
            uenv_h = opened_envs["tworoom_horiz_rot135"]
            ad_h = bank.adapters["tworoom_horiz_rot135"]
            mon_h = omni_v8.OmniSurpriseMonitor(
                nominal_mean=nom_cal["tworoom"]["mean"], nominal_std=nom_cal["tworoom"]["std"]
            )
            for h_steps, b_steps in ((12, 28), (25, 48), (45, 76), (70, 108)):
                seeds_h = [88000 + h_steps * 100 + i for i in range(a.n_eval)]
                r_frz, _ = collect_goal_episodes(
                    uenv_h, ssl, disreg, world, critic, hier, stoch, mon_h, None, device,
                    seeds=seeds_h, horizon_steps=h_steps, budget_steps=b_steps, use_hierarchy=False, k_samples=192
                )
                r_flat, _ = collect_goal_episodes(
                    uenv_h, ssl, disreg, world, critic, hier, stoch, mon_h, ad_h, device,
                    seeds=seeds_h, horizon_steps=h_steps, budget_steps=b_steps, use_hierarchy=False, k_samples=192
                )
                r_hier, _ = collect_goal_episodes(
                    uenv_h, ssl, disreg, world, critic, hier, stoch, mon_h, ad_h, device,
                    seeds=seeds_h, horizon_steps=h_steps, budget_steps=b_steps, use_hierarchy=True, k_samples=192
                )
                horizon_ladder[f"d{h_steps}"] = {
                    "horizon_steps": h_steps,
                    "budget_steps": b_steps,
                    "frozen_base_pct": r_frz["success_rate"],
                    "adapted_flat_cem_pct": r_flat["success_rate"],
                    "adapted_hfiber_abstraction_pct": r_hier["success_rate"],
                    "abstraction_gain_over_flat_pts": round(r_hier["success_rate"] - r_flat["success_rate"], 2),
                }
                print(
                    f"  [Horizon d={h_steps:2d}, budget={b_steps:3d}] Frozen={r_frz['success_rate']:5.1f}% | "
                    f"Adapted-Flat={r_flat['success_rate']:5.1f}% | Adapted-H-Fiber={r_hier['success_rate']:5.1f}%",
                    flush=True,
                )

        # ------------------------------------------------------------------
        # Criterion #5: Non-Forgetting Audit & Zero-World-ID Nominal Retention!
        # ------------------------------------------------------------------
        print("\n--- CRITERION #5: BASE IMMUTABILITY & ZERO-WORLD-ID RETENTION ---", flush=True)
        max_abs_diff = 0.0
        for k, v_orig in base_snapshot.items():
            v_cur = model.state_dict()[k].detach().cpu()
            diff = float((v_cur.float() - v_orig.float()).abs().max().item())
            if diff > max_abs_diff:
                max_abs_diff = diff
        assert max_abs_diff == 0.0, f"Frozen base weights drifted: {max_abs_diff}"

        retention = eval_retention_zero_world_id(
            a.data,
            ssl,
            disreg,
            world,
            critic,
            hier,
            bank,
            opened_envs,
            device,
            n_nominal_eps=a.n_retain,
            n_id_trials=12,
        )
        retention["base_weights_max_abs_diff"] = max_abs_diff
        retention["base_checkpoint_sha256"] = base_sha
        print(
            f"  Base weight max_abs_diff = {max_abs_diff:.1f} | Nominal 4-sim retention (ZERO world ID): "
            f"{retention['nominal_4sim_live_retention']['overall']['success_rate']}% "
            f"({retention['nominal_4sim_live_retention']['overall']['wins']}/"
            f"{retention['nominal_4sim_live_retention']['overall']['episodes']})",
            flush=True,
        )

        # Save all discovered adapters into one clean portable archive + JSON receipt
        if a.out_adapters is not None:
            a.out_adapters.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "base_sha256": base_sha,
                    "adapters": {
                        k: {"cfg": ad.config_dict(), "state": {pk: pv.cpu() for pk, pv in ad.state_dict().items()}}
                        for k, ad in bank.adapters.items()
                    },
                },
                a.out_adapters,
            )
            h_ad = hashlib.sha256()
            with a.out_adapters.open("rb") as f:
                for ch in iter(lambda: f.read(1 << 20), b""):
                    h_ad.update(ch)
            ad_sha = h_ad.hexdigest()
        else:
            ad_sha = ""

        # Aggregate summary across all 6 unfamiliar worlds
        cf_id_before = float(np.mean([v["criterion1_counterfactual"]["before_frozen"]["cf_6way_id_acc_pct"] for v in world_results.values()]))
        cf_id_after = float(np.mean([v["criterion1_counterfactual"]["after_adapted"]["cf_6way_id_acc_pct"] for v in world_results.values()]))
        auroc_mean = float(np.mean([v["criterion2_surprise_recognition"]["zero_label_auroc"] for v in world_results.values()]))
        goal_before = float(np.mean([v["goal_success_before_pct"] for v in world_results.values()]))
        goal_after = float(np.mean([v["goal_success_after_pct"] for v in world_results.values()]))
        reg_acc_mean = float(np.mean([v["acc_pct"] for v in retention["zero_world_id_regime_selection"].values()]))

        report = {
            "experiment": "omni_v8_autonomous_unfamiliar_physics",
            "frozen_base_checkpoint": a.ckpt.name,
            "base_sha256": base_sha,
            "base_trainable_params_frozen": base_param_count,
            "base_weights_max_abs_diff": max_abs_diff,
            "adapters_sha256": ad_sha,
            "zero_oracle_physics_labels": True,
            "zero_world_ids_at_deployment": True,
            "pure_rgb_policy_boundary": True,
            "seed": a.seed,
            "elapsed_sec": round(time.perf_counter() - t_start, 1),
            "headline_summary": {
                "n_unfamiliar_worlds": len(world_results),
                "criterion1_cf_6way_id_before_pct": round(cf_id_before, 2),
                "criterion1_cf_6way_id_after_pct": round(cf_id_after, 2),
                "criterion2_zero_label_surprise_auroc_mean": round(auroc_mean, 4),
                "criterion3_unfamiliar_goal_before_pct": round(goal_before, 2),
                "criterion3_unfamiliar_goal_after_pct": round(goal_after, 2),
                "criterion3_unfamiliar_goal_gain_pts": round(goal_after - goal_before, 2),
                "criterion5_zero_world_id_regime_acc_pct": round(reg_acc_mean, 2),
                "criterion5_nominal_4sim_retention_pct": retention["nominal_4sim_live_retention"]["overall"]["success_rate"],
            },
            "worlds": world_results,
            "criterion4_escalating_horizon_ladder": horizon_ladder,
            "criterion5_retention": retention,
        }
        a.out_report.parent.mkdir(parents=True, exist_ok=True)
        a.out_report.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\n=== OMNIFIBER-JEPA v8 COMPLETE ({report['elapsed_sec']}s) -> {a.out_report} ===", flush=True)
        print(json.dumps(report["headline_summary"], indent=2), flush=True)
    finally:
        for uenv in opened_envs.values():
            uenv.close()


@torch.inference_mode()
def verify_cf_order_invariance(
    env: UnfamiliarPhysicsEnv, *, n_starts: int = 12, k_branches: int = 6, horizon_blocks: int = 2, seed_base: int = 70000
) -> dict:
    """Independent reversal test: verify 0/N outcomes change when identical branches execute in reverse order!"""
    rng = np.random.default_rng(seed_base + 101)
    changed = 0
    total = 0
    is_mujoco = env.spec.base_domain in ("reacher", "cube")
    for i in range(n_starts):
        _, _, snap0 = env.reset_task(seed=seed_base + i)
        seqs = []
        for k in range(k_branches):
            if env.spec.act_dim == 2:
                ang = 2.0 * math.pi * k / k_branches + float(rng.uniform(-0.15, 0.15))
                vec = np.array([math.cos(ang), math.sin(ang)], dtype=np.float32) * 0.85
                seq = np.clip(np.tile(vec[None, :], (horizon_blocks * BLOCK, 1)) + rng.normal(0.0, 0.08, size=(horizon_blocks * BLOCK, 2)), -1.0, 1.0)
            else:
                vec = rng.uniform(-0.9, 0.9, size=(env.spec.act_dim,)).astype(np.float32)
                seq = np.tile(vec[None, :], (horizon_blocks * BLOCK, 1))
            seqs.append(seq)

        fwd_rgbs, fwd_snaps = [], []
        for k in range(k_branches):
            if is_mujoco:
                env._restore_state(snap0)
                rgb_t = env.render_rgb()
            else:
                rgb_t, _, _ = env.reset_task(seed=seed_base + i)
            for t_step in range(horizon_blocks * BLOCK):
                rgb_t, _, _ = env.step_policy_action(seqs[k][t_step])
            fwd_rgbs.append(rgb_t)
            fwd_snaps.append(env._snapshot_state())

        rev_rgbs, rev_snaps = [None] * k_branches, [None] * k_branches
        for k in reversed(range(k_branches)):
            if is_mujoco:
                env._restore_state(snap0)
                rgb_t = env.render_rgb()
            else:
                rgb_t, _, _ = env.reset_task(seed=seed_base + i)
            for t_step in range(horizon_blocks * BLOCK):
                rgb_t, _, _ = env.step_policy_action(seqs[k][t_step])
            rev_rgbs[k] = rgb_t
            rev_snaps[k] = env._snapshot_state()

        for k in range(k_branches):
            total += 1
            if is_mujoco:
                same_phys = np.array_equal(fwd_snaps[k]["qpos"], rev_snaps[k]["qpos"]) and np.array_equal(
                    fwd_snaps[k]["qvel"], rev_snaps[k]["qvel"]
                )
                same_rgb = int(np.abs(fwd_rgbs[k].astype(np.int16) - rev_rgbs[k].astype(np.int16)).max()) <= 1
                if not (same_phys and same_rgb):
                    changed += 1
            else:
                if not np.array_equal(fwd_rgbs[k], rev_rgbs[k]):
                    changed += 1
    return {"world": env.spec.name, "changed": changed, "total": total, "order_invariant": changed == 0}


def run_cf_audit_only(a: argparse.Namespace) -> None:
    """Re-verify 0/N execution-order invariance & re-score fresh-reset counterfactuals on saved v8 adapters."""
    device = torch.device(a.device)
    bundle = omni_v6.load(a.ckpt, device=device)
    model = bundle.model.eval().requires_grad_(False)
    ssl = omni_v5.PureSSLLargeBackbones().to(device)
    disreg = model.omni5.vision_disreg
    world = model.omni5.world

    saved = torch.load(a.out_adapters, map_location="cpu", weights_only=True)
    report_in = json.loads(a.out_report.read_text()) if a.out_report.exists() else {"worlds": {}}
    order_checks = {}
    tot_changed, tot_branches = 0, 0

    for w_idx, spec in enumerate(UNFAMILIAR_WORLDS):
        uenv = UnfamiliarPhysicsEnv(spec)
        try:
            inv = verify_cf_order_invariance(uenv, n_starts=a.n_cf, k_branches=6, seed_base=70000 + w_idx * 500)
            order_checks[spec.name] = inv
            tot_changed += inv["changed"]
            tot_branches += inv["total"]
            assert inv["changed"] == 0, f"Order invariance FAILED on {spec.name}: {inv}"

            cf_before = eval_counterfactuals(uenv, ssl, disreg, world, None, device, n_starts=a.n_cf, seed_base=70000 + w_idx * 500)
            ad = omni_v8.OmniOnlinePhysicsAdapter(name=spec.name).to(device)
            ad.load_state_dict(saved["adapters"][spec.name]["state"], strict=True)
            ad.eval()
            cf_after = eval_counterfactuals(uenv, ssl, disreg, world, ad, device, n_starts=a.n_cf, seed_base=70000 + w_idx * 500)
            print(
                f"  [VERIFIED 0/{inv['total']} {spec.name:22s}] CF_6way: {cf_before['cf_6way_id_acc_pct']:5.1f}% -> {cf_after['cf_6way_id_acc_pct']:5.1f}% | "
                f"CF_pair: {cf_before['cf_pairwise_acc_pct']:5.1f}% -> {cf_after['cf_pairwise_acc_pct']:5.1f}% | "
                f"CF_mse: {cf_before['cf_mse']:.4f} -> {cf_after['cf_mse']:.4f} | CF_dcos: {cf_before['cf_delta_cos']:+.3f} -> {cf_after['cf_delta_cos']:+.3f}",
                flush=True,
            )
            if spec.name in report_in.get("worlds", {}):
                report_in["worlds"][spec.name]["criterion1_counterfactual"] = {
                    "fresh_seeded_reset_per_branch": True,
                    "order_reversal_discrepancies": inv["changed"],
                    "before_frozen": cf_before,
                    "after_adapted": cf_after,
                }
        finally:
            uenv.close()

    report_in["cf_order_invariance_audit"] = {
        "total_changed": tot_changed,
        "total_branches": tot_branches,
        "verified_zero_order_dependence": tot_changed == 0,
        "per_world": order_checks,
    }
    if report_in.get("worlds"):
        cf_b = float(np.mean([v["criterion1_counterfactual"]["before_frozen"]["cf_6way_id_acc_pct"] for v in report_in["worlds"].values()]))
        cf_a = float(np.mean([v["criterion1_counterfactual"]["after_adapted"]["cf_6way_id_acc_pct"] for v in report_in["worlds"].values()]))
        report_in.setdefault("headline_summary", {})["criterion1_cf_6way_id_before_pct"] = round(cf_b, 2)
        report_in["headline_summary"]["criterion1_cf_6way_id_after_pct"] = round(cf_a, 2)
    a.out_report.write_text(json.dumps(report_in, indent=2) + "\n")
    print(f"VERIFIED ORDER INVARIANCE: {tot_changed}/{tot_branches} changed! Updated -> {a.out_report}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=Path("models/multimodal/fiber_v6_omni.pt"))
    p.add_argument("--data", type=Path, default=Path("/root/jepa-lab/data"))
    p.add_argument(
        "--out-report",
        type=Path,
        default=Path("results/multimodal/omni_v8/v8_autonomous_physics_report.json"),
    )
    p.add_argument(
        "--out-adapters",
        type=Path,
        default=Path("models/multimodal/fiber_v8_physics_adapters.pt"),
    )
    p.add_argument("--audit-cf-only", action="store_true")
    p.add_argument("--worlds", nargs="*", default=None, help="Optional subset of world names to run.")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--eps-per-round", type=int, default=8)
    p.add_argument("--adapt-steps", type=int, default=180)
    p.add_argument("--n-eval", type=int, default=20)
    p.add_argument("--n-cf", type=int, default=12)
    p.add_argument("--n-retain", type=int, default=24)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.audit_cf_only:
        run_cf_audit_only(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
