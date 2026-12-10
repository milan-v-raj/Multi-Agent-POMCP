"""
Fair Hierarchical Subgoal CTDE MAPPO Baseline (Yu et al., NeurIPS 2022).

Replaces raw-action MAPPO (which struggled with sample efficiency on 5-action unicycle
control) with a genuinely competitive Hierarchical Subgoal MAPPO:
  - Decentralized Actor (Execution Time, ZERO Ground-Truth Leakage): Maps a 24-D
    observable belief + kinematics vector -> 8 tactical geodesic macro-subgoals
    (direct intercept, velocity-lead, +/-60 deg flanks, +/-120 deg flanks, 180 deg
    opposite-from-ally pincer, and high-clearance intercept), executed on the EXACT
    SAME `SharedUnicycleNavigator` and `BayesianShadowBeliefFilter` (`BS-PF`).
  - Centralized Critic (Training Time Only): Takes concatenated agent obs + true
    evader state for low-variance GAE advantages.
"""

import os
import math
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from .base_policy import BasePursuerPolicy
from .shared_navigator import SharedUnicycleNavigator
from .geodesic_belief_graph_pomcp import BayesianShadowBeliefFilter, GeodesicMapCache
from ..scenarios import Obstacle


def _ortho(layer: nn.Linear, std: float = np.sqrt(2.0)):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class HierMAPPOActorCritic(nn.Module):
    def __init__(self, obs_dim: int = 24, global_dim: int = 52, num_subgoals: int = 8, hidden: int = 128):
        super().__init__()
        self.actor = nn.Sequential(
            _ortho(nn.Linear(obs_dim, hidden)),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, hidden)),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, num_subgoals), std=0.01),
        )
        self.critic = nn.Sequential(
            _ortho(nn.Linear(global_dim, hidden)),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, hidden)),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, 1), std=1.0),
        )

    def act(self, obs: torch.Tensor, action: Optional[torch.Tensor] = None, deterministic: bool = False):
        logits = self.actor(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), dist.entropy()

    def value(self, gstate: torch.Tensor) -> torch.Tensor:
        return self.critic(gstate).squeeze(-1)


def extract_hier_obs(
    agent_id: int,
    h_positions: np.ndarray,
    h_velocities: np.ndarray,
    b_mean: np.ndarray,
    vel_ema: np.ndarray,
    b_spread: float,
    can_see: bool,
    occ_steps: int,
    gmap: GeodesicMapCache,
) -> np.ndarray:
    """Strictly zero-leakage 24-D observable feature vector for Hierarchical MAPPO."""
    w_f, h_f = float(gmap.width), float(gmap.height)
    h_pos = h_positions[agent_id]
    h_vel = h_velocities[agent_id]
    other_ids = [j for j in range(len(h_positions)) if j != agent_id]
    nearest_ally = min(other_ids, key=lambda j: float(np.linalg.norm(h_positions[j] - h_pos))) if other_ids else agent_id
    ally_pos = h_positions[nearest_ally]
    ally_vel = h_velocities[nearest_ally]

    d_bel = gmap.distance_field(b_mean)
    d_self_geo = min(1.5, gmap.query_geo_dist(h_pos, d_bel) / 600.0)
    d_ally_geo = min(1.5, gmap.query_geo_dist(ally_pos, d_bel) / 600.0)
    is_closest = 1.0 if (d_self_geo <= d_ally_geo) else 0.0

    # Relative bearing of ally from belief
    v_ab = ally_pos - b_mean
    nab = float(np.linalg.norm(v_ab)) + 1e-5
    v_sb = h_pos - b_mean
    nsb = float(np.linalg.norm(v_sb)) + 1e-5
    cos_pincer = float(np.clip(np.dot(v_ab, v_sb) / (nab * nsb), -1.0, 1.0))

    # 4-directional local clearance around self
    clear_4 = []
    for dx, dy in ((0.0, -45.0), (0.0, 45.0), (-45.0, 0.0), (45.0, 0.0)):
        clear_4.append(1.0 if gmap.is_pos_free(float(h_pos[0] + dx), float(h_pos[1] + dy), buffer=14.0) else 0.0)

    vec = np.array([
        h_pos[0] / w_f, h_pos[1] / h_f,
        h_vel[0] / 5.0, h_vel[1] / 5.0,
        (ally_pos[0] - h_pos[0]) / w_f, (ally_pos[1] - h_pos[1]) / h_f,
        (ally_vel[0] - h_vel[0]) / 5.0, (ally_vel[1] - h_vel[1]) / 5.0,
        b_mean[0] / w_f, b_mean[1] / h_f,
        (b_mean[0] - h_pos[0]) / w_f, (b_mean[1] - h_pos[1]) / h_f,
        vel_ema[0] / 7.0, vel_ema[1] / 7.0,
        min(1.5, b_spread / 150.0),
        1.0 if can_see else 0.0,
        min(1.0, occ_steps / 100.0),
        d_self_geo, d_ally_geo,
        is_closest, cos_pincer,
        clear_4[0], clear_4[1], clear_4[2],
    ], dtype=np.float32)
    return vec


def subgoal_id_to_waypoint(
    subgoal_id: int,
    agent_id: int,
    h_positions: np.ndarray,
    b_mean: np.ndarray,
    vel_ema: np.ndarray,
    gmap: GeodesicMapCache,
) -> np.ndarray:
    """Maps discrete subgoal index (0..7) to a walkable arena waypoint."""
    h_pos = h_positions[agent_id]
    other_ids = [j for j in range(len(h_positions)) if j != agent_id]
    ally_pos = h_positions[other_ids[0]] if other_ids else h_pos

    v_ally = ally_pos - b_mean
    base_ang = math.atan2(float(v_ally[1]), float(v_ally[0])) if float(np.linalg.norm(v_ally)) > 1e-3 else 0.0

    if subgoal_id == 0:
        raw = b_mean
    elif subgoal_id == 1:
        raw = b_mean + vel_ema * 8.0
    elif subgoal_id == 2:
        ang = base_ang + math.radians(60.0)
        raw = b_mean + np.array([math.cos(ang), math.sin(ang)], dtype=np.float32) * 125.0
    elif subgoal_id == 3:
        ang = base_ang - math.radians(60.0)
        raw = b_mean + np.array([math.cos(ang), math.sin(ang)], dtype=np.float32) * 125.0
    elif subgoal_id == 4:
        ang = base_ang + math.radians(120.0)
        raw = b_mean + np.array([math.cos(ang), math.sin(ang)], dtype=np.float32) * 140.0
    elif subgoal_id == 5:
        ang = base_ang - math.radians(120.0)
        raw = b_mean + np.array([math.cos(ang), math.sin(ang)], dtype=np.float32) * 140.0
    elif subgoal_id == 6:
        ang = base_ang + math.pi
        raw = b_mean + np.array([math.cos(ang), math.sin(ang)], dtype=np.float32) * 135.0
    else:
        # Midpoint guard between self and belief
        raw = 0.45 * h_pos + 0.55 * b_mean

    raw_c = np.array([
        np.clip(float(raw[0]), 24.0, gmap.width - 24.0),
        np.clip(float(raw[1]), 24.0, gmap.height - 24.0),
    ], dtype=np.float32)
    return gmap.rc_to_xy(*gmap.nearest_walkable_rc(raw_c))


class HierMAPPOPolicy(BasePursuerPolicy):
    """
    Execution-time Hierarchical Subgoal MAPPO policy sharing the exact same
    `SharedUnicycleNavigator` + `BayesianShadowBeliefFilter` (`BS-PF`).
    """

    def __init__(
        self,
        weights_path: Optional[str] = None,
        replan_interval: int = 10,
        deterministic: bool = True,
        name: str = "Hierarchical MAPPO (CTDE, 3-Seed)"
    ):
        super().__init__(name)
        self.replan_interval = replan_interval
        self.deterministic = deterministic
        self.net = HierMAPPOActorCritic(obs_dim=24, global_dim=52, num_subgoals=8, hidden=128)
        if weights_path and os.path.exists(weights_path):
            ckpt = torch.load(weights_path, map_location="cpu")
            state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            self.net.load_state_dict(state)
        self.net.eval()

        self.nav = SharedUnicycleNavigator()
        self._shadow_pfs: Dict[int, BayesianShadowBeliefFilter] = {}
        self._base_seed = 42
        self._rngs: Dict[int, np.random.Generator] = {}

    def _get_rng(self, agent_id: int) -> np.random.Generator:
        if agent_id not in self._rngs:
            self._rngs[agent_id] = np.random.default_rng(self._base_seed + 3001 * (agent_id + 1))
        return self._rngs[agent_id]

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self._base_seed = int(seed)
        self._rngs.clear()
        self._shadow_pfs.clear()
        self.nav.reset()

    def get_action(
        self,
        obs: np.ndarray,
        info: Dict[str, Any],
        agent_id: int,
        obstacles: List[Obstacle],
        width: int,
        height: int
    ) -> int:
        gmap = self.nav.ensure_map(obstacles, width, height)
        h_positions = info["hunter_positions"]
        h_velocities = info["hunter_velocities"]
        h_pos = h_positions[agent_id]
        h_vel = h_velocities[agent_id]
        step = int(info.get("current_step", 0))
        rng = self._get_rng(agent_id)

        agent_beliefs = info.get("agent_beliefs", None)
        if agent_beliefs is not None and agent_id < len(agent_beliefs):
            ab = agent_beliefs[agent_id]
            raw_b_mean = ab.get("belief_mean", None)
            can_see = bool(ab.get("can_see", False))
        else:
            raw_b_mean = info.get("belief_mean", None)
            can_see = bool(info.get("can_see_global", False))

        if info.get("comm_mode", "belief_only") in ("belief_only", "belief_plus_intention"):
            can_see_eff = bool(info.get("can_see_global", can_see))
        else:
            can_see_eff = can_see

        if agent_id not in self._shadow_pfs:
            self._shadow_pfs[agent_id] = BayesianShadowBeliefFilter(num_particles=200)
        spf = self._shadow_pfs[agent_id]
        spf.update(can_see_eff, raw_b_mean, h_positions, gmap, step, rng, sensor_range_px=info.get("sensor_range_px", None))

        if spf.is_initialized:
            b_mean, b_spread = spf.get_mean_and_spread()
            plan_offset = (agent_id * 5) % self.replan_interval
            if (step + plan_offset) % self.replan_interval == 0 or not self.nav.current_paths.get(agent_id):
                feat = extract_hier_obs(
                    agent_id, h_positions, h_velocities, b_mean, spf.vel_ema,
                    b_spread, can_see_eff, spf.occluded_steps, gmap
                )
                with torch.no_grad():
                    logits = self.net.actor(torch.from_numpy(feat).unsqueeze(0)).squeeze(0).numpy()
                if self.deterministic:
                    sg = int(np.argmax(logits))
                else:
                    probs = np.exp(logits - np.max(logits))
                    probs = probs / np.sum(probs)
                    sg = int(rng.choice(len(probs), p=probs))
                tgt = subgoal_id_to_waypoint(sg, agent_id, h_positions, b_mean, spf.vel_ema, gmap)
                self.nav.set_goal(agent_id, h_pos, tgt)
        else:
            self.nav.step_patrol(agent_id, h_pos, step, width, height)

        return self.nav.compute_action(agent_id, h_pos, h_vel, h_positions, rng, smooth=True)
