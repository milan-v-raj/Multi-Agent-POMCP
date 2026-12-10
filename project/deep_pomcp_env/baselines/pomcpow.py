"""
POMCPOW Baseline (Sunberg & Kochenderfer, ICAPS 2018):
Partially Observable Monte Carlo Planning with Observation Widening.

Implements continuous-observation online POMDP tree search with:
  1. Progressive widening on continuous observation branches:
         |C(ha)| <= k_o * N(ha)^(alpha_o)
  2. Importance-weighted particle beliefs B(hao) stored at each observation node:
         w = Z(o | s', a)  (Gaussian LOS observation likelihood or occlusion indicator)
  3. UCB1 action selection with greedy alignment rollout evaluation.
  4. Zero ground-truth leakage: initializes root particle belief strictly from each agent's
     own local/shared particle filter (`agent_beliefs[agent_id]`).
"""

import math
from typing import Dict, Any, List, Optional, Tuple
import numpy as np

from .base_policy import BasePursuerPolicy
from .deep_pomcp import DeepSimulationState
from .shared_navigator import SharedUnicycleNavigator
from ..scenarios import Obstacle


class POMCPOWActionNode:
    """Action node (ha) holding progressive-widened observation children."""
    __slots__ = ("visits", "q_sum", "obs_children")

    def __init__(self):
        self.visits: int = 0
        self.q_sum: float = 0.0
        # List of (obs_repr, POMCPOWBeliefNode)
        self.obs_children: List[Tuple[Optional[np.ndarray], "POMCPOWBeliefNode"]] = []

    @property
    def q_value(self) -> float:
        return (self.q_sum / self.visits) if self.visits > 0 else 0.0


class POMCPOWBeliefNode:
    """Belief/history node (h) holding weighted particles B(h) and outgoing action nodes."""
    __slots__ = ("visits", "particles", "weights", "actions")

    def __init__(self, num_actions: int = 5):
        self.visits: int = 0
        # Particles stored as tuples: (h_pos, h_vel, i_pos, i_vel)
        self.particles: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self.weights: List[float] = []
        self.actions: List[POMCPOWActionNode] = [POMCPOWActionNode() for _ in range(num_actions)]

    def append_particle(self, state: DeepSimulationState, weight: float):
        self.particles.append((
            state.h_pos.copy(), state.h_vel.copy(),
            state.i_pos.copy(), state.i_vel.copy()
        ))
        self.weights.append(max(1e-6, float(weight)))

    def sample_particle(self, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        w_arr = np.asarray(self.weights, dtype=np.float64)
        w_sum = float(np.sum(w_arr))
        if w_sum <= 1e-12:
            idx = int(rng.integers(0, len(self.particles)))
        else:
            probs = w_arr / w_sum
            idx = int(rng.choice(len(self.particles), p=probs))
        return self.particles[idx]


class POMCPOWPolicy(BasePursuerPolicy):
    """
    Continuous-Observation POMCPOW (Sunberg & Kochenderfer, 2018) baseline
    matched to the exact MuJoCo/2D evaluation API.
    """

    def __init__(
        self,
        num_simulations: int = 60,
        max_depth: int = 6,
        c_ucb: float = 15.0,
        k_o: float = 2.0,
        alpha_o: float = 0.5,
        obs_sigma: float = 12.0,
        discount_factor: float = 0.95,
        replan_interval: int = 15,
        name: str = "POMCPOW (Sunberg & Kochenderfer, 2018)"
    ):
        super().__init__(name)
        self.num_simulations = num_simulations
        self.max_depth = max_depth
        self.c_ucb = c_ucb
        self.k_o = k_o
        self.alpha_o = alpha_o
        self.obs_sigma = obs_sigma
        self.discount_factor = discount_factor
        self.replan_interval = replan_interval

        self.action_vectors = [
            np.array([0.0, -0.5], dtype=np.float32),
            np.array([0.0,  0.5], dtype=np.float32),
            np.array([-0.5, 0.0], dtype=np.float32),
            np.array([0.5,  0.0], dtype=np.float32),
            np.array([0.0,  0.0], dtype=np.float32)
        ]
        self.nav = SharedUnicycleNavigator()
        self._base_seed: int = 42
        self._agent_rngs: Dict[int, np.random.Generator] = {}
        self.total_mcts_calls: int = 0
        self.total_simulations_run: int = 0

    def _get_agent_rng(self, agent_id: int) -> np.random.Generator:
        if agent_id not in self._agent_rngs:
            self._agent_rngs[agent_id] = np.random.default_rng(self._base_seed + 1709 * (agent_id + 1))
        return self._agent_rngs[agent_id]

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self._base_seed = int(seed)
        self._agent_rngs.clear()
        self.nav.reset()
        self.total_mcts_calls = 0
        self.total_simulations_run = 0

    @staticmethod
    def _has_los(p1: np.ndarray, p2: np.ndarray, obstacles: List[Obstacle]) -> bool:
        x1, y1 = float(p1[0]), float(p1[1])
        x2, y2 = float(p2[0]), float(p2[1])
        for obs in obstacles:
            if obs.collides_line(x1, y1, x2, y2):
                return False
        return True

    def _obs_likelihood(
        self,
        obs_val: Optional[np.ndarray],
        h_pos: np.ndarray,
        i_pos: np.ndarray,
        obstacles: List[Obstacle]
    ) -> float:
        visible = self._has_los(h_pos, i_pos, obstacles)
        if obs_val is None:
            return 0.95 if not visible else 0.05
        if not visible:
            return 0.02
        d2 = float(np.sum((obs_val - i_pos) ** 2))
        return math.exp(-d2 / (2.0 * (self.obs_sigma ** 2))) + 1e-4

    def _rollout(
        self,
        state: DeepSimulationState,
        depth: int,
        obstacles: List[Obstacle],
        rng: np.random.Generator
    ) -> float:
        total = 0.0
        disc = 1.0
        prev_d = float(np.linalg.norm(state.h_pos - state.i_pos))
        for _ in range(depth, self.max_depth):
            # Greedy alignment rollout (eps = 0.25 random exploration)
            if float(rng.random()) < 0.25:
                a = int(rng.integers(0, 4))
            else:
                to_e = state.i_pos - state.h_pos
                a = max(range(4), key=lambda k: float(np.dot(self.action_vectors[k], to_e)))
            r, term = state.step_multi(self.action_vectors[a], frames=5)
            cur_d = float(np.linalg.norm(state.h_pos - state.i_pos))
            step_r = r + (prev_d - cur_d) / 10.0
            prev_d = cur_d
            if not term:
                for obs_rect in obstacles:
                    if obs_rect.collides_point(state.h_pos[0], state.h_pos[1], buffer=6.0):
                        step_r -= 8.0
                        break
            total += disc * step_r
            disc *= self.discount_factor
            if term:
                break
        return total

    def _simulate(
        self,
        node: POMCPOWBeliefNode,
        state: DeepSimulationState,
        depth: int,
        obstacles: List[Obstacle],
        width: int,
        height: int,
        ally_pos: np.ndarray,
        rng: np.random.Generator
    ) -> float:
        if depth >= self.max_depth:
            return 0.0

        node.visits += 1
        # UCB1 action selection
        unvisited = [a for a in range(4) if node.actions[a].visits == 0]
        if unvisited:
            act_idx = unvisited[int(rng.integers(0, len(unvisited)))]
        else:
            log_n = math.log(max(1, node.visits))
            best_a = 0
            best_val = -float("inf")
            for a in range(4):
                an = node.actions[a]
                ucb = an.q_value + self.c_ucb * math.sqrt(log_n / an.visits)
                if ucb > best_val:
                    best_val = ucb
                    best_a = a
            act_idx = best_a

        a_node = node.actions[act_idx]
        prev_d = float(np.linalg.norm(state.h_pos - state.i_pos))
        r, is_terminal = state.step_multi(self.action_vectors[act_idx], frames=5)
        cur_d = float(np.linalg.norm(state.h_pos - state.i_pos))
        step_r = r + (prev_d - cur_d) / 10.0
        if not is_terminal:
            for obs_rect in obstacles:
                if obs_rect.collides_point(state.h_pos[0], state.h_pos[1], buffer=6.0):
                    step_r -= 8.0
                    break

        if is_terminal:
            a_node.visits += 1
            a_node.q_sum += step_r
            return step_r

        # Continuous-Observation Double Progressive Widening: |C(ha)| <= k_o * N(ha)^(alpha_o)
        a_node.visits += 1
        max_obs_children = max(1, int(math.ceil(self.k_o * (a_node.visits ** self.alpha_o))))
        new_node_created = False

        if len(a_node.obs_children) < max_obs_children:
            # Generate continuous noisy observation o ~ Z(. | s', a)
            if self._has_los(state.h_pos, state.i_pos, obstacles):
                obs_o: Optional[np.ndarray] = state.i_pos + rng.normal(0.0, self.obs_sigma, size=2).astype(np.float32)
            else:
                obs_o = None
            child_b = POMCPOWBeliefNode(num_actions=5)
            w = self._obs_likelihood(obs_o, state.h_pos, state.i_pos, obstacles)
            child_b.append_particle(state, w)
            a_node.obs_children.append((obs_o, child_b))
            new_node_created = True
        else:
            # Select existing observation node proportional to visit counts and append weighted particle
            child_visits = np.array([max(1, c[1].visits) for c in a_node.obs_children], dtype=np.float64)
            c_idx = int(rng.choice(len(a_node.obs_children), p=child_visits / np.sum(child_visits)))
            obs_o, child_b = a_node.obs_children[c_idx]
            w = self._obs_likelihood(obs_o, state.h_pos, state.i_pos, obstacles)
            child_b.append_particle(state, w)

        if new_node_created:
            future_val = self._rollout(state, depth + 1, obstacles, rng)
        else:
            # Resample state from weighted belief B(hao)
            hp, hv, ip, iv = child_b.sample_particle(rng)
            next_state = DeepSimulationState(hp, hv, ip, iv, width, height, ally_pos, None)
            future_val = self._simulate(child_b, next_state, depth + 1, obstacles, width, height, ally_pos, rng)

        total_r = step_r + self.discount_factor * future_val
        a_node.q_sum += total_r
        return total_r

    def _plan_direction(
        self,
        h_pos: np.ndarray,
        h_vel: np.ndarray,
        ally_pos: np.ndarray,
        b_mean: np.ndarray,
        particles: Optional[np.ndarray],
        obstacles: List[Obstacle],
        width: int,
        height: int,
        rng: np.random.Generator
    ) -> np.ndarray:
        self.total_mcts_calls += 1
        self.total_simulations_run += self.num_simulations
        root = POMCPOWBeliefNode(num_actions=5)

        has_particles = particles is not None and len(particles) > 0
        for _ in range(self.num_simulations):
            if has_particles:
                p_idx = int(rng.integers(0, len(particles)))
                p = particles[p_idx]
                i_pos = np.array([p[0] * width, p[1] * height], dtype=np.float32)
                i_vel = np.array([p[2] * 7.0, p[3] * 7.0], dtype=np.float32)
            else:
                i_pos = b_mean + rng.normal(0.0, 10.0, size=2).astype(np.float32)
                i_vel = rng.normal(0.0, 1.0, size=2).astype(np.float32)

            sim_state = DeepSimulationState(h_pos, h_vel, i_pos, i_vel, width, height, ally_pos, None)
            self._simulate(root, sim_state, 0, obstacles, width, height, ally_pos, rng)

        best_act = max(range(4), key=lambda a: (root.actions[a].visits, root.actions[a].q_value))
        return self.action_vectors[best_act]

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
        rng = self._get_agent_rng(agent_id)

        agent_beliefs = info.get("agent_beliefs", None)
        if agent_beliefs is not None and agent_id < len(agent_beliefs):
            ab = agent_beliefs[agent_id]
            b_mean = ab.get("belief_mean", None)
            particles = ab.get("particles", None)
            is_active = bool(ab.get("is_belief_active", False)) and (b_mean is not None)
        else:
            b_mean = info.get("belief_mean", None)
            particles = info.get("particles", None)
            is_active = bool(info.get("is_belief_active", False)) and (b_mean is not None)

        if is_active and b_mean is not None:
            plan_offset = (agent_id * 7) % self.replan_interval
            if (step + plan_offset) % self.replan_interval == 0 or not self.nav.current_paths.get(agent_id):
                other_ids = [j for j in range(len(h_positions)) if j != agent_id]
                ally_pos = h_positions[other_ids[0]] if other_ids else h_pos
                s_dir = self._plan_direction(h_pos, h_vel, ally_pos, b_mean, particles, obstacles, width, height, rng)
                s_len = float(np.linalg.norm(s_dir))
                if s_len > 0:
                    proj = min(150.0, max(50.0, float(np.linalg.norm(h_pos - b_mean)) * 1.15))
                    raw_t = h_pos + (s_dir / s_len) * proj
                    target = gmap.rc_to_xy(*gmap.nearest_walkable_rc(raw_t))
                else:
                    target = gmap.rc_to_xy(*gmap.nearest_walkable_rc(b_mean))
                self.nav.set_goal(agent_id, h_pos, target)
        else:
            self.nav.step_patrol(agent_id, h_pos, step, width, height)

        return self.nav.compute_action(agent_id, h_pos, h_vel, h_positions, rng, smooth=True)
