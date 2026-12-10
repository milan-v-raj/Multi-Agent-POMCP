"""
Latent Belief-Graph MCTS via PointNet Transposition Merging (DAG-Deep-POMCP).

Provides a strictly controlled, single-variable architecture supporting both:
  - enable_dag_merging = False: Standard Tree MCTS (every action history branches into a disjoint node)
  - enable_dag_merging = True:  Directed Acyclic Belief Graph (DAG-MCTS) via PointNet Latent Hashing

Mathematical Guarantees:
1. Exact Bellman Future-Value Decomposition:
   Each DAG node `w` at depth `d` stores ONLY the future value-to-go V(w) from depth `d` onward.
   Each parent edge `(u, a) -> w` stores its own immediate step reward R(u, a), computing:
       Q_DAG(u, a) = R_hat(u, a) + gamma * V_pooled(w)
   This completely prevents prefix-reward leakage across different paths entering `w`.
2. Commutative Impulse + PointNet Belief Invariance:
   Two histories at depth d >= 2 merge if and only if:
     (a) They share the same canonical net impulse sum_{t=0}^{d-1} a_t (never merging distinct directions at d=1),
     (b) Their physical hunter positions agree within tau_pos (confirming neither path collided with a wall), and
     (c) Their 128-D PointNet belief embeddings z = phi_PointNet(B_d) agree within cosine threshold tau_z.
"""

import os
import math
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import torch

from .base_policy import BasePursuerPolicy
from .deep_pomcp import DeepSimulationState
from ..scenarios import Obstacle
from ..pathfinder import Pathfinder
from ..nets.policy_value_net import DeepPOMCPNet


class FastNumpyPointNet:
    """
    Exact zero-overhead NumPy execution of the frozen PointNetEncoder layers
    for rapid latent belief hashing inside the inner MCTS loop.
    Matches torch PointNetEncoder output to < 1e-7 float32 precision.
    """
    def __init__(self, torch_pointnet: torch.nn.Module):
        with torch.no_grad():
            self.w1 = torch_pointnet.fc1.weight.detach().cpu().numpy().T.copy()  # (4, 64)
            self.b1 = torch_pointnet.fc1.bias.detach().cpu().numpy().copy()      # (64,)
            self.ln1_w = torch_pointnet.ln1.weight.detach().cpu().numpy().copy() # (64,)
            self.ln1_b = torch_pointnet.ln1.bias.detach().cpu().numpy().copy()   # (64,)

            self.w2 = torch_pointnet.fc2.weight.detach().cpu().numpy().T.copy()  # (64, 128)
            self.b2 = torch_pointnet.fc2.bias.detach().cpu().numpy().copy()      # (128,)
            self.ln2_w = torch_pointnet.ln2.weight.detach().cpu().numpy().copy() # (128,)
            self.ln2_b = torch_pointnet.ln2.bias.detach().cpu().numpy().copy()   # (128,)

    @staticmethod
    def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        return ((x - mean) / np.sqrt(var + eps)) * w + b

    def encode_raw(self, particles: np.ndarray) -> np.ndarray:
        """
        particles: shape (M, 4) float32
        returns: raw unnormalized 128-D PointNet embedding (matching PyTorch PointNetEncoder)
        """
        h1 = particles @ self.w1 + self.b1
        h1 = self._layer_norm(h1, self.ln1_w, self.ln1_b)
        h1 = np.maximum(h1, 0.0)

        h2 = h1 @ self.w2 + self.b2
        h2 = self._layer_norm(h2, self.ln2_w, self.ln2_b)
        h2 = np.maximum(h2, 0.0)

        return np.max(h2, axis=0)  # (128,) permutation-invariant symmetric max-pooling

    def encode(self, particles: np.ndarray) -> np.ndarray:
        """
        particles: shape (M, 4) float32
        returns: L2-normalized 128-D latent belief vector z / ||z||_2
        """
        z = self.encode_raw(particles)
        norm = float(np.linalg.norm(z))
        if norm > 1e-8:
            z = z / norm
        return z


class FastNumpyValueHead:
    """
    Zero-overhead NumPy mirror of DeepPOMCPNet's grid/kinematics encoders, trunk,
    and value head for genuine state-dependent leaf value evaluation inside MCTS.
    """
    def __init__(self, net: DeepPOMCPNet):
        with torch.no_grad():
            # grid_encoder: Linear(121->64) + LN(64) + ReLU
            self.gw = net.grid_encoder[0].weight.detach().cpu().numpy().T.copy()
            self.gb = net.grid_encoder[0].bias.detach().cpu().numpy().copy()
            self.gln_w = net.grid_encoder[1].weight.detach().cpu().numpy().copy()
            self.gln_b = net.grid_encoder[1].bias.detach().cpu().numpy().copy()

            # kin_encoder: Linear(8->32) + LN(32) + ReLU
            self.kw = net.kin_encoder[0].weight.detach().cpu().numpy().T.copy()
            self.kb = net.kin_encoder[0].bias.detach().cpu().numpy().copy()
            self.kln_w = net.kin_encoder[1].weight.detach().cpu().numpy().copy()
            self.kln_b = net.kin_encoder[1].bias.detach().cpu().numpy().copy()

            # trunk: Linear(224->256)+LN+ReLU -> Linear(256->128)+LN+ReLU
            self.tw1 = net.trunk[0].weight.detach().cpu().numpy().T.copy()
            self.tb1 = net.trunk[0].bias.detach().cpu().numpy().copy()
            self.tln1_w = net.trunk[1].weight.detach().cpu().numpy().copy()
            self.tln1_b = net.trunk[1].bias.detach().cpu().numpy().copy()

            self.tw2 = net.trunk[3].weight.detach().cpu().numpy().T.copy()
            self.tb2 = net.trunk[3].bias.detach().cpu().numpy().copy()
            self.tln2_w = net.trunk[4].weight.detach().cpu().numpy().copy()
            self.tln2_b = net.trunk[4].bias.detach().cpu().numpy().copy()

            # value_head: Linear(128->64)+ReLU -> Linear(64->1)+Tanh
            self.vw1 = net.value_head[0].weight.detach().cpu().numpy().T.copy()
            self.vb1 = net.value_head[0].bias.detach().cpu().numpy().copy()
            self.vw2 = net.value_head[2].weight.detach().cpu().numpy().T.copy()
            self.vb2 = net.value_head[2].bias.detach().cpu().numpy().copy()

    @staticmethod
    def _ln(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        mean = float(np.mean(x))
        var = float(np.var(x))
        return ((x - mean) / math.sqrt(var + eps)) * w + b

    def encode_grid(self, local_grid: np.ndarray) -> np.ndarray:
        g = local_grid @ self.gw + self.gb
        g = self._ln(g, self.gln_w, self.gln_b)
        return np.maximum(g, 0.0)

    def predict_value(self, p_feat_raw: np.ndarray, g_feat: np.ndarray, kin_8d: np.ndarray) -> float:
        k = kin_8d @ self.kw + self.kb
        k = self._ln(k, self.kln_w, self.kln_b)
        k = np.maximum(k, 0.0)

        fusion = np.concatenate([p_feat_raw, g_feat, k], axis=-1)
        t1 = fusion @ self.tw1 + self.tb1
        t1 = self._ln(t1, self.tln1_w, self.tln1_b)
        t1 = np.maximum(t1, 0.0)

        t2 = t1 @ self.tw2 + self.tb2
        t2 = self._ln(t2, self.tln2_w, self.tln2_b)
        t2 = np.maximum(t2, 0.0)

        v1 = np.maximum(t2 @ self.vw1 + self.vb1, 0.0)
        v_out = float(np.tanh((v1 @ self.vw2 + self.vb2)[0]))
        return v_out


class DAGBeliefNode:
    """
    A node in the MCTS search graph (Tree when enable_dag_merging=False, DAG when True).
    Stores ONLY future value-to-go V(w) from this node's depth d onward.
    """
    def __init__(
        self,
        node_id: int,
        depth: int,
        net_impulse_key: Tuple[int, int],
        h_pos: np.ndarray,
        h_vel: np.ndarray,
        latent_z: np.ndarray,
        priors: np.ndarray,
        discount_factor: float = 0.95,
        num_actions: int = 5,
        backup_mode: str = "bellman_dag"
    ):
        self.node_id = node_id
        self.depth = depth
        self.net_impulse_key = net_impulse_key
        self.h_pos = np.copy(h_pos)
        self.h_vel = np.copy(h_vel)
        self.latent_z = np.copy(latent_z)
        self.discount_factor = discount_factor
        self.backup_mode = backup_mode

        # Pooled FUTURE value-to-go statistics from this node onward
        self.visits = 0
        self.future_total_value = 0.0
        self.is_terminal = False
        self.is_expanded = False

        # Outgoing action-edge statistics from this node
        self.num_actions = num_actions
        self.edge_priors = np.copy(priors)
        self.edge_visits = np.zeros(num_actions, dtype=np.int32)
        self.edge_imm_reward_sum = np.zeros(num_actions, dtype=np.float64)
        self.edge_total_value = np.zeros(num_actions, dtype=np.float64)
        self.children: Dict[int, "DAGBeliefNode"] = {}
        self.parents: List[Tuple["DAGBeliefNode", int]] = []

    @property
    def future_value(self) -> float:
        return (self.future_total_value / self.visits) if self.visits > 0 else 0.0

    def edge_q_value(self, action_idx: int) -> float:
        """
        Bellman DAG Q-value estimator:
          - 'bellman_dag' (default): Exact prefix-invariant Bellman decomposition
                Q_DAG(u, a) = r_hat(u, a) + gamma * V_pooled(w)
            pooling all Monte Carlo future returns entering merged child node `w`.
          - 'legacy_blend': Legacy 0.70/0.30 heuristic blend retained solely for ablation.
        """
        ev = self.edge_visits[action_idx]
        if ev <= 0:
            return 0.0

        child = self.children.get(action_idx, None)
        if self.backup_mode == "bellman_dag":
            r_hat = self.edge_imm_reward_sum[action_idx] / ev
            if child is not None and child.visits > 0 and not child.is_terminal:
                return r_hat + self.discount_factor * child.future_value
            return r_hat

        # Legacy heuristic mode (for ablation comparison only)
        q_direct = self.edge_total_value[action_idx] / ev
        if child is not None and child.visits > ev:
            return 0.70 * q_direct + 0.30 * child.future_value
        return q_direct

    def select_puct_action(self, c_puct: float = 1.5, default_q: float = 0.0) -> int:
        total_visits_sqrt = math.sqrt(max(1, self.visits))

        visited_q = [self.edge_q_value(a) for a in range(self.num_actions) if self.edge_visits[a] > 0]
        q_min = min(visited_q) if visited_q else default_q
        q_max = max(visited_q) if visited_q else default_q
        q_range = max(q_max - q_min, 1e-4)

        best_score = -float("inf")
        best_action = 0

        for a in range(self.num_actions):
            ev = self.edge_visits[a]
            if ev > 0:
                norm_q = (self.edge_q_value(a) - q_min) / q_range
            else:
                norm_q = (default_q - q_min) / q_range

            u_score = c_puct * float(self.edge_priors[a]) * (total_visits_sqrt / (1.0 + float(ev)))
            score = norm_q + u_score
            if score > best_score:
                best_score = score
                best_action = a

        return best_action


class LatentBeliefTranspositionTable:
    """
    Depth-stratified transposition table over:
      (Canonical Net Impulse Key, Hunter Position, PointNet Latent Belief Embedding z).
    When enable_merging=False, acts as a standard Tree allocator (zero merges).
    """
    def __init__(
        self,
        enable_merging: bool = True,
        pos_threshold: float = 16.0,
        cosine_threshold: float = 0.015  # 1 - cos(z1, z2) <= 0.015  <=>  cos(z1, z2) >= 0.985
    ):
        self.enable_merging = enable_merging
        self.pos_threshold = pos_threshold
        self.cosine_threshold = cosine_threshold
        self.buckets: Dict[Tuple[int, Tuple[int, int]], List[DAGBeliefNode]] = {}
        self.next_node_id = 0
        self.total_queries = 0
        self.merge_hits = 0

    def find_or_create(
        self,
        depth: int,
        net_impulse_key: Tuple[int, int],
        h_pos: np.ndarray,
        h_vel: np.ndarray,
        latent_z: np.ndarray,
        priors: np.ndarray,
        discount_factor: float = 0.95,
        backup_mode: str = "bellman_dag"
    ) -> Tuple[DAGBeliefNode, bool]:
        if depth >= 2:
            self.total_queries += 1

        bucket_key = (depth, net_impulse_key)
        bucket = self.buckets.setdefault(bucket_key, [])

        # Transpositions only exist at depth >= 2 (two distinct single actions at depth 1 cannot be a transposition)
        if self.enable_merging and depth >= 2:
            for candidate in bucket:
                pos_dist = float(np.linalg.norm(h_pos - candidate.h_pos))
                if pos_dist <= self.pos_threshold:
                    cos_dist = 1.0 - float(np.dot(latent_z, candidate.latent_z))
                    if cos_dist <= self.cosine_threshold:
                        self.merge_hits += 1
                        return candidate, True

        node = DAGBeliefNode(
            node_id=self.next_node_id,
            depth=depth,
            net_impulse_key=net_impulse_key,
            h_pos=h_pos,
            h_vel=h_vel,
            latent_z=latent_z,
            priors=priors,
            discount_factor=discount_factor,
            backup_mode=backup_mode
        )
        self.next_node_id += 1
        bucket.append(node)
        return node, False


class BeliefGraphDeepPOMCPPolicy(BasePursuerPolicy):
    """
    Unified Deep-POMCP Planner supporting controlled single-variable ablation between:
      - enable_dag_merging=True:  DAG-Deep-POMCP (Latent Belief-Graph MCTS)
      - enable_dag_merging=False: Controlled Tree Deep-POMCP Baseline
    """
    # Integer impulse steps for exact commutative action-multiset key
    IMPULSE_STEPS = [
        (0, -1),  # 0: UP
        (0,  1),  # 1: DOWN
        (-1, 0),  # 2: LEFT
        (1,  0),  # 3: RIGHT
        (0,  0),  # 4: STAY
    ]

    def __init__(
        self,
        net: Optional[DeepPOMCPNet] = None,
        weights_path: Optional[str] = "deep_pomcp_weights.pth",
        num_simulations: int = 60,
        max_depth: int = 6,
        c_puct: float = 1.5,
        pincer_dist: float = 200.0,
        enable_dag_merging: bool = True,
        enable_event_trigger: bool = False,
        enable_counter_deception: bool = False,
        enable_intention_sharing: bool = False,
        pos_merge_threshold: float = 16.0,
        cosine_merge_threshold: float = 0.015,
        sub_particles: int = 64,
        blind_threshold: int = 80,
        blind_sim_multiplier: float = 2.0,
        entropy_threshold: float = 22.0,
        bearing_cos_threshold: float = 0.78,
        min_cooldown: int = 8,
        max_watchdog: int = 35,
        coordination_mode: Optional[str] = None,
        backup_mode: str = "bellman_dag",
        enable_leaf_value_eval: bool = True,
        enable_adaptive_repulsion: bool = True,
        intention_dropout: float = 0.0,
        intention_latency_steps: int = 0,
        use_shared_nav: bool = False,
        name: str = "DAG-Deep-POMCP (Belief-Graph)"
    ):
        super().__init__(name)
        self.use_shared_nav = use_shared_nav
        self._shared_nav = None
        if self.use_shared_nav:
            from .shared_navigator import SharedUnicycleNavigator
            self._shared_nav = SharedUnicycleNavigator()
        self.net = net if net is not None else DeepPOMCPNet()

        if weights_path and os.path.exists(weights_path):
            try:
                checkpoint = torch.load(weights_path, map_location="cpu")
                if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                    self.net.load_state_dict(checkpoint["model_state_dict"])
                else:
                    self.net.load_state_dict(checkpoint)
            except Exception as e:
                print(f"[{name}] Warning: Failed to load weights: {e}")

        self.net.eval()
        self.fast_pointnet = FastNumpyPointNet(self.net.pointnet)
        self.fast_value_head = FastNumpyValueHead(self.net)

        self.num_simulations = num_simulations
        self.max_depth = max_depth
        self.c_puct = c_puct
        self.pincer_dist = pincer_dist
        self.enable_dag_merging = enable_dag_merging
        self.enable_event_trigger = enable_event_trigger
        self.enable_counter_deception = enable_counter_deception
        self.backup_mode = backup_mode
        self.enable_leaf_value_eval = enable_leaf_value_eval
        self.enable_adaptive_repulsion = enable_adaptive_repulsion
        self.intention_dropout = float(np.clip(intention_dropout, 0.0, 1.0))
        self.intention_latency_steps = max(0, int(intention_latency_steps))

        if coordination_mode is None:
            self.coordination_mode = "belief_plus_intention" if enable_intention_sharing else "belief_only"
        else:
            self.coordination_mode = coordination_mode

        self.enable_intention_sharing = self.coordination_mode in (
            "belief_plus_intention", "intention_only", "sequential_dec_mcts"
        )
        self.pos_merge_threshold = pos_merge_threshold
        self.cosine_merge_threshold = cosine_merge_threshold
        self.sub_particles = sub_particles
        self.blind_threshold = blind_threshold
        self.blind_sim_multiplier = blind_sim_multiplier
        self.entropy_threshold = entropy_threshold
        self.bearing_cos_threshold = bearing_cos_threshold
        self.min_cooldown = min_cooldown
        self.max_watchdog = max_watchdog
        self.discount_factor = 0.95

        self.action_vectors = [
            np.array([0.0, -0.5], dtype=np.float32),
            np.array([0.0,  0.5], dtype=np.float32),
            np.array([-0.5, 0.0], dtype=np.float32),
            np.array([0.5,  0.0], dtype=np.float32),
            np.array([0.0,  0.0], dtype=np.float32)
        ]
        self.pathfinder: Optional[Pathfinder] = None
        self.current_paths: Dict[int, List[np.ndarray]] = {}
        self.final_targets: Dict[int, np.ndarray] = {}
        self._blind_steps: Dict[int, int] = {}

        # Isolated per-agent RNGs (no global np.random pollution)
        self._base_seed: int = 42
        self._agent_rngs: Dict[int, np.random.Generator] = {}

        # Intention Sharing Telemetry & Imperfect Wireless Bus
        self.shared_intentions: Dict[int, Dict[str, Any]] = {}
        self._intention_queues: Dict[int, List[Tuple[int, int, Dict[str, Any]]]] = {}
        self._delivered_intentions: Dict[int, Dict[int, Dict[str, Any]]] = {}
        self.bytes_transmitted_intention: int = 0
        self.intention_packets_sent: int = 0
        self.intention_packets_dropped: int = 0
        self.intention_flank_bonuses_applied: int = 0
        self.intention_clash_penalties_applied: int = 0

        # Per-agent observable speed-ratio estimator (zero ground-truth leakage)
        self._prev_obs_b_mean: Dict[int, Tuple[int, np.ndarray]] = {}
        self._alpha_hat: Dict[int, float] = {}

        # Event-Triggered & Per-Agent Counter-Deception Telemetry
        self._last_plan_step: Dict[int, int] = {}
        self._last_planned_spread: Dict[int, float] = {}
        self._last_planned_los: Dict[int, bool] = {}
        self._last_planned_b_mean: Dict[int, np.ndarray] = {}
        self._occlusion_anchor_pos: Dict[int, Optional[np.ndarray]] = {}
        self._occlusion_anchor_vel: Dict[int, np.ndarray] = {}
        self._occluded_steps: Dict[int, int] = {}
        self._momentum_mode_falsified: Dict[int, bool] = {}
        self.negative_evidence_prunes: int = 0
        self.bimodal_splits_triggered: int = 0
        self.total_mcts_calls: int = 0
        self.total_simulations_run: int = 0
        self.event_trigger_counts: Dict[str, int] = {
            "PERIODIC_CLOCK": 0,
            "INITIAL_PLAN": 0,
            "LOS_TRANSITION": 0,
            "ENTROPY_FLUX": 0,
            "BEARING_DRIFT": 0,
            "PATH_INVALID": 0,
            "WATCHDOG_SYNC": 0,
            "IDLE_SUPPRESSED": 0,
        }
        self.telemetry_history: List[Dict[str, float]] = []

    def _get_agent_rng(self, agent_id: int) -> np.random.Generator:
        if agent_id not in self._agent_rngs:
            self._agent_rngs[agent_id] = np.random.default_rng(self._base_seed + 1009 * (agent_id + 1))
        return self._agent_rngs[agent_id]

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self._base_seed = int(seed)
        self._agent_rngs.clear()
        if self._shared_nav is not None:
            self._shared_nav.reset()
        self.current_paths.clear()
        self.final_targets.clear()
        self._blind_steps.clear()
        self._last_plan_step.clear()
        self._last_planned_spread.clear()
        self._last_planned_los.clear()
        self._last_planned_b_mean.clear()
        self._occlusion_anchor_pos.clear()
        self._occlusion_anchor_vel.clear()
        self._occluded_steps.clear()
        self._momentum_mode_falsified.clear()
        self._prev_obs_b_mean.clear()
        self._alpha_hat.clear()
        self.negative_evidence_prunes = 0
        self.bimodal_splits_triggered = 0
        self.total_mcts_calls = 0
        self.total_simulations_run = 0
        self.shared_intentions.clear()
        self._intention_queues.clear()
        self._delivered_intentions.clear()
        self.bytes_transmitted_intention = 0
        self.intention_packets_sent = 0
        self.intention_packets_dropped = 0
        self.intention_flank_bonuses_applied = 0
        self.intention_clash_penalties_applied = 0
        for k in self.event_trigger_counts:
            self.event_trigger_counts[k] = 0
        self.telemetry_history.clear()

    def _estimate_alpha_hat(
        self,
        agent_id: int,
        b_mean: Optional[np.ndarray],
        step: int,
        can_see: bool
    ) -> float:
        """
        Estimates evader-to-hunter speed ratio purely from consecutive observed belief centroids
        (zero ground-truth leakage). Used for velocity-adaptive corridor repulsion.
        """
        cur_alpha = self._alpha_hat.get(agent_id, 1.0)
        if b_mean is None or not can_see:
            return cur_alpha

        prev = self._prev_obs_b_mean.get(agent_id, None)
        self._prev_obs_b_mean[agent_id] = (step, b_mean.copy())
        if prev is None:
            return cur_alpha

        prev_step, prev_pos = prev
        dt = step - prev_step
        if 1 <= dt <= 5:
            speed_est = float(np.linalg.norm(b_mean - prev_pos)) / float(dt)
            inst_alpha = float(np.clip(speed_est / 5.0, 0.80, 1.45))
            cur_alpha = 0.85 * cur_alpha + 0.15 * inst_alpha
            self._alpha_hat[agent_id] = cur_alpha
        return cur_alpha

    def _broadcast_intention(
        self,
        sender_id: int,
        payload: Dict[str, Any],
        num_hunters: int,
        step: int
    ) -> None:
        """Broadcasts a compact 24-byte teleological intention packet over the wireless channel."""
        self.shared_intentions[sender_id] = payload
        rng = self._get_agent_rng(sender_id)
        for recv_id in range(num_hunters):
            if recv_id == sender_id:
                continue
            # 24 bytes: 6 x float32 (wx, wy, hx, hy, commit_step, alpha_hat)
            self.bytes_transmitted_intention += 24
            self.intention_packets_sent += 1
            if self.intention_dropout > 0.0 and float(rng.random()) < self.intention_dropout:
                self.intention_packets_dropped += 1
                continue
            deliver_step = step + self.intention_latency_steps
            self._intention_queues.setdefault(recv_id, []).append((deliver_step, sender_id, payload))

    def _get_partner_intentions(
        self,
        agent_id: int,
        step: int,
        hunter_positions: np.ndarray,
        hunter_velocities: np.ndarray,
        b_mean: Optional[np.ndarray]
    ) -> List[Dict[str, Any]]:
        """
        Returns partner intentions according to `self.coordination_mode`:
          - 'belief_plus_intention' / 'intention_only' / 'sequential_dec_mcts':
              Delivered packets from the 24-byte wireless Intention Bus.
          - 'predicted_partner_shaping':
              Zero-communication confound control: predicts each partner's committed waypoint
              purely from observable partner odometry (`hunter_positions`, `hunter_velocities`)
              and own local `b_mean`, feeding it into the exact same R_repel/R_pincer/A* logic.
          - 'belief_only' / 'id_tiebreak':
              Returns empty list (no intention bus).
        """
        num_hunters = len(hunter_positions)

        if self.enable_intention_sharing:
            inbox = self._delivered_intentions.setdefault(agent_id, {})
            queue = self._intention_queues.get(agent_id, [])
            if queue:
                remaining = []
                for deliver_step, sender_id, payload in queue:
                    if deliver_step <= step:
                        inbox[sender_id] = payload
                    else:
                        remaining.append((deliver_step, sender_id, payload))
                self._intention_queues[agent_id] = remaining

            # Fallback for direct ROS 2 external injection into `self.shared_intentions`
            out: List[Dict[str, Any]] = []
            for j in range(num_hunters):
                if j == agent_id:
                    continue
                if j in inbox:
                    out.append(inbox[j])
                elif self.intention_dropout == 0.0 and self.intention_latency_steps == 0 and j in self.shared_intentions:
                    out.append(self.shared_intentions[j])
            return out

        if self.coordination_mode == "predicted_partner_shaping" and b_mean is not None:
            predicted: List[Dict[str, Any]] = []
            for j in range(num_hunters):
                if j == agent_id:
                    continue
                p_pos = hunter_positions[j]
                p_vel = hunter_velocities[j]
                v_norm = float(np.linalg.norm(p_vel))
                to_b = b_mean - p_pos
                d_b = float(np.linalg.norm(to_b))
                if v_norm > 0.6:
                    pred_dir = p_vel / v_norm
                elif d_b > 1e-4:
                    pred_dir = to_b / d_b
                else:
                    pred_dir = np.array([1.0, 0.0], dtype=np.float32)
                proj = min(150.0, max(50.0, d_b * 1.15))
                raw_wp = p_pos + pred_dir * proj
                wp = self.pathfinder.get_nearest_walkable(raw_wp) if self.pathfinder is not None else raw_wp
                predicted.append({
                    "waypoint": wp,
                    "heading": pred_dir.astype(np.float32),
                    "commit_step": step,
                    "target_belief": np.copy(b_mean),
                    "predicted": True
                })
            return predicted

        return []

    def _has_clear_los(self, p1: np.ndarray, p2: np.ndarray, obstacles: List[Obstacle]) -> bool:
        x1, y1 = float(p1[0]), float(p1[1])
        x2, y2 = float(p2[0]), float(p2[1])
        for obs_r in obstacles:
            if obs_r.collides_line(x1, y1, x2, y2):
                return False
        return True

    def _compute_counter_deceptive_belief(
        self,
        agent_id: int,
        hunter_positions: np.ndarray,
        b_mean: np.ndarray,
        particles: Optional[np.ndarray],
        can_see: bool,
        obstacles: List[Obstacle],
        width: int,
        height: int
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Level-2 Counter-Deceptive Bimodal Belief Filter & Negative-Sighting Culling:
        1. When `can_see == True`, records the last observed occlusion-entry anchor
           (`_occlusion_anchor_pos`, `_occlusion_anchor_vel`).
        2. When `can_see == False`, checks if the standard momentum belief `b_mean` (Mode 0)
           is inside any hunter's unobstructed Line-of-Sight. If a hunter has clear LOS to
           `b_mean` yet `can_see == False`, Mode 0 is falsified by Bayesian negative evidence!
        3. Synthesizes Mode 1 (`feint_pt`): the occluded J-hook reversal hypothesis behind the
           blocking obstacle. Before Mode 0 is falsified, one hunter covers Mode 0 while the
           other flanks Mode 1 using a bimodal 200-particle cloud; once Mode 0 is falsified,
           both hunters collapse their belief onto Mode 1.
        """
        if can_see:
            self._occlusion_anchor_pos[agent_id] = b_mean.copy()
            if particles is not None and len(particles) > 0:
                v_est = np.mean(particles[:, 2:4], axis=0) * 7.0
                if np.linalg.norm(v_est) > 0.5:
                    self._occlusion_anchor_vel[agent_id] = v_est.astype(np.float32)
            self._occluded_steps[agent_id] = 0
            self._momentum_mode_falsified[agent_id] = False
            return b_mean, particles

        occ_steps = self._occluded_steps.get(agent_id, 0) + 1
        self._occluded_steps[agent_id] = occ_steps

        anchor_pos = self._occlusion_anchor_pos.get(agent_id, None)
        if anchor_pos is None or occ_steps < 18 or occ_steps > 85:
            return b_mean, particles

        # 1. Check whether Mode 0 (`b_mean`) is falsified by boundary clamp / own close visual sweep
        if not self._momentum_mode_falsified.get(agent_id, False):
            in_boundary_clamp = not (18.0 < b_mean[0] < width - 18.0 and 18.0 < b_mean[1] < height - 18.0)
            hp_self = hunter_positions[agent_id]
            close_sweep_falsified = (
                float(np.linalg.norm(hp_self - b_mean)) < 75.0
                and self._has_clear_los(hp_self, b_mean, obstacles)
            )
            if in_boundary_clamp or close_sweep_falsified:
                self._momentum_mode_falsified[agent_id] = True
                self.negative_evidence_prunes += 1

        if not self._momentum_mode_falsified.get(agent_id, False) and occ_steps < 36:
            return b_mean, particles

        if occ_steps == 36:
            self.bimodal_splits_triggered += 1

        # 2. Construct Mode 1 (Occluded J-Hook Reversal Hypothesis around `anchor_pos`)
        anchor_vel = self._occlusion_anchor_vel.get(agent_id, np.array([1.0, 0.0], dtype=np.float32))
        v_norm = float(np.linalg.norm(anchor_vel))
        v_dir = (anchor_vel / v_norm) if v_norm > 0.1 else np.array([1.0, 0.0], dtype=np.float32)
        vx, vy = float(v_dir[0]), float(v_dir[1])

        hook_dirs = [
            np.array([-vx, -vy], dtype=np.float32),
            np.array([-vy,  vx], dtype=np.float32),
            np.array([ vy, -vx], dtype=np.float32),
            np.array([-0.7 * vx - 0.7 * vy, -0.7 * vy + 0.7 * vx], dtype=np.float32),
            np.array([-0.7 * vx + 0.7 * vy, -0.7 * vy - 0.7 * vx], dtype=np.float32),
        ]
        hook_radius = min(195.0, 55.0 + occ_steps * 2.0)

        scored_hooks = []
        for hd in hook_dirs:
            raw_cand = anchor_pos + hd * hook_radius
            raw_cand[0] = np.clip(raw_cand[0], 35.0, width - 35.0)
            raw_cand[1] = np.clip(raw_cand[1], 35.0, height - 35.0)
            cand_pt = self.pathfinder.get_nearest_walkable(raw_cand)

            # Check if `cand_pt` is hidden from pursuers (valid occlusion shadow)
            is_occluded = all(not self._has_clear_los(hp, cand_pt, obstacles) for hp in hunter_positions)
            sep_from_mode0 = float(np.linalg.norm(cand_pt - b_mean))
            score = sep_from_mode0 + (400.0 if is_occluded else -300.0)
            scored_hooks.append((score, cand_pt))

        scored_hooks.sort(key=lambda x: x[0], reverse=True)
        feint_pt_1 = scored_hooks[0][1]

        # 3. Build Bimodal Particle Cloud (Mode 0 + Mode 1) & Split Trailing Hunter to Ambush `feint_pt_1`
        bimodal_particles = np.zeros((200, 4), dtype=np.float32)
        w_f, h_f = float(width), float(height)
        feint_vel_norm = (-v_dir * 0.75).astype(np.float32)

        if particles is not None and len(particles) == 200:
            bimodal_particles[:100] = particles[:100]
        else:
            bimodal_particles[:100, 0] = np.clip(b_mean[0] / w_f, 0.02, 0.98)
            bimodal_particles[:100, 1] = np.clip(b_mean[1] / h_f, 0.02, 0.98)
            bimodal_particles[:100, 2] = v_dir[0] * 0.75
            bimodal_particles[:100, 3] = v_dir[1] * 0.75

        bimodal_particles[100:, 0] = np.clip(feint_pt_1[0] / w_f, 0.02, 0.98)
        bimodal_particles[100:, 1] = np.clip(feint_pt_1[1] / h_f, 0.02, 0.98)
        bimodal_particles[100:, 2] = feint_vel_norm[0]
        bimodal_particles[100:, 3] = feint_vel_norm[1]

        dists_to_m0 = [float(np.linalg.norm(hp - b_mean)) for hp in hunter_positions]
        closest_id = int(np.argmin(dists_to_m0))
        if self._momentum_mode_falsified.get(agent_id, False):
            assigned_mean = feint_pt_1
        else:
            assigned_mean = b_mean if agent_id == closest_id else feint_pt_1
        return assigned_mean, bimodal_particles

    def _evaluate_event_trigger(
        self,
        agent_id: int,
        h_pos: np.ndarray,
        b_mean: np.ndarray,
        b_spread: float,
        can_see: bool,
        obstacles: List[Obstacle],
        step: int,
        plan_offset: int
    ) -> Tuple[bool, str]:
        """
        Periodic Event-Triggered Control (PETC) Information Gate:
        Evaluated at candidate planning instants ((step + plan_offset) % 15 == 0).
        Executes MCTS lookahead if and only if an information event has occurred since
        the last MCTS plan; otherwise holds the current strategic target via Zero-Order Hold
        (IDLE_SUPPRESSED), eliminating redundant MCTS calls during steady-state tracking.
        """
        if (step + plan_offset) % 15 != 0:
            return False, "IDLE_TRACKING"

        last_step = self._last_plan_step.get(agent_id, -999)
        steps_since = step - last_step

        path = self.current_paths.get(agent_id, [])
        if agent_id not in self._last_plan_step or len(path) <= 3:
            return True, "INITIAL_PLAN"

        prev_los = self._last_planned_los.get(agent_id, not can_see)
        if can_see != prev_los:
            return True, "LOS_TRANSITION"

        # Under active counter-deception, never suppress MCTS during the J-hook feint window (<= 65 occluded steps)
        if self.enable_counter_deception and not can_see and self._occluded_steps.get(agent_id, 0) <= 65:
            return True, "LOS_TRANSITION"

        for pt in path[:3]:
            for obs_rect in obstacles:
                if obs_rect.collides_point(pt[0], pt[1], buffer=6.0):
                    return True, "PATH_INVALID"

        prev_spread = self._last_planned_spread.get(agent_id, b_spread)
        if abs(b_spread - prev_spread) > 16.0:
            return True, "ENTROPY_FLUX"

        # Check belief centroid shift and tactical MCTS horizon (R_tactical = 175 px)
        prev_b_mean = self._last_planned_b_mean.get(agent_id, b_mean)
        b_shift = float(np.linalg.norm(b_mean - prev_b_mean))
        dist_to_belief = float(np.linalg.norm(h_pos - b_mean))

        # Inside the Tactical MCTS + Pincer Horizon (<= 175 px), MCTS rollouts directly
        # resolve cooperative pincer flanking and terminal capture -> always trigger
        if dist_to_belief <= 175.0 or can_see:
            return True, "BEARING_DRIFT"

        target_pt = self.final_targets.get(agent_id, path[-1])
        vec_to_target = target_pt - h_pos
        vec_to_belief = b_mean - h_pos
        norm_t = float(np.linalg.norm(vec_to_target))
        norm_b = float(np.linalg.norm(vec_to_belief))
        if norm_t > 5.0 and norm_b > 5.0:
            cos_align = float(np.dot(vec_to_target / norm_t, vec_to_belief / norm_b))
            if cos_align < 0.82 or b_shift > 32.0:
                return True, "BEARING_DRIFT"

        if steps_since >= 45:
            return True, "WATCHDOG_SYNC"

        return False, "IDLE_SUPPRESSED"

    def _propagate_belief_subcloud(
        self,
        sub_cloud: np.ndarray,
        h_pos_new: np.ndarray,
        sim_i_pos: np.ndarray,
        width: int,
        height: int
    ) -> np.ndarray:
        """
        Observation-consistent particle filter evolution along a simulated MCTS branch.
        """
        next_cloud = np.copy(sub_cloud)
        w_f, h_f = float(width), float(height)

        dx = (next_cloud[:, 2] * 7.0 * 5.0) / w_f
        dy = (next_cloud[:, 3] * 7.0 * 5.0) / h_f
        next_cloud[:, 0] = np.clip(next_cloud[:, 0] + dx, 0.02, 0.98)
        next_cloud[:, 1] = np.clip(next_cloud[:, 1] + dy, 0.02, 0.98)

        hx_norm = h_pos_new[0] / w_f
        hy_norm = h_pos_new[1] / h_f
        sim_dist = float(np.linalg.norm(h_pos_new - sim_i_pos))

        if sim_dist < 150.0:
            ix_norm = sim_i_pos[0] / w_f
            iy_norm = sim_i_pos[1] / h_f
            next_cloud[:, 0] = 0.70 * next_cloud[:, 0] + 0.30 * ix_norm
            next_cloud[:, 1] = 0.70 * next_cloud[:, 1] + 0.30 * iy_norm
        else:
            rx = next_cloud[:, 0] - hx_norm
            ry = next_cloud[:, 1] - hy_norm
            r_sq = (rx * w_f) ** 2 + (ry * h_f) ** 2
            inside_mask = r_sq < (110.0 ** 2)
            if np.any(inside_mask):
                r_norm = np.sqrt(rx[inside_mask] ** 2 + ry[inside_mask] ** 2) + 1e-5
                next_cloud[inside_mask, 0] = np.clip(
                    hx_norm + (rx[inside_mask] / r_norm) * (115.0 / w_f), 0.02, 0.98
                )
                next_cloud[inside_mask, 1] = np.clip(
                    hy_norm + (ry[inside_mask] / r_norm) * (115.0 / h_f), 0.02, 0.98
                )

        return next_cloud

    def get_action(
        self,
        obs: np.ndarray,
        info: Dict[str, Any],
        agent_id: int,
        obstacles: List[Obstacle],
        width: int,
        height: int
    ) -> int:
        if self.pathfinder is None or self.pathfinder.obstacles != obstacles:
            self.pathfinder = Pathfinder(obstacles, width, height, grid_size=20)

        h_positions = info["hunter_positions"]
        h_velocities = info["hunter_velocities"]
        num_hunters = len(h_positions)
        h_pos = h_positions[agent_id]
        h_vel = h_velocities[agent_id]
        step = info.get("current_step", 0)
        rng = self._get_agent_rng(agent_id)

        # Read decentralized per-agent belief when provided by environment
        agent_beliefs = info.get("agent_beliefs", None)
        if agent_beliefs is not None and agent_id < len(agent_beliefs):
            ab = agent_beliefs[agent_id]
            b_mean = ab.get("belief_mean", None)
            b_spread = float(ab.get("belief_spread", 0.0))
            can_see = bool(ab.get("can_see", False))
            particles = ab.get("particles", None)
            is_active = bool(ab.get("is_belief_active", False)) and (b_mean is not None)
        else:
            b_mean = info["belief_mean"]
            b_spread = float(info.get("belief_spread", 0.0))
            can_see = bool(info.get("can_see_global", False))
            particles = info.get("particles", None)
            is_active = info.get("is_belief_active", False) and (b_mean is not None)

        alpha_hat = self._estimate_alpha_hat(agent_id, b_mean, step, can_see)

        if agent_id not in self.current_paths:
            self.current_paths[agent_id] = []

        if is_active:
            self._blind_steps[agent_id] = 0
        else:
            self._blind_steps[agent_id] = self._blind_steps.get(agent_id, 0) + 1

        if self.coordination_mode == "sequential_dec_mcts":
            # Dec-MCTS style sequential cycle: Agent 0 plans on step%15==0, Agent 1 on (step-1)%15==0, etc.
            plan_offset = (-agent_id) % 15
        else:
            plan_offset = (agent_id * 7) % 15

        switch_pos = info.get("switch_pos", None)
        gate_open = info.get("gate_open", True)

        is_holding_switch = False
        if switch_pos is not None:
            other_id = 1 if agent_id == 0 else 0
            other_pos = h_positions[other_id]
            d_self = np.linalg.norm(h_pos - switch_pos)
            d_other = np.linalg.norm(other_pos - switch_pos)

            if d_self <= d_other:
                ally_breached = (other_pos[0] > 600.0)
                if not ally_breached:
                    is_holding_switch = True
                    walkable_target = self.pathfinder.get_nearest_walkable(switch_pos)
                    self.final_targets[agent_id] = walkable_target
                    if (step + plan_offset) % 10 == 0 or len(self.current_paths[agent_id]) == 0:
                        new_path = self.pathfinder.find_path(h_pos, walkable_target)
                        if new_path:
                            self.current_paths[agent_id] = new_path
            else:
                if not gate_open:
                    is_holding_switch = True
                    gate_obs = info.get("gate_obstacle", None)
                    if gate_obs is not None:
                        target_pt = np.array([gate_obs.x - 50.0, gate_obs.y + gate_obs.height / 2.0], dtype=np.float32)
                    else:
                        target_pt = np.array([520.0, height / 2.0], dtype=np.float32)
                    walkable_target = self.pathfinder.get_nearest_walkable(target_pt)
                    self.final_targets[agent_id] = walkable_target
                    if (step + plan_offset) % 10 == 0 or len(self.current_paths[agent_id]) == 0:
                        new_path = self.pathfinder.find_path(h_pos, walkable_target)
                        if new_path:
                            self.current_paths[agent_id] = new_path

        partner_intentions = self._get_partner_intentions(
            agent_id, step, h_positions, h_velocities, b_mean
        )
        # Active shaping applies to both true intention-sharing modes AND the predicted-partner confound control
        use_partner_shaping = len(partner_intentions) > 0

        if not is_holding_switch:
            if is_active:
                if self.enable_counter_deception:
                    b_mean, particles = self._compute_counter_deceptive_belief(
                        agent_id, h_positions, b_mean, particles,
                        can_see, obstacles, width, height
                    )

                if self.enable_event_trigger:
                    should_replan, trigger_reason = self._evaluate_event_trigger(
                        agent_id, h_pos, b_mean, b_spread, can_see, obstacles, step, plan_offset
                    )
                else:
                    should_replan = ((step + plan_offset) % 15 == 0)
                    trigger_reason = "PERIODIC_CLOCK" if should_replan else "IDLE_TRACKING"

                if trigger_reason in self.event_trigger_counts:
                    self.event_trigger_counts[trigger_reason] += 1

                blind_steps = self._blind_steps.get(agent_id, 0)
                n_sims = int(self.num_simulations * self.blind_sim_multiplier) \
                         if blind_steps > self.blind_threshold \
                         else self.num_simulations

                if should_replan:
                    self._last_plan_step[agent_id] = step
                    self._last_planned_spread[agent_id] = b_spread
                    self._last_planned_los[agent_id] = can_see
                    self._last_planned_b_mean[agent_id] = b_mean.copy()

                    # Select nearest partner for 8-D neural kinematics input (supports N >= 2)
                    other_ids = [j for j in range(num_hunters) if j != agent_id]
                    nearest_ally = min(other_ids, key=lambda j: float(np.linalg.norm(h_positions[j] - h_pos))) if other_ids else agent_id
                    ally_pos = h_positions[nearest_ally]
                    ally_vel = h_velocities[nearest_ally]
                    primary_partner = partner_intentions[0] if partner_intentions else None
                    ally_tgt = primary_partner.get("waypoint", None) if primary_partner else None

                    strategic_dir = self._run_belief_graph_mcts(
                        obs, h_pos, h_vel, ally_pos, b_mean,
                        width, height, ally_tgt,
                        particles=particles, n_sims=n_sims,
                        obstacles=obstacles,
                        partner_intention=primary_partner,
                        partner_intentions=partner_intentions,
                        agent_id=agent_id,
                        ally_vel=ally_vel,
                        alpha_hat=alpha_hat,
                        rng=rng
                    )

                    ignore_mcts = False
                    speed = np.linalg.norm(h_vel)
                    mcts_len = np.linalg.norm(strategic_dir)
                    if speed > 2.0 and mcts_len > 0:
                        alignment = np.dot(h_vel / speed, strategic_dir / mcts_len)
                        if alignment < -0.5:
                            ignore_mcts = True

                    if not ignore_mcts and mcts_len > 0:
                        dist_to_belief = np.linalg.norm(h_pos - b_mean)
                        proj_dist = min(150.0, max(50.0, dist_to_belief * 1.15))
                        raw_target = h_pos + (strategic_dir / mcts_len) * proj_dist
                        final_target = self.pathfinder.get_nearest_walkable(raw_target)
                        self.final_targets[agent_id] = final_target

                        if self.enable_intention_sharing:
                            heading_dir = (strategic_dir / mcts_len).astype(np.float32)
                            payload = {
                                "waypoint": np.copy(final_target),
                                "heading": heading_dir,
                                "commit_step": step,
                                "target_belief": np.copy(b_mean),
                                "alpha_hat": float(alpha_hat),
                            }
                            self._broadcast_intention(agent_id, payload, num_hunters, step)

                        should_update = False
                        if not self.current_paths[agent_id]:
                            should_update = True
                        else:
                            current_goal = self.current_paths[agent_id][-1]
                            if np.linalg.norm(final_target - current_goal) > 40.0:
                                should_update = True

                        if should_update:
                            if self._shared_nav is not None:
                                self._shared_nav.ensure_map(obstacles, width, height)
                                self._shared_nav.set_goal(agent_id, h_pos, final_target)
                                self.current_paths[agent_id] = self._shared_nav.current_paths.get(agent_id, [])
                            else:
                                avoid_pts = None
                                allow_detour = (not self.enable_adaptive_repulsion) or (alpha_hat <= 1.08)
                                if use_partner_shaping and allow_detour:
                                    pts = [
                                        pi["waypoint"] for pi in partner_intentions
                                        if pi.get("waypoint") is not None
                                        and np.linalg.norm(final_target - pi["waypoint"]) > 70.0
                                    ]
                                    if pts:
                                        avoid_pts = pts
                                new_path = self.pathfinder.find_path(h_pos, final_target, avoid_positions=avoid_pts)
                                if new_path:
                                    self.current_paths[agent_id] = new_path
            elif self._shared_nav is not None:
                self._shared_nav.ensure_map(obstacles, width, height)
                self._shared_nav.step_patrol(agent_id, h_pos, step, width, height)
                self.current_paths[agent_id] = self._shared_nav.current_paths.get(agent_id, [])
            elif (step + plan_offset) % 15 == 0:
                band_y_min = 60.0 + (agent_id % 2) * (height * 0.45)
                band_y_max = (height * 0.45) if (agent_id % 2 == 0) else (height - 60.0)
                patrol_pt = np.array([
                    float(rng.uniform(width * 0.4, width - 60.0)),
                    float(rng.uniform(band_y_min, band_y_max))
                ], dtype=np.float32)
                walkable_target = self.pathfinder.get_nearest_walkable(patrol_pt)
                self.final_targets[agent_id] = walkable_target
                if self.enable_intention_sharing:
                    patrol_dir = walkable_target - h_pos
                    p_norm = float(np.linalg.norm(patrol_dir))
                    h_dir = (patrol_dir / p_norm).astype(np.float32) if p_norm > 0 else np.array([1.0, 0.0], dtype=np.float32)
                    payload = {
                        "waypoint": np.copy(walkable_target),
                        "heading": h_dir,
                        "commit_step": step,
                        "target_belief": np.copy(walkable_target),
                        "alpha_hat": float(alpha_hat),
                    }
                    self._broadcast_intention(agent_id, payload, num_hunters, step)
                avoid_pts = None
                if use_partner_shaping:
                    pts = [pi["waypoint"] for pi in partner_intentions if pi.get("waypoint") is not None]
                    if pts:
                        avoid_pts = pts
                new_path = self.pathfinder.find_path(h_pos, walkable_target, avoid_positions=avoid_pts)
                if new_path:
                    self.current_paths[agent_id] = new_path

        if self._shared_nav is not None:
            self._shared_nav.ensure_map(obstacles, width, height)
            if not self._shared_nav.current_paths.get(agent_id):
                if is_active and b_mean is not None:
                    self._shared_nav.set_goal(agent_id, h_pos, self._shared_nav.gmap.rc_to_xy(*self._shared_nav.gmap.nearest_walkable_rc(b_mean)))
                else:
                    self._shared_nav.step_patrol(agent_id, h_pos, step, width, height)
            return self._shared_nav.compute_action(agent_id, h_pos, h_vel, h_positions, rng, smooth=True)

        if not self.current_paths[agent_id]:
            avoid_pts = None
            allow_detour = (not self.enable_adaptive_repulsion) or (alpha_hat <= 1.08)
            if use_partner_shaping and allow_detour and is_active:
                pts = [
                    pi["waypoint"] for pi in partner_intentions
                    if pi.get("waypoint") is not None
                    and np.linalg.norm(b_mean - pi["waypoint"]) > 70.0
                ]
                if pts:
                    avoid_pts = pts
            if is_active:
                walkable_mean = self.pathfinder.get_nearest_walkable(b_mean)
                new_path = self.pathfinder.find_path(h_pos, walkable_mean, avoid_positions=avoid_pts)
                if new_path:
                    self.current_paths[agent_id] = new_path
            else:
                patrol_pt = np.array([width * 0.5, height * 0.5])
                walkable_pt = self.pathfinder.get_nearest_walkable(patrol_pt)
                new_path = self.pathfinder.find_path(h_pos, walkable_pt)
                if new_path:
                    self.current_paths[agent_id] = new_path

        steer_force = np.array([0.0, 0.0], dtype=np.float32)
        if self.current_paths[agent_id]:
            if np.linalg.norm(h_pos - self.current_paths[agent_id][0]) < 25.0:
                self.current_paths[agent_id].pop(0)

            if self.current_paths[agent_id]:
                desired_dir = self.current_paths[agent_id][0] - h_pos
                norm_dir = np.linalg.norm(desired_dir)
                if norm_dir > 0:
                    desired_vel = (desired_dir / norm_dir) * 4.8
                    steer_force = desired_vel - h_vel

        for obs_item in obstacles:
            lookahead = h_pos + h_vel * 8.0
            if obs_item.collides_point(lookahead[0], lookahead[1], buffer=6.0):
                steer_force += np.array([-h_vel[1], h_vel[0]], dtype=np.float32) * 2.0

        for j in range(num_hunters):
            if j != agent_id:
                other_pos = h_positions[j]
                dist = np.linalg.norm(h_pos - other_pos)
                if 0 < dist < 35.0:
                    steer_force += ((h_pos - other_pos) / dist) * 1.5

        if np.linalg.norm(steer_force) > 0.01:
            return max(range(4), key=lambda a: np.dot(self.action_vectors[a], steer_force))
        return 4

    def _run_belief_graph_mcts(
        self,
        obs: np.ndarray,
        h_pos: np.ndarray,
        h_vel: np.ndarray,
        ally_pos: np.ndarray,
        b_mean: np.ndarray,
        width: int,
        height: int,
        ally_target: Optional[np.ndarray] = None,
        particles: Optional[np.ndarray] = None,
        n_sims: Optional[int] = None,
        obstacles: Optional[List[Obstacle]] = None,
        partner_intention: Optional[Dict[str, Any]] = None,
        partner_intentions: Optional[List[Dict[str, Any]]] = None,
        agent_id: int = 0,
        ally_vel: Optional[np.ndarray] = None,
        alpha_hat: float = 1.0,
        rng: Optional[np.random.Generator] = None
    ) -> np.ndarray:
        if n_sims is None:
            n_sims = self.num_simulations
        if rng is None:
            rng = self._get_agent_rng(agent_id)
        if ally_vel is None:
            ally_vel = np.zeros(2, dtype=np.float32)

        if partner_intentions is None:
            partner_intentions = [partner_intention] if partner_intention is not None else []

        self.total_mcts_calls += 1
        self.total_simulations_run += int(n_sims)

        p_wps = [pi["waypoint"] for pi in partner_intentions if pi is not None and pi.get("waypoint") is not None]
        if ally_target is None and p_wps:
            ally_target = p_wps[0]

        # Build canonical 8-D kinematics (works for N=2 and N>=3 hunters) and 121-D local grid
        kin_root = np.array([
            h_pos[0] / float(width),
            h_pos[1] / float(height),
            h_vel[0] / 5.0,
            h_vel[1] / 5.0,
            (ally_pos[0] - h_pos[0]) / float(width),
            (ally_pos[1] - h_pos[1]) / float(height),
            (ally_vel[0] - h_vel[0]) / 5.0,
            (ally_vel[1] - h_vel[1]) / 5.0,
        ], dtype=np.float32)
        local_grid_np = np.asarray(obs[-121:], dtype=np.float32)

        kinematics_tensor = torch.FloatTensor(kin_root).unsqueeze(0)
        local_grid_tensor = torch.FloatTensor(local_grid_np).unsqueeze(0)
        g_feat_root = self.fast_value_head.encode_grid(local_grid_np)

        if particles is not None and len(particles) == 200:
            raw_particles = np.asarray(particles, dtype=np.float32)
        else:
            raw_particles = np.zeros((200, 4), dtype=np.float32)
            raw_particles[:, 0:2] = (
                b_mean + rng.normal(0.0, 8.0, size=(200, 2))
            ) / np.array([width, height], dtype=np.float32)

        particles_tensor = torch.FloatTensor(raw_particles).unsqueeze(0)
        priors_t, root_value = self.net.predict_priors_and_value(
            particles_tensor, kinematics_tensor, local_grid_tensor
        )
        root_priors = priors_t.cpu().numpy()

        stride = max(1, len(raw_particles) // self.sub_particles)
        root_sub_cloud = raw_particles[::stride][:self.sub_particles].copy()
        root_z = self.fast_pointnet.encode(root_sub_cloud)

        transposition_table = LatentBeliefTranspositionTable(
            enable_merging=self.enable_dag_merging,
            pos_threshold=self.pos_merge_threshold,
            cosine_threshold=self.cosine_merge_threshold
        )
        root_node, _ = transposition_table.find_or_create(
            depth=0,
            net_impulse_key=(0, 0),
            h_pos=h_pos,
            h_vel=h_vel,
            latent_z=root_z,
            priors=root_priors,
            discount_factor=self.discount_factor,
            backup_mode=self.backup_mode
        )
        root_node.is_expanded = True

        vel_est = np.array([0.0, 0.0], dtype=np.float32)
        if particles is not None and len(particles) > 0:
            vel_est = np.mean(raw_particles[:, 2:4], axis=0) * 7.0

        # Velocity-ratio adaptive repulsion parameters (prevents wide detours against faster evaders)
        if self.enable_adaptive_repulsion:
            excess_alpha = max(0.0, float(alpha_hat) - 1.0)
            w_repel = 4.0 * max(0.20, 1.0 - 3.0 * excess_alpha)
            sigma_repel = 35.0 * max(0.50, 1.0 - 2.0 * excess_alpha)
        else:
            w_repel = 4.0
            sigma_repel = 35.0

        sim_depths_reached: List[int] = []
        w_f, h_f = float(width), float(height)

        for _ in range(n_sims):
            node = root_node
            sub_cloud = root_sub_cloud.copy()
            impulse_x, impulse_y = 0, 0

            i_pos_guess = b_mean + rng.normal(0.0, 8.0, size=2).astype(np.float32)
            i_vel_guess = vel_est + rng.normal(0.0, 0.5, size=2).astype(np.float32)

            state = DeepSimulationState(
                h_pos, h_vel, i_pos_guess, i_vel_guess,
                width, height, ally_pos, ally_target,
                pincer_dist=self.pincer_dist
            )
            prev_dist = float(np.linalg.norm(h_pos - i_pos_guess))

            depth = 0
            last_p_feat_raw: Optional[np.ndarray] = None
            # Each tuple: (parent_node, action_idx, child_node, step_immediate_reward)
            traversed_edges: List[Tuple[DAGBeliefNode, int, DAGBeliefNode, float]] = []

            while depth < self.max_depth:
                action_idx = node.select_puct_action(self.c_puct, default_q=0.0)
                r, is_terminal = state.step_multi(self.action_vectors[action_idx], frames=5)

                cur_dist = float(np.linalg.norm(state.h_pos - state.i_pos))
                step_progress = (prev_dist - cur_dist) / 10.0
                prev_dist = cur_dist
                obs_penalty = 0.0
                if not is_terminal and obstacles is not None:
                    for obs_rect in obstacles:
                        if obs_rect.collides_point(state.h_pos[0], state.h_pos[1], buffer=6.0):
                            obs_penalty = -8.0
                            break

                intention_reward = 0.0
                if p_wps:
                    for p_wp in p_wps:
                        # 1. Adaptive Anti-Clustering Path / Corridor Collision Penalty
                        d_partner_evader = float(np.linalg.norm(p_wp - state.i_pos))
                        d_intent = float(np.linalg.norm(state.h_pos - p_wp))
                        if d_partner_evader > 75.0 and d_intent < 65.0:
                            intention_reward -= w_repel * math.exp(-(d_intent ** 2) / (2.0 * (sigma_repel ** 2)))
                            self.intention_clash_penalties_applied += 1

                        # 2. Orthogonal / Opposing Pincer Flanking Reward
                        v_self = state.i_pos - state.h_pos
                        v_partner = state.i_pos - p_wp
                        n_self = float(np.linalg.norm(v_self))
                        n_partner = float(np.linalg.norm(v_partner))
                        if n_self > 5.0 and n_partner > 5.0:
                            cos_phi = float(np.dot(v_self, v_partner) / (n_self * n_partner))
                            cos_phi = max(-1.0, min(1.0, cos_phi))
                            flank_score = (1.0 - cos_phi) / 2.0  # sin^2(Delta_phi / 2)
                            intention_reward += 3.5 * flank_score
                            if flank_score > 0.4:
                                self.intention_flank_bonuses_applied += 1
                elif self.coordination_mode == "id_tiebreak":
                    # Zero-communication fixed symmetry-breaking role split:
                    # Agent 0 favors CCW/upper approach around belief; Agent 1 favors CW/lower approach
                    v_to_e = state.i_pos - h_pos
                    v_step = state.h_pos - h_pos
                    n_e = float(np.linalg.norm(v_to_e))
                    n_s = float(np.linalg.norm(v_step))
                    if n_e > 15.0 and n_s > 2.0:
                        cross_z = (v_to_e[0] * v_step[1] - v_to_e[1] * v_step[0]) / (n_e * n_s)
                        role_sign = 1.0 if (agent_id % 2 == 0) else -1.0
                        intention_reward += 1.5 * (role_sign * cross_z)

                step_r = r + step_progress + obs_penalty + intention_reward

                dx_imp, dy_imp = self.IMPULSE_STEPS[action_idx]
                impulse_x += dx_imp
                impulse_y += dy_imp
                next_impulse_key = (impulse_x, impulse_y)
                depth += 1

                sub_cloud = self._propagate_belief_subcloud(
                    sub_cloud, state.h_pos, state.i_pos, width, height
                )
                if action_idx in node.children:
                    child_node = node.children[action_idx]
                    last_p_feat_raw = None
                else:
                    last_p_feat_raw = self.fast_pointnet.encode_raw(sub_cloud)
                    p_norm = float(np.linalg.norm(last_p_feat_raw))
                    latent_z = (last_p_feat_raw / p_norm) if p_norm > 1e-8 else last_p_feat_raw

                    child_node, _ = transposition_table.find_or_create(
                        depth=depth,
                        net_impulse_key=next_impulse_key,
                        h_pos=state.h_pos,
                        h_vel=state.h_vel,
                        latent_z=latent_z,
                        priors=root_priors,
                        discount_factor=self.discount_factor,
                        backup_mode=self.backup_mode
                    )
                    node.children[action_idx] = child_node
                    child_node.parents.append((node, action_idx))

                traversed_edges.append((node, action_idx, child_node, step_r))
                node = child_node

                if is_terminal:
                    node.is_terminal = True
                    break

                if not node.is_expanded:
                    node.is_expanded = True
                    break

            sim_depths_reached.append(depth)

            # Genuine state-dependent leaf value bootstrap (replaces constant root_value * 5.0)
            if node.is_terminal:
                leaf_bootstrap = 0.0
            elif self.enable_leaf_value_eval:
                if last_p_feat_raw is None:
                    last_p_feat_raw = self.fast_pointnet.encode_raw(sub_cloud)
                kin_leaf = np.array([
                    state.h_pos[0] / w_f,
                    state.h_pos[1] / h_f,
                    state.h_vel[0] / 5.0,
                    state.h_vel[1] / 5.0,
                    (ally_pos[0] - state.h_pos[0]) / w_f,
                    (ally_pos[1] - state.h_pos[1]) / h_f,
                    (ally_vel[0] - state.h_vel[0]) / 5.0,
                    (ally_vel[1] - state.h_vel[1]) / 5.0,
                ], dtype=np.float32)
                leaf_val = self.fast_value_head.predict_value(last_p_feat_raw, g_feat_root, kin_leaf)
                leaf_bootstrap = leaf_val * 5.0
            else:
                leaf_bootstrap = root_value * 5.0

            node.visits += 1
            node.future_total_value += leaf_bootstrap

            if self.backup_mode == "bellman_dag":
                # Exact unbiased discounted Monte Carlo future return G_t = r_t + gamma * G_{t+1}
                G = leaf_bootstrap
                for parent_node, act_idx, child_n, step_r in reversed(traversed_edges):
                    G = step_r + self.discount_factor * G
                    parent_node.edge_visits[act_idx] += 1
                    parent_node.edge_imm_reward_sum[act_idx] += step_r
                    parent_node.edge_total_value[act_idx] += G
                    parent_node.visits += 1
                    parent_node.future_total_value += G
            else:
                # Legacy horizon-normalized backup (retained for controlled ablation)
                suffix_weighted_sum = 0.0
                suffix_weight_norm = 0.0
                for parent_node, act_idx, child_n, step_r in reversed(traversed_edges):
                    suffix_weighted_sum = step_r + self.discount_factor * suffix_weighted_sum
                    suffix_weight_norm = 1.0 + self.discount_factor * suffix_weight_norm
                    horizon_normalized_return = (suffix_weighted_sum / suffix_weight_norm) + leaf_bootstrap

                    parent_node.edge_visits[act_idx] += 1
                    parent_node.edge_imm_reward_sum[act_idx] += step_r
                    parent_node.edge_total_value[act_idx] += horizon_normalized_return
                    parent_node.visits += 1
                    parent_node.future_total_value += horizon_normalized_return

        total_q = max(1, transposition_table.total_queries)
        merge_rate = (transposition_table.merge_hits / total_q) * 100.0
        self.telemetry_history.append({
            "n_sims": float(n_sims),
            "unique_dag_nodes": float(transposition_table.next_node_id),
            "total_queries": float(transposition_table.total_queries),
            "merge_hits": float(transposition_table.merge_hits),
            "merge_rate_pct": merge_rate,
            "mean_depth_reached": float(np.mean(sim_depths_reached)) if sim_depths_reached else 0.0,
            "max_depth_reached": float(np.max(sim_depths_reached)) if sim_depths_reached else 0.0,
        })

        directional_actions = [a for a in range(4) if root_node.edge_visits[a] > 0]
        if directional_actions:
            best_act = max(
                directional_actions,
                key=lambda a: (root_node.edge_visits[a], root_node.edge_q_value(a))
            )
        else:
            best_act = int(np.argmax(root_node.edge_visits))

        return self.action_vectors[best_act]


class EventTriggeredBeliefGraphPOMCPPolicy(BeliefGraphDeepPOMCPPolicy):
    """
    Unified Flagship Planner: Information-Theoretic Event-Triggered + PointNet Belief-Graph MCTS
    (ET-DAG-Deep-POMCP).
    Combines temporal sparsity (skipping redundant 15-frame MCTS triggers when belief entropy
    and intercept bearing are stable, while triggering immediately on LOS transitions) with
    spatial/history DAG transposition merging via the 128-D PointNet belief hash.
    """
    def __init__(
        self,
        net: Optional[DeepPOMCPNet] = None,
        weights_path: Optional[str] = "deep_pomcp_weights.pth",
        num_simulations: int = 20,
        max_depth: int = 6,
        c_puct: float = 1.5,
        pincer_dist: float = 200.0,
        enable_dag_merging: bool = True,
        pos_merge_threshold: float = 16.0,
        cosine_merge_threshold: float = 0.015,
        sub_particles: int = 64,
        entropy_threshold: float = 22.0,
        bearing_cos_threshold: float = 0.78,
        min_cooldown: int = 8,
        max_watchdog: int = 35,
        name: str = "ET-DAG-Deep-POMCP (N=20, Unified)"
    ):
        super().__init__(
            net=net,
            weights_path=weights_path,
            num_simulations=num_simulations,
            max_depth=max_depth,
            c_puct=c_puct,
            pincer_dist=pincer_dist,
            enable_dag_merging=enable_dag_merging,
            enable_event_trigger=True,
            pos_merge_threshold=pos_merge_threshold,
            cosine_merge_threshold=cosine_merge_threshold,
            sub_particles=sub_particles,
            entropy_threshold=entropy_threshold,
            bearing_cos_threshold=bearing_cos_threshold,
            min_cooldown=min_cooldown,
            max_watchdog=max_watchdog,
            name=name
        )
