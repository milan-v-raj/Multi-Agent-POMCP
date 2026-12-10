"""
Cooperative Voronoi-Partition Pursuit Baseline (Zhou et al., IEEE TRO 2016).

Implements obstacle-aware area-minimization Voronoi pursuit in continuous 2D/MuJoCo arenas:
  - Computes the Voronoi partition among all pursuers and the estimated evader position `b_mean`.
  - Drives each pursuer toward the centroid of its shared Voronoi boundary with the evader
    (minimizing the evader's reachable Voronoi territory while naturally spreading pursuers
    across distinct approach sectors without requiring explicit intention communication).
  - Strictly zero ground-truth leakage: uses only observable local/shared belief `b_mean`
    and teammate poses.
"""

from typing import Dict, Any, List, Optional
import numpy as np

from .base_policy import BasePursuerPolicy
from .shared_navigator import SharedUnicycleNavigator
from .geodesic_belief_graph_pomcp import BayesianShadowBeliefFilter
from ..scenarios import Obstacle


class VoronoiPursuitPolicy(BasePursuerPolicy):
    """
    Obstacle-aware Cooperative Voronoi-Partition Pursuit baseline (Zhou et al., 2016).
    """

    def __init__(
        self,
        replan_interval: int = 10,
        grid_res: float = 20.0,
        capture_switch_dist: float = 70.0,
        enable_shadow_pf: bool = False,
        geodesic_metric: bool = False,
        name: str = "Voronoi Pursuit (Zhou et al., 2016)"
    ):
        super().__init__(name)
        self.replan_interval = replan_interval
        self.grid_res = grid_res
        self.capture_switch_dist = capture_switch_dist
        self.enable_shadow_pf = enable_shadow_pf
        self.geodesic_metric = geodesic_metric
        self._shadow_pfs: Dict[int, BayesianShadowBeliefFilter] = {}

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

    def _get_agent_rng(self, agent_id: int) -> np.random.Generator:
        if agent_id not in self._agent_rngs:
            self._agent_rngs[agent_id] = np.random.default_rng(self._base_seed + 1301 * (agent_id + 1))
        return self._agent_rngs[agent_id]

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self._base_seed = int(seed)
        self._agent_rngs.clear()
        self._shadow_pfs.clear()
        self.nav.reset()

    def _compute_voronoi_target(
        self,
        agent_id: int,
        hunter_positions: np.ndarray,
        b_mean: np.ndarray
    ) -> np.ndarray:
        """
        Computes the Zhou et al. (2016) area-minimization Voronoi pursuit waypoint
        over walkable arena space (using identical SharedUnicycleNavigator map).
        """
        gmap = self.nav.gmap
        h_self = hunter_positions[agent_id]
        if float(np.linalg.norm(h_self - b_mean)) <= self.capture_switch_dist:
            return gmap.rc_to_xy(*gmap.nearest_walkable_rc(b_mean))

        pts = gmap.walkable_xy  # (K, 2)
        if self.geodesic_metric:
            rr, cc = gmap.walkable_rc[:, 0], gmap.walkable_rc[:, 1]
            d_evader = gmap.distance_field(b_mean)[rr, cc]
            d_hunters = np.stack([
                gmap.distance_field(hp)[rr, cc] for hp in hunter_positions
            ], axis=0)
        else:
            d_evader = np.linalg.norm(pts - b_mean[None, :], axis=1)
            d_hunters = np.stack([
                np.linalg.norm(pts - hp[None, :], axis=1) for hp in hunter_positions
            ], axis=0)

        nearest_hunter = np.argmin(d_hunters, axis=0)
        d_nearest_h = np.min(d_hunters, axis=0)

        on_shared_bisector = (
            (nearest_hunter == agent_id)
            & (np.abs(d_hunters[agent_id] - d_evader) <= self.grid_res * 1.25)
        )

        if np.any(on_shared_bisector):
            boundary_pts = pts[on_shared_bisector]
            weights = 1.0 / (d_evader[on_shared_bisector] + 25.0)
            centroid = np.sum(boundary_pts * weights[:, None], axis=0) / float(np.sum(weights))
            target = 0.80 * centroid + 0.20 * b_mean
            return gmap.rc_to_xy(*gmap.nearest_walkable_rc(target))

        evader_cell = d_evader <= d_nearest_h
        if np.any(evader_cell):
            cell_pts = pts[evader_cell]
            other_ids = [j for j in range(len(hunter_positions)) if j != agent_id]
            if other_ids:
                d_others = np.min(d_hunters[other_ids][:, evader_cell], axis=0)
                score = d_others - 0.85 * d_hunters[agent_id][evader_cell] - 0.5 * d_evader[evader_cell]
                best_pt = cell_pts[int(np.argmax(score))]
                return gmap.rc_to_xy(*gmap.nearest_walkable_rc(best_pt))

        return gmap.rc_to_xy(*gmap.nearest_walkable_rc(b_mean))

    def get_action(
        self,
        obs: np.ndarray,
        info: Dict[str, Any],
        agent_id: int,
        obstacles: List[Obstacle],
        width: int,
        height: int
    ) -> int:
        self.nav.ensure_map(obstacles, width, height)

        h_positions = info["hunter_positions"]
        h_velocities = info["hunter_velocities"]
        h_pos = h_positions[agent_id]
        h_vel = h_velocities[agent_id]
        step = int(info.get("current_step", 0))
        rng = self._get_agent_rng(agent_id)

        agent_beliefs = info.get("agent_beliefs", None)
        if agent_beliefs is not None and agent_id < len(agent_beliefs):
            ab = agent_beliefs[agent_id]
            raw_b_mean = ab.get("belief_mean", None)
            can_see = bool(ab.get("can_see", False))
            raw_active = bool(ab.get("is_belief_active", False)) and (raw_b_mean is not None)
        else:
            raw_b_mean = info.get("belief_mean", None)
            can_see = bool(info.get("can_see_global", False))
            raw_active = bool(info.get("is_belief_active", False)) and (raw_b_mean is not None)

        if info.get("comm_mode", "belief_only") in ("belief_only", "belief_plus_intention"):
            can_see_eff = bool(info.get("can_see_global", can_see))
        else:
            can_see_eff = can_see

        if self.enable_shadow_pf:
            if agent_id not in self._shadow_pfs:
                self._shadow_pfs[agent_id] = BayesianShadowBeliefFilter(num_particles=200)
            spf = self._shadow_pfs[agent_id]
            spf.update(can_see_eff, raw_b_mean, h_positions, self.nav.gmap, step, rng, sensor_range_px=info.get("sensor_range_px", None))
            is_active = spf.is_initialized
            b_mean = spf.get_mean_and_spread()[0] if is_active else None
        else:
            is_active = raw_active
            b_mean = raw_b_mean

        if is_active and b_mean is not None:
            plan_offset = (agent_id * 5) % self.replan_interval
            if (step + plan_offset) % self.replan_interval == 0 or not self.nav.current_paths.get(agent_id):
                target = self._compute_voronoi_target(agent_id, h_positions, b_mean)
                self.nav.set_goal(agent_id, h_pos, target)
        else:
            self.nav.step_patrol(agent_id, h_pos, step, width, height)

        return self.nav.compute_action(agent_id, h_pos, h_vel, h_positions, rng, smooth=True)
