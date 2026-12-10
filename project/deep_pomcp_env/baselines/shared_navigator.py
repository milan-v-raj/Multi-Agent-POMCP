"""
Shared Low-Level Non-Holonomic Unicycle Navigation & Pre-Sighting Patrol Substrate.

Ensures 100% controlled experimental parity across ALL planners (Reactive A*,
Voronoi Pursuit, POMCPOW, Deep-POMCP, ET-DAG, and GS-DAG-POMCP):
  - Identical 15 px chassis-cleared GeodesicMapCache
  - Identical multi-sector search patrol prior to first target detection
  - Identical proprioceptive wall-corner stall recovery
  - Identical LOS string-pulled discrete 5-action unicycle controller

This isolates high-level belief tracking and multi-agent coordination cleanly
from low-level controller or patrol confounds.
"""

from collections import deque
from typing import Dict, List, Optional, Tuple
import numpy as np

from .geodesic_belief_graph_pomcp import GeodesicMapCache
from ..scenarios import Obstacle


class SharedUnicycleNavigator:
    """Identical low-level navigation substrate shared across all benchmark planners."""

    ACTION_VECTORS = [
        np.array([0.0, -0.5], dtype=np.float32),
        np.array([0.0,  0.5], dtype=np.float32),
        np.array([-0.5, 0.0], dtype=np.float32),
        np.array([0.5,  0.0], dtype=np.float32),
        np.array([0.0,  0.0], dtype=np.float32),
    ]

    def __init__(self, hysteresis_margin: float = 0.28):
        self.hysteresis_margin = hysteresis_margin
        self.gmap: Optional[GeodesicMapCache] = None
        self.current_paths: Dict[int, List[np.ndarray]] = {}
        self.final_targets: Dict[int, np.ndarray] = {}
        self._last_action: Dict[int, int] = {}
        self._pos_history: Dict[int, deque] = {}
        self._unstick_timer: Dict[int, int] = {}
        self._unstick_dir: Dict[int, np.ndarray] = {}
        self._patrol_waypoints: Dict[int, List[np.ndarray]] = {}
        self._patrol_idx: Dict[int, int] = {}

    def reset(self):
        self.current_paths.clear()
        self.final_targets.clear()
        self._last_action.clear()
        self._pos_history.clear()
        self._unstick_timer.clear()
        self._unstick_dir.clear()
        self._patrol_waypoints.clear()
        self._patrol_idx.clear()

    def ensure_map(self, obstacles: List[Obstacle], width: int, height: int) -> GeodesicMapCache:
        if self.gmap is None or self.gmap.obstacles != obstacles:
            self.gmap = GeodesicMapCache(obstacles, width, height, grid_size=20)
        return self.gmap

    def set_goal(self, agent_id: int, h_pos: np.ndarray, goal_xy: np.ndarray, d_goal: Optional[np.ndarray] = None):
        gmap = self.gmap
        assert gmap is not None
        self.final_targets[agent_id] = goal_xy.copy()
        path = gmap.extract_path(h_pos, goal_xy, d_goal=d_goal)
        if path:
            self.current_paths[agent_id] = path

    def step_patrol(self, agent_id: int, h_pos: np.ndarray, step: int, width: int, height: int):
        """Deterministic multi-sector arena search prior to first evader sighting."""
        gmap = self.gmap
        assert gmap is not None
        if agent_id not in self._patrol_waypoints:
            if agent_id % 2 == 0:
                raw_wps = [
                    np.array([width * 0.85, height * 0.16], dtype=np.float32),
                    np.array([width * 0.85, height * 0.84], dtype=np.float32),
                    np.array([width * 0.50, height * 0.16], dtype=np.float32),
                    np.array([width * 0.50, height * 0.84], dtype=np.float32),
                ]
            else:
                raw_wps = [
                    np.array([width * 0.85, height * 0.84], dtype=np.float32),
                    np.array([width * 0.85, height * 0.16], dtype=np.float32),
                    np.array([width * 0.50, height * 0.84], dtype=np.float32),
                    np.array([width * 0.50, height * 0.16], dtype=np.float32),
                ]
            self._patrol_waypoints[agent_id] = [
                gmap.rc_to_xy(*gmap.nearest_walkable_rc(wp)) for wp in raw_wps
            ]
            self._patrol_idx[agent_id] = 0

        wps = self._patrol_waypoints[agent_id]
        cur_wp = wps[self._patrol_idx[agent_id] % len(wps)]
        if float(np.linalg.norm(h_pos - cur_wp)) < 45.0:
            self._patrol_idx[agent_id] = (self._patrol_idx[agent_id] + 1) % len(wps)
            cur_wp = wps[self._patrol_idx[agent_id]]
            self.current_paths[agent_id] = []

        if not self.current_paths.get(agent_id) or (step + agent_id * 5) % 30 == 0:
            self.set_goal(agent_id, h_pos, cur_wp)

    def compute_action(
        self,
        agent_id: int,
        h_pos: np.ndarray,
        h_vel: np.ndarray,
        h_positions: np.ndarray,
        rng: np.random.Generator,
        smooth: bool = True
    ) -> int:
        gmap = self.gmap
        assert gmap is not None
        num_hunters = len(h_positions)

        if agent_id not in self.current_paths:
            self.current_paths[agent_id] = []

        # Proprioceptive stall / wall-corner recovery
        hist = self._pos_history.setdefault(agent_id, deque(maxlen=10))
        hist.append(h_pos.copy())
        if len(hist) == 10 and float(np.linalg.norm(hist[-1] - hist[0])) < 5.5 and self._unstick_timer.get(agent_id, 0) <= 0:
            r0, c0 = gmap.nearest_walkable_rc(h_pos)
            best_c = gmap.rc_to_xy(r0, c0)
            best_clr = -1.0
            for nr, nc, _ in gmap.neighbors[r0 * gmap.cols + c0]:
                c_xy = gmap.rc_to_xy(nr, nc)
                sc = float(gmap.clearance[nr, nc]) * 2.0
                if self.current_paths[agent_id]:
                    sc -= float(np.linalg.norm(c_xy - self.current_paths[agent_id][0])) / 200.0
                if sc > best_clr:
                    best_clr = sc
                    best_c = c_xy
            uvec = best_c - h_pos
            un = float(np.linalg.norm(uvec))
            if un > 1e-3:
                self._unstick_dir[agent_id] = (uvec / un).astype(np.float32)
            else:
                self._unstick_dir[agent_id] = np.array(
                    [float(rng.choice([-1.0, 1.0])), float(rng.choice([-1.0, 1.0]))], dtype=np.float32
                )
            self._unstick_timer[agent_id] = 7
            if agent_id in self.final_targets:
                rp = gmap.extract_path(h_pos, self.final_targets[agent_id])
                if rp:
                    self.current_paths[agent_id] = rp

        if self._unstick_timer.get(agent_id, 0) > 0:
            self._unstick_timer[agent_id] -= 1
            ud = self._unstick_dir[agent_id]
            best_a = max(range(4), key=lambda a: float(np.dot(self.ACTION_VECTORS[a], ud)))
            self._last_action[agent_id] = best_a
            return best_a

        path = self.current_paths[agent_id]
        while path and float(np.linalg.norm(h_pos - path[0])) < 24.0:
            path.pop(0)

        if path:
            aim_pt = gmap.string_pull_waypoint(h_pos, path, max_lookahead_px=150.0) if smooth else path[0]
            desired_dir = aim_pt - h_pos
            dn = float(np.linalg.norm(desired_dir))
            unit_dir = (desired_dir / dn) if dn > 1e-4 else np.array([0.0, 0.0], dtype=np.float32)
        else:
            unit_dir = np.array([0.0, 0.0], dtype=np.float32)

        steer = unit_dir * 4.8 - (h_vel * (0.20 if smooth else 1.0))

        if float(np.linalg.norm(h_vel)) > 0.5:
            look = h_pos + h_vel * 5.0
            if not gmap.is_pos_free(float(look[0]), float(look[1]), buffer=13.0):
                if path:
                    steer = (path[0] - h_pos) * 2.5

        for j in range(num_hunters):
            if j != agent_id:
                diff = h_pos - h_positions[j]
                d_h = float(np.linalg.norm(diff))
                if 0.0 < d_h < 34.0:
                    steer += (diff / d_h) * 1.8

        s_norm = float(np.linalg.norm(steer))
        if s_norm < 1e-3:
            return 4

        steer_unit = steer / s_norm
        prev_act = self._last_action.get(agent_id, -1)

        best_a = 0
        best_sc = -1e9
        for a in range(4):
            au = self.ACTION_VECTORS[a] * 2.0
            sc = float(np.dot(au, steer_unit))
            if smooth and a == prev_act:
                fwd_probe = h_pos + au * 26.0
                if gmap.is_pos_free(float(fwd_probe[0]), float(fwd_probe[1]), buffer=14.0):
                    sc += self.hysteresis_margin
            if sc > best_sc:
                best_sc = sc
                best_a = a

        self._last_action[agent_id] = best_a
        return best_a
