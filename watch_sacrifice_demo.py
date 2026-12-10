"""
Interactive Pygame Visualizer for Emergent Role Specialization:
  1. 1-Switch Barricade Cooperative Sacrifice (Operator vs. Breacher)
  2. K=3 Ambiguous Causal Switch Discovery (Active Bayesian Intervention)

Supports TRUE Fog-of-War Autonomous Switch Discovery (default ON, toggle via [F]):
  - Hunters start WITHOUT knowing where any pressure switch is located!
  - They sweep unexplored regions using their 190 px LOS sensor cones until spotting
    switch plate(s), then autonomously assign Operator (Switch) vs. Breacher roles.

Usage:
  # Default: Watch Fog-of-War Switch Discovery + Cooperative Sacrifice (Deep Mac-POMCP Frozen NN)
  python watch_sacrifice_demo.py

  # Watch K=3 Causal Switch Discovery (must explore room AND test/prune dud switches!)
  python watch_sacrifice_demo.py --scenario causal

  # Disable Fog-of-War (switches visible on map from step 0)
  python watch_sacrifice_demo.py --known-switch

Interactive Controls:
  F     : Toggle Fog-of-War (Hidden Switch Discovery vs. Known Map Switch)
  P     : Cycle Pursuer Policy (e.g. Deep Mac-POMCP <-> Mac-POMCP <-> Greedy A*)
  S     : Toggle Scenario (1-Switch Sacrifice <-> K=3 Causal Switch)
  R     : Restart current seed
  N     : Next seed (+15)
  SPACE : Pause / Resume
  [ / ] : Decrease / Increase playback speed (0.5x - 4x)
  Q/ESC : Quit
"""

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pygame

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(ROOT_DIR, "project")
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from deep_pomcp_env.evaders import StrategicAdversarialEvader
from deep_pomcp_env.pathfinder import Pathfinder
from deep_pomcp_env.scenarios import Obstacle
from switch_door_pomdp.env import make_switch_door_pomdp_env
from switch_door_pomdp.generative_model import SwitchDoorGenerativeState
from switch_door_pomdp.policies import (
    GreedyAStarPolicy,
    PrimitivePOMCPPolicy,
    MacroPOMCPPolicy,
    DeepMacPOMCPPolicy,
    OPTION_SWITCH,
)
from causal_switch_pomdp.env import make_causal_switch_env
from causal_switch_pomdp.generative_model import CausalGenerativeState
from causal_switch_pomdp.policies import (
    RandomSwitchHeuristicPolicy,
    CausalMacPOMCPPolicy,
    DeepCausalMacPOMCPPolicy,
)

ARENA_W = 800
ARENA_H = 600
TOP_BAR_H = 72
SIDEBAR_W = 280
WIN_W = ARENA_W + SIDEBAR_W
WIN_H = TOP_BAR_H + ARENA_H

VISION_RADIUS = 90.0
FOG_CELL = 40
FOG_COLS = ARENA_W // FOG_CELL
FOG_ROWS = ARENA_H // FOG_CELL


def install_fast_pathfinder_cache() -> None:
    """Cache grid walkability, shortest paths, and fast raycast math for smooth 45 FPS playback."""
    if getattr(Pathfinder, "_fast_patched", False):
        return

    orig_init = Pathfinder.__init__
    orig_find = Pathfinder.find_path

    def obs_sig(obstacles: List[Obstacle]) -> Tuple[Tuple[float, float, float, float], ...]:
        return tuple((o.x, o.y, o.width, o.height) for o in obstacles)

    def fast_update(self, obstacles: List[Obstacle]) -> None:
        sig = obs_sig(obstacles)
        if getattr(self, "_obs_sig", None) == sig:
            self.obstacles = obstacles
            return
        self.obstacles = obstacles
        self._obs_sig = sig
        self._walk_cache: Dict[float, List[List[bool]]] = {}
        self._path_cache: Dict[Tuple[Tuple[int, int], Tuple[int, int]], List[np.ndarray]] = {}

    def fast_init(self, obstacles: List[Obstacle], width: int = 800, height: int = 600, grid_size: int = 20):
        orig_init(self, obstacles, width, height, grid_size)
        self._obs_sig = None
        fast_update(self, obstacles)

    def fast_is_walkable(self, grid_pos: Tuple[int, int], buffer: float = 6.0) -> bool:
        c, r = grid_pos
        if c < 0 or c >= self.cols or r < 0 or r >= self.rows:
            return False
        grid = self._walk_cache.get(buffer)
        if grid is None:
            gs = self.grid_size
            b_i = int(buffer)
            b2 = int(buffer * 2)
            rects = [
                (int(o.x), int(o.y), int(o.x) + int(o.width), int(o.y) + int(o.height))
                for o in self.obstacles
            ]
            grid = [[True] * self.rows for _ in range(self.cols)]
            for cc in range(self.cols):
                cx = cc * gs - b_i
                cx2 = cx + gs + b2
                col = grid[cc]
                for rr in range(self.rows):
                    cy = rr * gs - b_i
                    cy2 = cy + gs + b2
                    for rx0, ry0, rx1, ry1 in rects:
                        if cx < rx1 and cx2 > rx0 and cy < ry1 and cy2 > ry0:
                            col[rr] = False
                            break
            self._walk_cache[buffer] = grid
        return grid[c][r]

    def fast_find_path(
        self,
        start_pos: np.ndarray,
        end_pos: np.ndarray,
        avoid_positions: Optional[List[np.ndarray]] = None,
        avoid_radius: float = 45.0,
    ) -> List[np.ndarray]:
        if avoid_positions:
            return orig_find(self, start_pos, end_pos, avoid_positions=avoid_positions, avoid_radius=avoid_radius)
        key = (self.get_grid_pos(start_pos), self.get_grid_pos(end_pos))
        cached = self._path_cache.get(key)
        if cached is not None:
            return [np.copy(p) for p in cached]
        res = orig_find(self, start_pos, end_pos)
        if len(self._path_cache) < 4000:
            self._path_cache[key] = [np.copy(p) for p in res] if res else []
        return res

    Pathfinder.__init__ = fast_init
    Pathfinder.update_obstacles = fast_update
    Pathfinder.is_walkable = fast_is_walkable
    Pathfinder.find_path = fast_find_path

    _rays = [(math.cos(2.0 * math.pi * k / 12.0), math.sin(2.0 * math.pi * k / 12.0)) for k in range(12)]

    def fast_flee_np(self) -> np.ndarray:
        ex, ey = float(self.e_pos[0]), float(self.e_pos[1])
        hx0, hy0 = float(self.h_pos[0][0]), float(self.h_pos[0][1])
        hx1, hy1 = float(self.h_pos[1][0]), float(self.h_pos[1][1])
        obs = self.get_active_obstacles()
        w_lim, h_lim = self.width - 20.0, self.height - 20.0
        best_score = -1e9
        bx, by = 1.0, 0.0
        for dx, dy in _rays:
            tx, ty = ex + dx * 40.0, ey + dy * 40.0
            if not (20.0 < tx < w_lim and 20.0 < ty < h_lim):
                continue
            blocked = False
            for o in obs:
                if (o.x - 10.0) <= tx <= (o.x + o.width + 10.0) and (o.y - 10.0) <= ty <= (o.y + o.height + 10.0):
                    blocked = True
                    break
            if blocked:
                continue
            d0 = math.hypot(tx - hx0, ty - hy0)
            d1 = math.hypot(tx - hx1, ty - hy1)
            sc = d0 if d0 < d1 else d1
            if sc > best_score:
                best_score = sc
                bx, by = dx, dy
        return np.array([bx * 0.40, by * 0.40], dtype=np.float32)

    SwitchDoorGenerativeState._sim_evader_flee = fast_flee_np
    CausalGenerativeState._sim_evader_flee = fast_flee_np
    Pathfinder._fast_patched = True


def has_los_to_point(p1: np.ndarray, p2: np.ndarray, obstacles: List[Obstacle]) -> bool:
    """Return True if unobstructed straight-line sensor ray connects p1 and p2."""
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    for o in obstacles:
        if o.collides_line(x1, y1, x2, y2):
            return False
    return True


def force_to_discrete_action(fx: float, fy: float) -> int:
    if abs(fx) < 0.08 and abs(fy) < 0.08:
        return 4
    if abs(fx) > abs(fy):
        return 3 if fx > 0 else 2
    return 1 if fy > 0 else 0


class FogSwitchTracker:
    """
    Maintains genuine Fog-of-War visibility & frontier exploration for switch discovery:
      - Hunters start with zero knowledge of switch coordinates when hidden_switch=True.
      - Any switch entering within VISION_RADIUS (190 px) with clear LOS is permanently discovered.
      - While no unpruned switch is known yet, cooperative frontier search sweeps unexplored
        left-chamber zones cleanly without ever peeking at ground-truth switch locations.
    """

    def __init__(self, hidden_switch: bool):
        self.hidden_switch = hidden_switch
        self.explored: List[List[bool]] = [[False] * FOG_ROWS for _ in range(FOG_COLS)]
        self.discovered_indices: List[int] = []  # Original env switch indices discovered so far
        self.pruned_orig: Set[int] = set()
        self.confirmed_orig: Optional[int] = None
        self.frontier_targets: Dict[int, Optional[np.ndarray]] = {0: None, 1: None}
        self.frontier_paths: Dict[int, List[np.ndarray]] = {0: [], 1: []}
        self.pathfinder: Optional[Pathfinder] = None
        self.is_exploring: Dict[int, bool] = {0: False, 1: False}

    def reset(self, scenario: str, info: Dict[str, Any], hidden_switch: bool) -> None:
        self.hidden_switch = hidden_switch
        self.explored = [[False] * FOG_ROWS for _ in range(FOG_COLS)]
        self.pruned_orig.clear()
        self.confirmed_orig = None
        self.frontier_targets = {0: None, 1: None}
        self.frontier_paths = {0: [], 1: []}
        self.is_exploring = {0: False, 1: False}
        self.pathfinder = None

        if not hidden_switch:
            n_sw = int(info.get("num_switches", 1)) if scenario == "causal" else 1
            self.discovered_indices = list(range(n_sw))
        else:
            self.discovered_indices = []

    def update_sensors(self, scenario: str, env, info: Dict[str, Any]) -> bool:
        """Update explored fog cells and return True if a new switch was just discovered."""
        # Mark cells visible inside each hunter's LOS sensor disk (for visualization + exploration)
        vis_r = VISION_RADIUS
        for i in range(env.num_hunters):
            hp = env.hunter_pos[i]
            hx, hy = float(hp[0]), float(hp[1])
            c0 = max(0, int((hx - vis_r) // FOG_CELL))
            c1 = min(FOG_COLS - 1, int((hx + vis_r) // FOG_CELL))
            r0 = max(0, int((hy - vis_r) // FOG_CELL))
            r1 = min(FOG_ROWS - 1, int((hy + vis_r) // FOG_CELL))
            for cc in range(c0, c1 + 1):
                cx = cc * FOG_CELL + FOG_CELL * 0.5
                for rr in range(r0, r1 + 1):
                    if self.explored[cc][rr]:
                        continue
                    cy = rr * FOG_CELL + FOG_CELL * 0.5
                    if math.hypot(cx - hx, cy - hy) <= vis_r:
                        if has_los_to_point(hp, np.array([cx, cy], dtype=np.float32), env.static_obstacles):
                            self.explored[cc][rr] = True

        # Check switch discovery via hunter LOS cone
        if scenario == "causal":
            sw_list = list(info.get("switch_positions", []))
        else:
            sw_pos = info.get("switch_pos", None)
            sw_list = [sw_pos] if sw_pos is not None else []

        newly_found = False
        for k, spos in enumerate(sw_list):
            if k in self.discovered_indices:
                continue
            for i in range(env.num_hunters):
                hp = env.hunter_pos[i]
                if float(np.linalg.norm(hp - spos)) <= vis_r:
                    if has_los_to_point(hp, spos, env.static_obstacles):
                        self.discovered_indices.append(k)
                        newly_found = True
                        break
        return newly_found

    def unpruned_discovered(self) -> List[int]:
        return [k for k in self.discovered_indices if k not in self.pruned_orig]

    def should_explore(self, active_policy) -> bool:
        """True if hidden_switch is active and no unpruned discovered switch exists yet."""
        if not self.hidden_switch:
            return False
        if not hasattr(active_policy, "plan"):
            return False
        if self.confirmed_orig is not None:
            return False
        return len(self.unpruned_discovered()) == 0

    def sync_causal_outcomes(self, active_policy, info: Dict[str, Any]) -> None:
        """Sync confirmed / pruned switch status in original index coordinates."""
        if not hasattr(active_policy, "causal_belief"):
            return
        gate_open = bool(info.get("gate_open", False))
        sw_positions = info.get("switch_positions", [])
        sw_rad = float(info.get("switch_radius", 35.0))
        h_positions = info["hunter_positions"]

        if self.confirmed_orig is not None:
            return

        for k in list(self.discovered_indices):
            if k in self.pruned_orig or k >= len(sw_positions):
                continue
            on_sw = any(float(np.linalg.norm(hp - sw_positions[k])) < sw_rad for hp in h_positions)
            if on_sw:
                if gate_open:
                    self.confirmed_orig = k
                    return
                else:
                    self.pruned_orig.add(k)

    def _pick_frontier_target(self, agent_id: int, env, h_pos: np.ndarray, other_tgt: Optional[np.ndarray]) -> np.ndarray:
        """Choose an unexplored walkable left-chamber cell far from ally's target."""
        if self.pathfinder is None or self.pathfinder.obstacles != env.obstacles:
            self.pathfinder = Pathfinder(env.obstacles, env.width, env.height, grid_size=20)

        best_score = -1e9
        best_pt: Optional[np.ndarray] = None

        # Split upper vs lower chamber bias slightly to accelerate full room coverage without cheating
        max_col = min(FOG_COLS - 1, int(560 // FOG_CELL))
        for cc in range(0, max_col + 1):
            cx = cc * FOG_CELL + FOG_CELL * 0.5
            for rr in range(0, FOG_ROWS):
                if self.explored[cc][rr]:
                    continue
                cy = rr * FOG_CELL + FOG_CELL * 0.5
                pt = np.array([cx, cy], dtype=np.float32)
                gpos = self.pathfinder.get_grid_pos(pt)
                if not self.pathfinder.is_walkable(gpos, buffer=8.0):
                    continue
                dist_self = float(np.linalg.norm(pt - h_pos))
                # Encourage visiting deeper west corridor & splitting H0 top vs H1 bottom cleanly
                sep_bonus = 0.0
                if other_tgt is not None:
                    sep_bonus = min(300.0, float(np.linalg.norm(pt - other_tgt))) * 0.7
                band_bias = (220.0 - cy) * 0.35 if agent_id == 0 else (cy - 380.0) * 0.35
                score = sep_bonus + band_bias - dist_self * 0.65
                if score > best_score:
                    best_score = score
                    best_pt = pt

        if best_pt is not None:
            return best_pt

        # Fallback sweep waypoint if most cells already visited
        fallback = np.array([90.0, 140.0 if agent_id == 0 else 460.0], dtype=np.float32)
        return self.pathfinder.get_nearest_walkable(fallback)

    def get_exploration_action(self, agent_id: int, env, info: Dict[str, Any]) -> int:
        """Compute collision-free A* exploration action toward unseen frontier."""
        self.is_exploring[agent_id] = True
        if self.pathfinder is None or self.pathfinder.obstacles != env.obstacles:
            self.pathfinder = Pathfinder(env.obstacles, env.width, env.height, grid_size=20)

        h_pos = info["hunter_positions"][agent_id]
        h_vel = info["hunter_velocities"][agent_id]
        other_id = 1 if agent_id == 0 else 0
        other_tgt = self.frontier_targets.get(other_id)

        tgt = self.frontier_targets.get(agent_id)
        need_new = tgt is None or float(np.linalg.norm(h_pos - tgt)) < 55.0
        if not need_new:
            cg = int(np.clip(tgt[0] // FOG_CELL, 0, FOG_COLS - 1))
            rg = int(np.clip(tgt[1] // FOG_CELL, 0, FOG_ROWS - 1))
            if self.explored[cg][rg]:
                need_new = True

        if need_new or not self.frontier_paths[agent_id]:
            tgt = self._pick_frontier_target(agent_id, env, h_pos, other_tgt)
            self.frontier_targets[agent_id] = tgt
            walkable = self.pathfinder.get_nearest_walkable(tgt)
            self.frontier_paths[agent_id] = self.pathfinder.find_path(h_pos, walkable) or []

        path = self.frontier_paths[agent_id]
        if path:
            wp = path[0]
            if float(np.linalg.norm(h_pos - wp)) < 25.0:
                path.pop(0)
                if path:
                    wp = path[0]
            des = wp - h_pos
            nrm = float(np.linalg.norm(des))
            if nrm > 1e-4:
                des = (des / nrm) * 4.2
            force = des - h_vel
            return force_to_discrete_action(float(force[0]), float(force[1]))
        return 4


def find_weights_path() -> Optional[str]:
    """Locate frozen Deep-POMCP neural network weights."""
    candidates = [
        os.path.join(PROJECT_DIR, "deep_pomcp_weights.pth"),
        os.path.join(PROJECT_DIR, "deep_pomcp_env", "deep_pomcp_weights.pth"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def make_single_policy(scenario: str, idx: int, weights_path: Optional[str]):
    """Construct a fresh contender instance by scenario and catalog index."""
    if scenario == "causal":
        builders = [
            ("Causal Mac-POMCP (Ours)", lambda: CausalMacPOMCPPolicy(num_simulations=6, sim_steps_per_option=120)),
            ("Deep Causal Mac-POMCP (Frozen NN)", lambda: DeepCausalMacPOMCPPolicy(weights_path=weights_path, num_simulations=6, sim_steps_per_option=120)),
            ("Heuristic Trial-and-Error", lambda: RandomSwitchHeuristicPolicy()),
            ("Greedy A*", lambda: GreedyAStarPolicy()),
        ]
    else:
        builders = [
            ("Deep Mac-POMCP (Frozen NN)", lambda: DeepMacPOMCPPolicy(weights_path=weights_path, num_simulations=4, sim_steps_per_option=130)),
            ("Mac-POMCP (Ours)", lambda: MacroPOMCPPolicy(num_simulations=4, sim_steps_per_option=130)),
            ("Greedy A*", lambda: GreedyAStarPolicy()),
            ("Primitive POMCP", lambda: PrimitivePOMCPPolicy()),
        ]
    idx = idx % len(builders)
    name, fn = builders[idx]
    return name, fn()


def build_policy_catalog(scenario: str, weights_path: Optional[str]) -> List[Tuple[str, Any]]:
    """Build ordered list of contenders for the active scenario."""
    return [make_single_policy(scenario, i, weights_path) for i in range(4)]


def filter_info_for_discovered(scenario: str, info: Dict[str, Any], fog: FogSwitchTracker) -> Tuple[Dict[str, Any], List[int]]:
    """
    Build a sanitized `info` view containing ONLY switches discovered by hunter sensors.
    Guarantees zero ground-truth leakage of unseen switches when hidden_switch is enabled.
    """
    if scenario != "causal":
        # In 1-switch mode, once discovered, exact info matches; before discovery, exploration runs instead
        return info, list(fog.discovered_indices)

    disc = list(fog.discovered_indices)
    if not disc:
        return info, []

    orig_sw = info["switch_positions"]
    remapped_pos = np.array([orig_sw[k] for k in disc], dtype=np.float32)
    filtered = dict(info)
    filtered["switch_positions"] = remapped_pos
    filtered["num_switches"] = len(disc)
    return filtered, disc


class AsyncMacroPlanner:
    """Runs Macro/Causal POMCP lookahead on a background worker thread (0 UI stalls)."""

    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pomcp_bg")
        self.future: Optional[Future] = None
        self.generation = 0
        self.pending_gen = -1
        self.last_dispatched_step = -999
        self.initial_plan_ready = False
        self._worker_policy = None
        self._pending_disc: List[int] = []

    def reset(self, scenario: str, policy_idx: int, active_policy, weights_path: Optional[str]) -> None:
        self.generation += 1
        self.future = None
        self.pending_gen = -1
        self.last_dispatched_step = -999
        self._pending_disc = []
        if hasattr(active_policy, "plan"):
            self.initial_plan_ready = False
            _, self._worker_policy = make_single_policy(scenario, policy_idx, weights_path)
            self._worker_policy.reset()
        else:
            self.initial_plan_ready = True
            self._worker_policy = None

    def is_busy(self) -> bool:
        return self.future is not None and not self.future.done()

    def _snapshot_info(
        self,
        scenario: str,
        info: Dict[str, Any],
        fog: FogSwitchTracker,
        disc_snapshot: List[int],
    ) -> Dict[str, Any]:
        snap: Dict[str, Any] = {
            "hunter_positions": [np.copy(p) for p in info["hunter_positions"]],
            "hunter_velocities": [np.copy(v) for v in info["hunter_velocities"]],
            "belief_mean": np.copy(info["belief_mean"]) if info.get("belief_mean") is not None else None,
            "particles": np.copy(info["particles"]) if info.get("particles") is not None else None,
            "switch_radius": info.get("switch_radius", 35.0),
            "gate_open": bool(info.get("gate_open", False)),
            "gate_obstacle": info.get("gate_obstacle", None),
            "static_obstacles": list(info.get("static_obstacles", [])),
        }
        if scenario == "causal":
            orig_sw = info["switch_positions"]
            sub_sw = np.array([orig_sw[k] for k in disc_snapshot], dtype=np.float32)
            snap["switch_positions"] = sub_sw
            snap["num_switches"] = len(disc_snapshot)

            # Build clean remapped belief & pruned set over discovered indices [0 .. len(disc)-1]
            pruned_local = {i for i, orig_k in enumerate(disc_snapshot) if orig_k in fog.pruned_orig}
            conf_local = None
            if fog.confirmed_orig is not None and fog.confirmed_orig in disc_snapshot:
                conf_local = disc_snapshot.index(fog.confirmed_orig)
            belief = np.zeros(len(disc_snapshot), dtype=np.float32)
            if conf_local is not None:
                belief[conf_local] = 1.0
            else:
                unpruned = [i for i in range(len(disc_snapshot)) if i not in pruned_local]
                if unpruned:
                    for i in unpruned:
                        belief[i] = 1.0 / len(unpruned)
                else:
                    belief[:] = 1.0 / max(1, len(disc_snapshot))
            snap["_causal_belief"] = belief
            snap["_pruned_switches"] = pruned_local
            snap["_confirmed_switch"] = conf_local
        else:
            snap["switch_pos"] = np.copy(info["switch_pos"])
            snap["_causal_belief"] = None
            snap["_pruned_switches"] = set()
            snap["_confirmed_switch"] = None
        return snap

    @staticmethod
    def _run_worker(worker_pol, snap_info: Dict[str, Any], obstacles: List[Obstacle], width: int, height: int) -> Dict[int, int]:
        if worker_pol.pathfinder is None or worker_pol.pathfinder.obstacles != obstacles:
            worker_pol.pathfinder = Pathfinder(obstacles, width, height, grid_size=20)
        if hasattr(worker_pol, "causal_belief"):
            worker_pol.causal_belief = snap_info["_causal_belief"]
            worker_pol.pruned_switches = snap_info["_pruned_switches"]
            worker_pol.confirmed_switch = snap_info["_confirmed_switch"]
        worker_pol.plan(snap_info, width, height)
        return dict(worker_pol.committed_options)

    def sync_policy_belief_view(self, scenario: str, active_policy, fog: FogSwitchTracker, disc: List[int]) -> None:
        """Mirror FogSwitchTracker discovered/pruned switch state cleanly onto active_policy."""
        if scenario != "causal" or not hasattr(active_policy, "causal_belief") or not disc:
            return
        pruned_local = {i for i, ok in enumerate(disc) if ok in fog.pruned_orig}
        conf_local = disc.index(fog.confirmed_orig) if (fog.confirmed_orig in disc) else None
        belief = np.zeros(len(disc), dtype=np.float32)
        if conf_local is not None:
            belief[conf_local] = 1.0
        else:
            unp = [i for i in range(len(disc)) if i not in pruned_local]
            if unp:
                for i in unp:
                    belief[i] = 1.0 / len(unp)
        active_policy.causal_belief = belief
        active_policy.pruned_switches = pruned_local
        active_policy.confirmed_switch = conf_local

    def poll_and_dispatch(
        self,
        scenario: str,
        active_policy,
        info: Dict[str, Any],
        fog: FogSwitchTracker,
        env,
        step: int,
        force_replan: bool = False,
    ) -> List[int]:
        """Harvest completed background plan and dispatch next async plan when due."""
        if not hasattr(active_policy, "plan") or self._worker_policy is None:
            self.initial_plan_ready = True
            return list(fog.discovered_indices)

        if fog.should_explore(active_policy):
            # Exploring fog-of-war: no switch known yet -> instant zero-wait movement!
            self.initial_plan_ready = True
            return []

        disc = list(fog.discovered_indices)
        self.sync_policy_belief_view(scenario, active_policy, fog, disc)

        if self.future is not None and self.future.done():
            fut = self.future
            gen = self.pending_gen
            p_disc = self._pending_disc
            self.future = None
            if gen == self.generation and not fut.cancelled():
                opts = fut.result()
                # Map committed option safely if switch list grew while computing
                if scenario == "causal" and p_disc != disc:
                    remapped = {}
                    for aid, opt in opts.items():
                        if opt > 0 and (opt - 1) < len(p_disc):
                            orig_k = p_disc[opt - 1]
                            remapped[aid] = (disc.index(orig_k) + 1) if orig_k in disc else 0
                        else:
                            remapped[aid] = 0
                    opts = remapped
                active_policy.committed_options.update(opts)
                active_policy.current_paths.clear()
                self.initial_plan_ready = True

        # Keep main thread synchronous plan() permanently suppressed
        active_policy.last_plan_step = step

        due = force_replan or (self.last_dispatched_step < 0) or (step - self.last_dispatched_step >= 30)
        if due and self.future is None and disc:
            self.last_dispatched_step = step
            self.pending_gen = self.generation
            self._pending_disc = list(disc)
            snap = self._snapshot_info(scenario, info, fog, disc)
            obs_copy = list(env.obstacles)
            self.future = self.executor.submit(
                self._run_worker, self._worker_policy, snap, obs_copy, env.width, env.height
            )
        return disc

    def close(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)


def create_simulation(scenario: str, seed: int):
    """Instantiate seeded Switch-Door or Causal-Switch environment."""
    np.random.seed(seed)
    random.seed(seed)
    evader = StrategicAdversarialEvader(max_force=0.45)
    if scenario == "causal":
        env = make_causal_switch_env(num_switches=3, evader_policy=evader, render_mode=None)
    else:
        env = make_switch_door_pomdp_env(evader_policy=evader, render_mode=None)
    obs, info = env.reset(seed=seed)
    if not env.pf.is_initialized:
        prior_pos = np.array([env.width * 0.85, env.height * 0.5], dtype=np.float32)
        env.pf.initialize(prior_pos, np.array([0.0, 0.0], dtype=np.float32), env.np_rng)
        obs = env._get_observations()
        info = env._get_info()
    return env, obs, info


def get_agent_role_label(
    policy,
    fog: FogSwitchTracker,
    scenario: str,
    agent_id: int,
    disc: List[int],
) -> Tuple[str, Tuple[int, int, int]]:
    """Return human-readable dynamic role tag and accent color for a hunter."""
    if fog.is_exploring.get(agent_id, False):
        return "EXPLORE FOG", (56, 189, 248)
    if hasattr(policy, "committed_options"):
        opt = policy.committed_options.get(agent_id, 0)
        if scenario == "causal":
            if opt == 0:
                return "BREACHER", (52, 211, 153)
            orig_k = disc[opt - 1] if (opt - 1) < len(disc) else (opt - 1)
            return f"TEST SW-{orig_k}", (250, 204, 21)
        else:
            if opt == OPTION_SWITCH:
                return "OPERATOR (SW)", (250, 204, 21)
            return "BREACHER", (52, 211, 153)
    if isinstance(policy, RandomSwitchHeuristicPolicy):
        return ("PROBE SW" if agent_id == 0 else "WAIT GATE"), (251, 146, 60)
    return "GREEDY CHASE", (248, 113, 113)


def draw_arena(
    surface: pygame.Surface,
    env,
    policy,
    fog: FogSwitchTracker,
    scenario: str,
    info: Dict,
    disc: List[int],
    fonts: Dict[str, pygame.font.Font],
    captured: bool,
    timed_out: bool,
    step: int,
) -> None:
    """Render the 800x600 arena with fog-of-war radar, switches, obstacles, and roles."""
    surface.fill((15, 23, 42))

    # Subtle Fog-of-War overlay on unexplored left-chamber tiles
    if fog.hidden_switch:
        fog_layer = pygame.Surface((ARENA_W, ARENA_H), pygame.SRCALPHA)
        for cc in range(0, min(FOG_COLS, int(580 // FOG_CELL))):
            for rr in range(FOG_ROWS):
                if not fog.explored[cc][rr]:
                    pygame.draw.rect(
                        fog_layer,
                        (4, 7, 15, 115),
                        (cc * FOG_CELL, rr * FOG_CELL, FOG_CELL, FOG_CELL),
                    )
        surface.blit(fog_layer, (0, 0))

    for gx in range(0, ARENA_W, 40):
        pygame.draw.line(surface, (23, 33, 54), (gx, 0), (gx, ARENA_H), 1)
    for gy in range(0, ARENA_H, 40):
        pygame.draw.line(surface, (23, 33, 54), (0, gy), (ARENA_W, gy), 1)

    # Hunter 190 px sensor range rings when Fog-of-War is enabled
    if fog.hidden_switch and hasattr(policy, "plan"):
        radar_layer = pygame.Surface((ARENA_W, ARENA_H), pygame.SRCALPHA)
        for i in range(env.num_hunters):
            hx, hy = int(round(env.hunter_pos[i][0])), int(round(env.hunter_pos[i][1]))
            col = (59, 130, 246, 22) if i == 0 else (6, 182, 212, 22)
            bd = (56, 189, 248, 85)
            pygame.draw.circle(radar_layer, col, (hx, hy), int(VISION_RADIUS))
            pygame.draw.circle(radar_layer, bd, (hx, hy), int(VISION_RADIUS), 1)
        surface.blit(radar_layer, (0, 0))

    for obs_rect in getattr(env, "static_obstacles", []):
        pygame.draw.rect(surface, (51, 65, 85), obs_rect.rect)
        pygame.draw.rect(surface, (100, 116, 139), obs_rect.rect, 1)

    gate_obs = getattr(env, "gate_obstacle", None)
    gate_open = bool(info.get("gate_open", False))
    if gate_obs is not None:
        r = gate_obs.rect
        if gate_open:
            pygame.draw.rect(surface, (16, 185, 129), r, 2)
            lbl = fonts["tiny"].render("OPEN", True, (52, 211, 153))
            surface.blit(lbl, (r.x - 10, r.y + r.height // 2 - 7))
        else:
            pygame.draw.rect(surface, (185, 28, 28), r)
            pygame.draw.rect(surface, (248, 113, 113), r, 2)
            lbl = fonts["tiny"].render("LOCKED", True, (254, 202, 202))
            surface.blit(lbl, (r.x - 16, r.y + r.height // 2 - 7))

    # Draw switch(es) clearly differentiating UNSEEN vs DISCOVERED vs PRUNED vs TRUE
    sw_radius = int(round(info.get("switch_radius", 35.0)))
    if scenario == "causal":
        sw_positions = info.get("switch_positions", [])
        true_idx = getattr(env, "true_switch_idx", -1)
        for k, pos in enumerate(sw_positions):
            sx, sy = int(round(pos[0])), int(round(pos[1]))
            seen = k in fog.discovered_indices
            is_pruned = k in fog.pruned_orig
            is_conf = (fog.confirmed_orig == k) or (gate_open and k == true_idx)

            if not seen:
                # Dimmed spectator view: hunters do NOT know this switch exists yet
                pygame.draw.circle(surface, (71, 85, 105), (sx, sy), sw_radius, 1)
                pygame.draw.circle(surface, (51, 65, 85), (sx, sy), 6)
                tag = f"SW-{k} (HIDDEN)"
                t_surf = fonts["tiny"].render(tag, True, (100, 116, 139))
                surface.blit(t_surf, (sx - 34, sy + sw_radius + 4))
            else:
                if is_conf:
                    ring_col, pad_col = (34, 197, 94), (16, 185, 129)
                elif is_pruned:
                    ring_col, pad_col = (239, 68, 68), (127, 29, 29)
                else:
                    ring_col, pad_col = (250, 204, 21), (161, 98, 7)

                pygame.draw.circle(surface, ring_col, (sx, sy), sw_radius, 2)
                pygame.draw.circle(surface, pad_col, (sx, sy), 9)
                if is_pruned:
                    pygame.draw.line(surface, (248, 113, 113), (sx - 12, sy - 12), (sx + 12, sy + 12), 3)
                    pygame.draw.line(surface, (248, 113, 113), (sx - 12, sy + 12), (sx + 12, sy - 12), 3)
                if k == true_idx:
                    pygame.draw.circle(surface, (52, 211, 153), (sx + 22, sy - 22), 4)
                tag = f"SW-{k}" + (" (X)" if is_pruned else (" [TRUE]" if k == true_idx else " [SEEN]"))
                t_surf = fonts["tiny"].render(tag, True, ring_col)
                surface.blit(t_surf, (sx - 24, sy + sw_radius + 4))
    else:
        sw_pos = info.get("switch_pos", None)
        if sw_pos is not None:
            sx, sy = int(round(sw_pos[0])), int(round(sw_pos[1]))
            seen = 0 in fog.discovered_indices
            if not seen:
                pygame.draw.circle(surface, (71, 85, 105), (sx, sy), sw_radius, 1)
                pygame.draw.circle(surface, (51, 65, 85), (sx, sy), 6)
                t_surf = fonts["tiny"].render("SWITCH (HIDDEN)", True, (100, 116, 139))
                surface.blit(t_surf, (sx - 46, sy + sw_radius + 5))
            else:
                col = (34, 197, 94) if gate_open else (250, 204, 21)
                pygame.draw.circle(surface, col, (sx, sy), sw_radius, 3)
                pygame.draw.circle(surface, col, (sx, sy), 9)
                tag = "SWITCH [PRESSED]" if gate_open else "SWITCH [FOUND!]"
                t_surf = fonts["tiny"].render(tag, True, col)
                surface.blit(t_surf, (sx - 44, sy + sw_radius + 5))

    if getattr(env.pf, "is_initialized", False):
        for pt in env.pf.particles_pos[::2]:
            px, py = int(round(pt[0])), int(round(pt[1]))
            if 0 <= px < ARENA_W and 0 <= py < ARENA_H:
                pygame.draw.circle(surface, (56, 189, 248), (px, py), 2)

    # Planned A* paths (exploration frontier path when exploring, policy path otherwise)
    path_colors = [(96, 165, 250), (34, 211, 238)]
    policy_paths = getattr(policy, "current_paths", {})
    for i in range(env.num_hunters):
        pts = list(fog.frontier_paths[i]) if fog.is_exploring.get(i, False) else list(policy_paths.get(i, []))
        if len(pts) >= 2:
            poly = [(int(round(p[0])), int(round(p[1]))) for p in [env.hunter_pos[i]] + pts]
            pygame.draw.lines(surface, path_colors[i % 2], False, poly, 2)

    ex, ey = int(round(env.evader_pos[0])), int(round(env.evader_pos[1]))
    pygame.draw.circle(surface, (239, 68, 68), (ex, ey), 12)
    pygame.draw.circle(surface, (254, 202, 202), (ex, ey), 12, 2)
    e_lbl = fonts["tiny"].render("EVADER", True, (254, 202, 202))
    ey_lbl = (ey + 16) if ey < 28 else (ey - 24)
    surface.blit(e_lbl, (max(4, min(ARENA_W - e_lbl.get_width() - 4, ex - 20)), ey_lbl))

    hunter_colors = [(59, 130, 246), (6, 182, 212)]
    h0x, h0y = float(env.hunter_pos[0][0]), float(env.hunter_pos[0][1])
    for i in range(env.num_hunters):
        hx, hy = int(round(env.hunter_pos[i][0])), int(round(env.hunter_pos[i][1]))
        hcol = hunter_colors[i % 2]
        pygame.draw.circle(surface, hcol, (hx, hy), 13)
        pygame.draw.circle(surface, (248, 250, 252), (hx, hy), 13, 2)
        id_txt = fonts["tiny"].render(f"H{i}", True, (248, 250, 252))
        surface.blit(id_txt, (hx - 6, hy - 7))

        role_str, role_col = get_agent_role_label(policy, fog, scenario, i, disc)
        pill = fonts["tiny"].render(role_str, True, (15, 23, 42))
        pw, ph = pill.get_width() + 10, pill.get_height() + 4
        rx = max(4, min(ARENA_W - pw - 4, hx - pw // 2))
        place_below = (i == 1 and math.hypot(hx - h0x, hy - h0y) < 90.0) or hy < 38
        ry = min(ARENA_H - ph - 4, hy + 18) if place_below else max(4, hy - 34)
        pygame.draw.rect(surface, role_col, (rx, ry, pw, ph), border_radius=4)
        surface.blit(pill, (rx + 5, ry + 2))

    if captured or timed_out:
        msg = (
            f"PINCER CAPTURE AT STEP {step}!"
            if captured
            else f"TIMEOUT AT STEP {step} — GREEDY DEADLOCK!"
        )
        bg = (6, 78, 59) if captured else (127, 29, 29)
        border = (52, 211, 153) if captured else (248, 113, 113)
        banner_rect = pygame.Rect(140, ARENA_H // 2 - 28, ARENA_W - 280, 56)
        pygame.draw.rect(surface, bg, banner_rect, border_radius=10)
        pygame.draw.rect(surface, border, banner_rect, 2, border_radius=10)
        t = fonts["title"].render(msg, True, (248, 250, 252))
        surface.blit(
            t,
            (banner_rect.centerx - t.get_width() // 2, banner_rect.centery - t.get_height() // 2),
        )


def draw_chrome(
    screen: pygame.Surface,
    scenario: str,
    policy_name: str,
    policy,
    fog: FogSwitchTracker,
    env,
    info: Dict,
    disc: List[int],
    seed: int,
    step: int,
    speed_mult: float,
    paused: bool,
    planning_bg: bool,
    fps_val: float,
    fonts: Dict[str, pygame.font.Font],
) -> None:
    """Draw top HUD header and right tactical telemetry sidebar."""
    pygame.draw.rect(screen, (11, 17, 32), (0, 0, WIN_W, TOP_BAR_H))
    is_ours = any(k in policy_name for k in ("Mac-POMCP", "Causal"))
    accent = (16, 185, 129) if is_ours else (239, 68, 68)
    pygame.draw.line(screen, accent, (0, TOP_BAR_H - 2), (WIN_W, TOP_BAR_H - 2), 2)
    pygame.draw.rect(screen, accent, (16, 14, 6, 44), border_radius=3)

    scen_title = (
        "K=3 CAUSAL SWITCH DISCOVERY"
        if scenario == "causal"
        else "COOPERATIVE SACRIFICE (SWITCH-DOOR)"
    )
    fog_tag = "FOG-OF-WAR SEARCH" if fog.hidden_switch else "KNOWN SWITCHES"
    screen.blit(fonts["title"].render(f"{scen_title}  |  {policy_name}", True, (248, 250, 252)), (32, 12))
    status_tag = "   [PAUSED]" if paused else ("   [MCTS THINKING...]" if planning_bg else "")
    screen.blit(
        fonts["sub"].render(
            f"{fog_tag}   |   Seed: {seed}   |   Step: {step:04d} / {env.max_steps}   |   {speed_mult:.1f}x ({fps_val:.0f} FPS){status_tag}",
            True,
            (148, 163, 184),
        ),
        (32, 42),
    )

    sx = ARENA_W
    pygame.draw.rect(screen, (11, 17, 32), (sx, TOP_BAR_H, SIDEBAR_W, ARENA_H))
    pygame.draw.line(screen, (30, 41, 59), (sx, TOP_BAR_H), (sx, WIN_H), 2)

    y = TOP_BAR_H + 14
    pad = sx + 16
    card_w = SIDEBAR_W - 32

    gate_open = bool(info.get("gate_open", False))
    g_bg = (6, 78, 59) if gate_open else (69, 10, 10)
    g_bd = (52, 211, 153) if gate_open else (239, 68, 68)
    pygame.draw.rect(screen, g_bg, (pad, y, card_w, 52), border_radius=8)
    pygame.draw.rect(screen, g_bd, (pad, y, card_w, 52), 1, border_radius=8)
    screen.blit(fonts["label"].render("BARRICADE GATE STATUS", True, (203, 213, 225)), (pad + 12, y + 6))
    screen.blit(
        fonts["metric"].render("OPEN — BREACHABLE" if gate_open else "LOCKED (SEALED)", True, g_bd),
        (pad + 12, y + 25),
    )
    y += 64

    pygame.draw.rect(screen, (30, 41, 59), (pad, y, card_w, 86), border_radius=8)
    screen.blit(fonts["label"].render("DYNAMIC AGENT ROLES", True, (148, 163, 184)), (pad + 12, y + 8))
    for i in range(2):
        r_str, r_col = get_agent_role_label(policy, fog, scenario, i, disc)
        dot_col = (59, 130, 246) if i == 0 else (6, 182, 212)
        ry = y + 32 + i * 25
        pygame.draw.circle(screen, dot_col, (pad + 20, ry + 8), 6)
        screen.blit(fonts["sub"].render(f"H{i}: {r_str}", True, r_col), (pad + 34, ry))
    y += 98

    if scenario == "causal":
        pygame.draw.rect(screen, (30, 41, 59), (pad, y, card_w, 146), border_radius=8)
        screen.blit(fonts["label"].render("BAYESIAN CAUSAL BELIEF b_kappa", True, (148, 163, 184)), (pad + 12, y + 8))
        n_sw = int(info.get("num_switches", 3))
        true_idx = getattr(env, "true_switch_idx", -1)
        resolved_k = fog.confirmed_orig if fog.confirmed_orig is not None else (true_idx if gate_open else None)
        unp = [k for k in fog.discovered_indices if k not in fog.pruned_orig]
        for k in range(n_sw):
            by = y + 32 + k * 34
            if k not in fog.discovered_indices:
                status, prob, bar_col = "UNSEEN", 0.0, (71, 85, 105)
            elif resolved_k == k:
                status, prob, bar_col = "TRUE", 1.0, (52, 211, 153)
            elif resolved_k is not None:
                status, prob, bar_col = ("DUD" if k in fog.pruned_orig else "  0%"), 0.0, ((239, 68, 68) if k in fog.pruned_orig else (71, 85, 105))
            elif k in fog.pruned_orig:
                status, prob, bar_col = "DUD", 0.0, (239, 68, 68)
            else:
                prob = 1.0 / max(1, len(unp))
                status, bar_col = f"{prob*100:4.0f}%", (56, 189, 248)
            screen.blit(fonts["sub"].render(f"SW-{k}: {status}", True, (226, 232, 240)), (pad + 12, by))
            pygame.draw.rect(screen, (15, 23, 42), (pad + 108, by + 3, card_w - 120, 12), border_radius=4)
            fill_w = max(0, int((card_w - 120) * prob))
            if fill_w > 0:
                pygame.draw.rect(screen, bar_col, (pad + 108, by + 3, fill_w, 12), border_radius=4)
        y += 158
    else:
        pygame.draw.rect(screen, (30, 41, 59), (pad, y, card_w, 118), border_radius=8)
        screen.blit(fonts["label"].render("SACRIFICE TELEMETRY", True, (148, 163, 184)), (pad + 12, y + 8))
        sw_found = "YES (IN LOS)" if 0 in fog.discovered_indices else "SEARCHING..."
        sw_hit = info.get("switch_triggered", False)
        sw_step = info.get("first_switch_step", None)
        lines = [
            f"Switch Found:    {sw_found}",
            f"Switch Pressed:  {'YES' if sw_hit else 'NO'}",
            f"First Press Step: {sw_step if sw_step else '--'}",
        ]
        for idx, line in enumerate(lines):
            screen.blit(fonts["sub"].render(line, True, (226, 232, 240)), (pad + 12, y + 32 + idx * 24))
        y += 130

    is_frozen_nn = "Frozen NN" in policy_name
    note_bd = (16, 185, 129) if is_ours else (71, 85, 105)
    pygame.draw.rect(screen, (15, 23, 42), (pad, y, card_w, 84), border_radius=8)
    pygame.draw.rect(screen, note_bd, (pad, y, card_w, 84), 1, border_radius=8)
    head = (
        "FOG-OF-WAR SENSOR SEARCH"
        if fog.hidden_switch
        else ("ZERO-SHOT FROZEN NN" if is_frozen_nn else "MODEL-BASED POMCP")
    )
    head_c = (56, 189, 248) if fog.hidden_switch else ((52, 211, 153) if is_ours else (248, 113, 113))
    screen.blit(fonts["label"].render(head, True, head_c), (pad + 12, y + 8))
    msg_lines = (
        ["Switches hidden! Hunters sweep", "with 190 px LOS until spotted."]
        if fog.hidden_switch
        else (
            ["Using deep_pomcp_weights.pth", "with ZERO switch pretraining."]
            if is_frozen_nn
            else ["Searches joint macro-options", "zero-shot online."]
        )
    )
    for idx, l in enumerate(msg_lines):
        screen.blit(fonts["tiny"].render(l, True, (203, 213, 225)), (pad + 12, y + 32 + idx * 18))

    ctrl_lines = [
        "CONTROLS:",
        "[F] Toggle Fog-of-War Search",
        "[P] Policy   [S] 1-SW / K=3 Causal",
        "[R] Restart  [N] Next Seed",
        "[[ / ]] Speed   [SPACE] Pause",
        "[Q / ESC] Quit",
    ]
    cy = WIN_H - 120
    for idx, cl in enumerate(ctrl_lines):
        col = (56, 189, 248) if idx == 0 else (148, 163, 184)
        screen.blit(fonts["tiny"].render(cl, True, col), (pad, cy + idx * 18))


def main():
    install_fast_pathfinder_cache()

    parser = argparse.ArgumentParser(description="Watch Autonomous Switch Discovery & Cooperative Sacrifice in Pygame.")
    parser.add_argument("--scenario", choices=("sacrifice", "causal"), default="sacrifice", help="1-switch sacrifice or K=3 causal switch.")
    parser.add_argument("--policy", default=None, help="Initial policy name substring (e.g. 'Deep Mac', 'Greedy', 'Causal').")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (default: 7045 sacrifice, 8069 causal).")
    parser.add_argument("--known-switch", action="store_true", help="Disable Fog-of-War (expose switch locations from step 0).")
    parser.add_argument("--fps", type=int, default=45, help="Target display FPS (default: 45).")
    parser.add_argument("--speed", type=float, default=1.0, help="Simulation steps per frame multiplier.")
    parser.add_argument("--smoke-frames", type=int, default=0, help="Exit cleanly after N frames (for automated testing).")
    parser.add_argument("--smoke-screenshot", default=None, help="Save PNG screenshot on final smoke frame.")
    args = parser.parse_args()

    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Emergent Role Specialization: Autonomous Switch Search & Cooperative Sacrifice")
    clock = pygame.time.Clock()

    fonts = {
        "title": pygame.font.SysFont("segoeui", 18, bold=True),
        "sub": pygame.font.SysFont("segoeui", 14),
        "label": pygame.font.SysFont("segoeui", 12, bold=True),
        "metric": pygame.font.SysFont("consolas", 16, bold=True),
        "tiny": pygame.font.SysFont("consolas", 12, bold=True),
    }

    weights_path = find_weights_path()
    scenario = args.scenario
    seed = args.seed if args.seed is not None else (8069 if scenario == "causal" else 7045)
    hidden_switch = not args.known_switch
    catalog = build_policy_catalog(scenario, weights_path)

    policy_idx = 0
    if args.policy:
        q = args.policy.lower()
        for idx, (pname, _) in enumerate(catalog):
            if q in pname.lower():
                policy_idx = idx
                break

    policy_name, active_policy = catalog[policy_idx]
    env, obs, info = create_simulation(scenario, seed)
    active_policy.reset()

    fog = FogSwitchTracker(hidden_switch=hidden_switch)
    fog.reset(scenario, info, hidden_switch=hidden_switch)
    fog.update_sensors(scenario, env, info)

    async_planner = AsyncMacroPlanner()
    async_planner.reset(scenario, policy_idx, active_policy, weights_path)

    arena_surface = pygame.Surface((ARENA_W, ARENA_H))
    step, captured, timed_out = 0, False, False
    paused = False
    speed_mult = max(0.5, float(args.speed))
    sim_acc = 0.0
    frames = 0
    max_frame_ms = 0.0
    running = True

    print(f"[SACRIFICE DEMO] Scenario={scenario} | Policy={policy_name} | FogOfWar={hidden_switch} | Seed={seed}", flush=True)
    print("  Controls: [F] Fog-of-War | [P] Policy | [S] Scenario | [R] Restart | [N] Seed+15 | [SPACE] Pause | [[]/]] Speed | [Q] Quit", flush=True)

    def reset_episode(new_scenario: bool = False):
        nonlocal catalog, policy_idx, policy_name, active_policy, env, obs, info, step, captured, timed_out, paused, sim_acc
        if new_scenario:
            catalog = build_policy_catalog(scenario, weights_path)
            policy_idx = 0
        policy_name, active_policy = catalog[policy_idx]
        env.close()
        env, obs, info = create_simulation(scenario, seed)
        active_policy.reset()
        fog.reset(scenario, info, hidden_switch=hidden_switch)
        fog.update_sensors(scenario, env, info)
        async_planner.reset(scenario, policy_idx, active_policy, weights_path)
        step, captured, timed_out, paused, sim_acc = 0, False, False, False, 0.0

    try:
        while running:
            t_frame_start = time.perf_counter()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_q, pygame.K_ESCAPE):
                        running = False
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_r:
                        reset_episode(False)
                    elif event.key == pygame.K_n:
                        seed += 15
                        reset_episode(False)
                    elif event.key == pygame.K_f:
                        hidden_switch = not hidden_switch
                        reset_episode(False)
                    elif event.key == pygame.K_p:
                        policy_idx = (policy_idx + 1) % len(catalog)
                        reset_episode(False)
                    elif event.key == pygame.K_s:
                        scenario = "causal" if scenario == "sacrifice" else "sacrifice"
                        seed = 8069 if scenario == "causal" else 7045
                        reset_episode(True)
                    elif event.key in (pygame.K_RIGHTBRACKET, pygame.K_EQUAL):
                        speed_mult = min(4.0, round(speed_mult + 0.5, 1))
                    elif event.key in (pygame.K_LEFTBRACKET, pygame.K_MINUS):
                        speed_mult = max(0.5, round(speed_mult - 0.5, 1))

            newly_found = fog.update_sensors(scenario, env, info)
            if scenario == "causal":
                fog.sync_causal_outcomes(active_policy, info)

            exploring_now = fog.should_explore(active_policy)
            disc = async_planner.poll_and_dispatch(
                scenario, active_policy, info, fog, env, step, force_replan=newly_found
            )

            if not paused and async_planner.initial_plan_ready and not (captured or timed_out):
                sim_acc += speed_mult
                n_steps = int(sim_acc)
                sim_acc -= n_steps
                for _ in range(n_steps):
                    if captured or timed_out or step >= env.max_steps:
                        break
                    newly_found = fog.update_sensors(scenario, env, info)
                    if scenario == "causal":
                        fog.sync_causal_outcomes(active_policy, info)
                    exploring_now = fog.should_explore(active_policy)
                    disc = async_planner.poll_and_dispatch(
                        scenario, active_policy, info, fog, env, step, force_replan=newly_found
                    )

                    if exploring_now:
                        actions = {
                            f"agent_{i}": fog.get_exploration_action(i, env, info)
                            for i in range(env.num_hunters)
                        }
                    else:
                        fog.is_exploring = {0: False, 1: False}
                        safe_info, disc = filter_info_for_discovered(scenario, info, fog)
                        actions = {
                            f"agent_{i}": active_policy.get_action(
                                obs[f"agent_{i}"], safe_info, i, env.obstacles, env.width, env.height
                            )
                            for i in range(env.num_hunters)
                        }

                    obs, _, terminated, truncated, info = env.step(actions)
                    step += 1
                    captured = bool(terminated["__all__"])
                    timed_out = bool(truncated["__all__"]) and not captured

            draw_arena(arena_surface, env, active_policy, fog, scenario, info, disc, fonts, captured, timed_out, step)
            screen.blit(arena_surface, (0, TOP_BAR_H))
            draw_chrome(
                screen, scenario, policy_name, active_policy, fog, env, info, disc, seed, step,
                speed_mult, paused, async_planner.is_busy(), clock.get_fps(), fonts
            )
            pygame.display.flip()

            frame_ms = (time.perf_counter() - t_frame_start) * 1000.0
            if frame_ms > max_frame_ms:
                max_frame_ms = frame_ms

            frames += 1
            if args.smoke_screenshot and frames == max(1, args.smoke_frames):
                out_dir = os.path.dirname(os.path.abspath(args.smoke_screenshot))
                if out_dir:
                    os.makedirs(out_dir, exist_ok=True)
                pygame.image.save(screen, args.smoke_screenshot)
                print(f"[SMOKE] Saved screenshot to {args.smoke_screenshot}", flush=True)

            if args.smoke_frames > 0 and frames >= args.smoke_frames:
                print(
                    f"[SMOKE STATS] frames={frames} | step={step} | captured={captured} | "
                    f"disc={fog.discovered_indices} | pruned={sorted(fog.pruned_orig)} | max_frame_ms={max_frame_ms:.2f}",
                    flush=True,
                )
                break

            clock.tick(args.fps)
    finally:
        async_planner.close()
        env.close()
        pygame.quit()


if __name__ == "__main__":
    main()
