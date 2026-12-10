"""
Fast Interactive & Video Runner for MuJoCo 3-DOF Unicycle Pursuit-Evasion.

Features:
  - GPU-accelerated 60 FPS dual-viewport MuJoCo OpenGL window (--mode play, default)
  - Real-time keyboard control of the Red Evader (WASD / Arrow Keys + SHIFT sprint)
  - Live toggle between Human Evader and AI Deceptive Evader (key E)
  - Live toggle between IS-CD-ET-DAG Intention Sharing and CD-ET-DAG Belief Only (key P)
  - Mouse orbit/pan/zoom on the 3D view + fixed Top-Down Tactical view on the right
  - Fast direct-resolution MP4 video export (--mode record)

Usage examples:
  # 1. Play immediately as the Evader at 60 FPS (WASD / Arrow keys + SHIFT boost)
  python watch_mujoco_demo.py

  # 2. Watch AI vs AI at 2x speed on any map
  python watch_mujoco_demo.py --evader ai --speed 2 --map figure_8

  # 3. Play inside native MuJoCo Simulate GUI (use Arrow Keys to steer Evader)
  python watch_mujoco_demo.py --mode viewer --evader keyboard

  # 4. Export high-res MP4 video
  python watch_mujoco_demo.py --mode record --map figure_8 --seed 30569 --output mujoco_intention_demo.mp4
"""

import argparse
from collections import deque
import math
import os
import random
import sys
import time
from typing import Callable, Dict, List, Optional, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(ROOT_DIR, "project")
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from deep_pomcp_env import BaseEvader, DeceptiveFeintingEvader, Obstacle, make_mujoco_env
from deep_pomcp_env.pathfinder import Pathfinder
from deep_pomcp_env.baselines.belief_graph_pomcp import BeliefGraphDeepPOMCPPolicy

VALID_MAPS = ("figure_8", "u_trap", "dense_maze", "bimodal_fork")

# Record / Pygame dual-camera dimensions (exact multiples of 16 for H.264)
HUD_HEIGHT = 96
VIEW_W = 640
VIEW_H = 480
FRAME_W = VIEW_W * 2
FRAME_H = HUD_HEIGHT + VIEW_H


def find_weights_path() -> str:
    """Locate trained Deep-POMCP neural network weights."""
    candidates = [
        os.path.join(PROJECT_DIR, "deep_pomcp_weights.pth"),
        os.path.join(PROJECT_DIR, "deep_pomcp_env", "deep_pomcp_weights.pth"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "Could not find deep_pomcp_weights.pth in project/ or project/deep_pomcp_env/."
    )


def load_pil_font(bold: bool = False, mono: bool = False, size: int = 16) -> ImageFont.FreeTypeFont:
    """Load crisp system TrueType font with safe fallback."""
    if mono:
        candidates = [
            "C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ]
    else:
        candidates = [
            "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


PIL_FONTS = {
    "title": load_pil_font(bold=True, size=19),
    "subtitle": load_pil_font(bold=False, size=14),
    "label": load_pil_font(bold=True, size=11),
    "metric": load_pil_font(bold=True, mono=True, size=17),
    "cam": load_pil_font(bold=True, size=12),
    "banner": load_pil_font(bold=True, size=17),
}


class DynamicEvaderController(BaseEvader):
    """Switchable evader controller supporting instant toggling between Human Keyboard and AI."""

    def __init__(
        self,
        initial_mode: str = "keyboard",
        direction_fn: Optional[Callable[[], Tuple[float, float, bool]]] = None,
        max_force: float = 0.50,
    ):
        self.mode = initial_mode  # "keyboard" or "ai"
        self.direction_fn = direction_fn
        self.max_force = max_force
        self.ai_evader = DeceptiveFeintingEvader(max_force=max_force, feint_duration=26)
        self.boosting = False

    def reset_state(self) -> None:
        self.ai_evader.reset_state()
        self.boosting = False

    def get_action(
        self,
        evader_pos: np.ndarray,
        evader_vel: np.ndarray,
        hunter_positions: List[np.ndarray],
        obstacles: List[Obstacle],
        width: int,
        height: int,
    ) -> np.ndarray:
        if self.mode == "keyboard" and self.direction_fn is not None:
            dx, dy, boosting = self.direction_fn()
            self.boosting = boosting
            mag = float(np.hypot(dx, dy))
            if mag > 1e-4:
                return np.array([dx / mag, dy / mag], dtype=np.float32) * self.max_force
            return np.zeros(2, dtype=np.float32)

        self.boosting = False
        return self.ai_evader.get_action(
            evader_pos, evader_vel, hunter_positions, obstacles, width, height
        )


def compute_flanking_angle(
    h0_pos: np.ndarray, h1_pos: np.ndarray, evader_pos: np.ndarray
) -> float:
    """Compute angular separation (degrees) of two hunters around the evader."""
    v0 = evader_pos - h0_pos
    v1 = evader_pos - h1_pos
    n0 = float(np.linalg.norm(v0))
    n1 = float(np.linalg.norm(v1))
    if n0 < 1e-4 or n1 < 1e-4:
        return 0.0
    cos_val = max(-1.0, min(1.0, float(np.dot(v0, v1) / (n0 * n1))))
    return float(np.degrees(np.arccos(cos_val)))


def install_mujoco_pathfinder_cache(min_buffer: float = 13.0) -> None:
    """
    Cache grid walkability & shortest paths inside Pathfinder and enforce
    chassis-safe wall clearance (min_buffer=13 px for 14 px MuJoCo unicycles)
    so A* routes down corridor centers without clipping tight corners.
    """
    if getattr(Pathfinder, "_mujoco_fast_patched", False):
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
        eff_buf = max(float(buffer), min_buffer)
        c, r = grid_pos
        if c < 0 or c >= self.cols or r < 0 or r >= self.rows:
            return False
        grid = self._walk_cache.get(eff_buf)
        if grid is None:
            gs = self.grid_size
            b_i = int(round(eff_buf))
            b2 = int(round(eff_buf * 2))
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
            self._walk_cache[eff_buf] = grid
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
    Pathfinder._mujoco_fast_patched = True


class HunterMotionGuard:
    """
    Smooth continuous waypoint steering + corner-unstick reflex for MuJoCo unicycles:
      - Converts policy A* waypoints directly into smooth 2D steering vectors (avoiding
        choppy 4-way cardinal snapping that jams wheels into maze corners).
      - Detects wall pinning / low progress and performs a clean tangential corner slide.
    """

    def __init__(self, num_hunters: int = 2):
        self.hist: List[deque] = [deque(maxlen=14) for _ in range(num_hunters)]
        self.recover_timer: List[int] = [0] * num_hunters
        self.recover_dir: List[np.ndarray] = [np.zeros(2, dtype=np.float32) for _ in range(num_hunters)]

    def _nearest_wall_normal(self, h_pos: np.ndarray, obstacles: List[Obstacle], w: float, h: float) -> np.ndarray:
        hx, hy = float(h_pos[0]), float(h_pos[1])
        best_d = 1e9
        best_n = np.array([1.0, 0.0], dtype=np.float32)

        # Arena borders (outer margin = 10 px)
        borders = [
            (hx - 10.0, np.array([1.0, 0.0], dtype=np.float32)),
            ((w - 10.0) - hx, np.array([-1.0, 0.0], dtype=np.float32)),
            (hy - 10.0, np.array([0.0, 1.0], dtype=np.float32)),
            ((h - 10.0) - hy, np.array([0.0, -1.0], dtype=np.float32)),
        ]
        for d, n in borders:
            if d < best_d:
                best_d, best_n = d, n

        for o in obstacles:
            cx = min(max(hx, o.x), o.x + o.width)
            cy = min(max(hy, o.y), o.y + o.height)
            dx, dy = hx - cx, hy - cy
            dist = math.hypot(dx, dy)
            if dist < best_d:
                best_d = dist
                if dist > 1e-4:
                    best_n = np.array([dx / dist, dy / dist], dtype=np.float32)
                else:
                    # Inside bbox margin: push out along shallowest axis
                    dl, dr = abs(hx - o.x), abs((o.x + o.width) - hx)
                    dt, db = abs(hy - o.y), abs((o.y + o.height) - hy)
                    m = min(dl, dr, dt, db)
                    if m == dl:
                        best_n = np.array([-1.0, 0.0], dtype=np.float32)
                    elif m == dr:
                        best_n = np.array([1.0, 0.0], dtype=np.float32)
                    elif m == dt:
                        best_n = np.array([0.0, -1.0], dtype=np.float32)
                    else:
                        best_n = np.array([0.0, 1.0], dtype=np.float32)
        return best_n

    def refine_action(self, env, policy, obs: Dict, info: Dict, agent_id: int):
        h_pos = np.asarray(info["hunter_positions"][agent_id], dtype=np.float32)
        raw_act = policy.get_action(obs[f"agent_{agent_id}"], info, agent_id, env.obstacles, env.width, env.height)
        self.hist[agent_id].append(h_pos.copy())

        # Active wall-unstick recovery maneuver
        if self.recover_timer[agent_id] > 0:
            self.recover_timer[agent_id] -= 1
            if self.recover_timer[agent_id] == 0:
                policy.current_paths[agent_id] = []
            return self.recover_dir[agent_id]

        stalled = (
            len(self.hist[agent_id]) == 14
            and float(np.linalg.norm(h_pos - self.hist[agent_id][0])) < 5.0
        )
        touching_wall = env._check_hunter_contact_wall(agent_id)
        if stalled or (touching_wall and len(self.hist[agent_id]) >= 6 and float(np.linalg.norm(h_pos - self.hist[agent_id][-6])) < 3.0):
            normal = self._nearest_wall_normal(h_pos, env.obstacles, env.width, env.height)
            tang_a = np.array([-normal[1], normal[0]], dtype=np.float32)
            tang_b = -tang_a
            path = policy.current_paths.get(agent_id, [])
            goal = path[0] if path else np.array([env.width * 0.5, env.height * 0.5], dtype=np.float32)
            to_goal = goal - h_pos
            tang = tang_a if float(np.dot(tang_a, to_goal)) >= float(np.dot(tang_b, to_goal)) else tang_b
            esc = 0.72 * normal + 0.68 * tang
            esc /= max(1e-4, float(np.linalg.norm(esc)))
            self.recover_dir[agent_id] = esc.astype(np.float32)
            self.recover_timer[agent_id] = 14
            self.hist[agent_id].clear()
            policy.current_paths[agent_id] = []
            return self.recover_dir[agent_id]

        # Smooth continuous steering toward A* waypoint (plus soft wall-margin clearance)
        path = policy.current_paths.get(agent_id, [])
        if path:
            vec = path[0] - h_pos
            n = float(np.linalg.norm(vec))
            if n > 1e-4:
                steer = vec / n
                # Blend gentle repulsion if grazing an obstacle edge
                if touching_wall:
                    normal = self._nearest_wall_normal(h_pos, env.obstacles, env.width, env.height)
                    steer = 0.70 * steer + 0.55 * normal
                    steer /= max(1e-4, float(np.linalg.norm(steer)))
                return steer.astype(np.float32)

        return raw_act


def build_policy(policy_mode: str, weights_path: str, interactive: bool = True) -> BeliefGraphDeepPOMCPPolicy:
    """Instantiate IS-CD-ET-DAG (Intention Sharing) or CD-ET-DAG (Belief Only)."""
    use_intention = policy_mode == "intention"
    name = (
        "IS-CD-ET-DAG (Intention Sharing)"
        if use_intention
        else "CD-ET-DAG (Belief Sharing Only)"
    )
    return BeliefGraphDeepPOMCPPolicy(
        weights_path=weights_path,
        num_simulations=12 if interactive else 20,
        max_depth=6,
        enable_dag_merging=True,
        enable_event_trigger=True,
        enable_counter_deception=True,
        enable_intention_sharing=use_intention,
        blind_sim_multiplier=1.0 if interactive else 2.0,
        name=name,
    )


def apply_evader_responsiveness(env, controller: DynamicEvaderController, base_evader_speed: float) -> None:
    """Apply configured evader speed mult and sprint boost cleanly inside env."""
    if controller.mode == "keyboard":
        mult = 1.45 if controller.boosting else 1.0
        env.max_speed_evader = 7.0 * base_evader_speed * mult
        env.FORCE_MAG_EVADER = 14.0 * mult
    else:
        env.max_speed_evader = 7.0 * base_evader_speed
        env.FORCE_MAG_EVADER = 10.5


def create_episode(
    preset: str,
    seed: int,
    policy_mode: str,
    evader_mode: str,
    evader_speed: float,
    max_steps: int,
    render_mode: Optional[str],
    weights_path: str,
    direction_fn: Optional[Callable[[], Tuple[float, float, bool]]] = None,
    interactive: bool = True,
):
    """Initialize seeded MuJoCo pursuit-evasion environment, evader controller, and policy."""
    np.random.seed(seed)
    random.seed(seed)
    evader_ctrl = DynamicEvaderController(
        initial_mode=evader_mode,
        direction_fn=direction_fn,
        max_force=0.50,
    )
    evader_ctrl.reset_state()

    env_max_steps = max_steps if max_steps > 0 else 10_000_000
    env = make_mujoco_env(
        density_preset=preset,
        evader_policy=evader_ctrl,
        evader_speed_mult=evader_speed,
        num_hunters=2,
        render_mode=render_mode,
        seed=seed,
        max_steps=env_max_steps,
    )
    policy = build_policy(policy_mode, weights_path, interactive=interactive)
    obs, info = env.reset(seed=seed)
    policy.reset()
    policy._motion_guard = HunterMotionGuard(num_hunters=2)
    apply_evader_responsiveness(env, evader_ctrl, evader_speed)
    return env, policy, evader_ctrl, obs, info


def compute_step_metrics(env, info: Dict) -> Dict:
    """Extract live physical distances, flanking angle, and sensing telemetry."""
    h0 = np.asarray(info["hunter_positions"][0], dtype=float)
    h1 = np.asarray(info["hunter_positions"][1], dtype=float)
    ev = np.asarray(env.evader_pos, dtype=float)

    d0_px = float(np.linalg.norm(h0 - ev))
    d1_px = float(np.linalg.norm(h1 - ev))
    min_dist_px = min(d0_px, d1_px)
    min_dist_m = min_dist_px * float(getattr(env, "SCALE", 0.01))
    flank_deg = compute_flanking_angle(h0, h1, ev)

    return {
        "min_dist_px": min_dist_px,
        "min_dist_m": min_dist_m,
        "flank_deg": flank_deg,
        "can_see": bool(info.get("can_see_global", False)),
        "belief_active": bool(info.get("is_belief_active", False)),
    }


def step_simulation(env, policy, evader_ctrl: DynamicEvaderController, base_evader_speed: float, obs: Dict, info: Dict, overlap_steps: int):
    """Advance MuJoCo simulation by one control step and return updated telemetry."""
    apply_evader_responsiveness(env, evader_ctrl, base_evader_speed)
    h0 = np.asarray(info["hunter_positions"][0], dtype=float)
    h1 = np.asarray(info["hunter_positions"][1], dtype=float)
    if float(np.linalg.norm(h0 - h1)) < 50.0:
        overlap_steps += 1

    guard = getattr(policy, "_motion_guard", None)
    if guard is not None:
        actions = {f"agent_{i}": guard.refine_action(env, policy, obs, info, i) for i in range(2)}
    else:
        actions = {
            f"agent_{i}": policy.get_action(
                obs[f"agent_{i}"], info, i, env.obstacles, env.width, env.height
            )
            for i in range(2)
        }
    obs, _, terminated, truncated, info = env.step(actions)
    captured = bool(terminated["__all__"])
    timed_out = bool(truncated["__all__"]) and not captured
    return obs, info, overlap_steps, captured, timed_out


# ==============================================================================
# MODE 1 (DEFAULT): GPU-Accelerated 60 FPS GLFW Dual-Viewport MuJoCo Window
# ==============================================================================
def run_play_mode(args: argparse.Namespace, weights_path: str) -> None:
    """Fast GPU-rendered dual-viewport GLFW window with interactive Evader control."""
    import glfw

    if not glfw.init():
        raise RuntimeError("Failed to initialize GLFW for GPU MuJoCo rendering.")

    win = glfw.create_window(1280, 720, "MuJoCo 3D Pursuit-Evasion (Fast Interactive)", None, None)
    if not win:
        glfw.terminate()
        raise RuntimeError("Failed to create GLFW window.")

    glfw.make_context_current(win)
    glfw.swap_interval(0 if args.fps == 0 else 1)

    state = {
        "preset": args.map,
        "seed": args.seed,
        "policy_mode": args.policy,
        "evader_mode": args.evader,
        "speed_mult": max(0.5, float(args.speed)),
        "paused": False,
        "reset_requested": False,
        "quit_requested": False,
        "dragging_left": False,
        "dragging_right": False,
        "last_cursor": (0.0, 0.0),
    }

    def read_glfw_evader_dir() -> Tuple[float, float, bool]:
        dx, dy = 0.0, 0.0
        if glfw.get_key(win, glfw.KEY_W) == glfw.PRESS or glfw.get_key(win, glfw.KEY_UP) == glfw.PRESS:
            dy -= 1.0  # Pygame-convention UP -> +Y in MuJoCo
        if glfw.get_key(win, glfw.KEY_S) == glfw.PRESS or glfw.get_key(win, glfw.KEY_DOWN) == glfw.PRESS:
            dy += 1.0
        if glfw.get_key(win, glfw.KEY_A) == glfw.PRESS or glfw.get_key(win, glfw.KEY_LEFT) == glfw.PRESS:
            dx -= 1.0
        if glfw.get_key(win, glfw.KEY_D) == glfw.PRESS or glfw.get_key(win, glfw.KEY_RIGHT) == glfw.PRESS:
            dx += 1.0
        boost = (
            glfw.get_key(win, glfw.KEY_LEFT_SHIFT) == glfw.PRESS
            or glfw.get_key(win, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS
        )
        return dx, dy, boost

    env, policy, evader_ctrl, obs, info = create_episode(
        state["preset"],
        state["seed"],
        state["policy_mode"],
        state["evader_mode"],
        args.evader_speed,
        args.max_steps,
        None,
        weights_path,
        direction_fn=read_glfw_evader_dir,
    )

    scn = mujoco.MjvScene(env.model, maxgeom=2000)
    opt = mujoco.MjvOption()
    ctx = mujoco.MjrContext(env.model, mujoco.mjtFontScale.mjFONTSCALE_100)

    cam_persp = mujoco.MjvCamera()
    cam_persp.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_persp.lookat[:] = [0.0, -0.2, 0.0]
    cam_persp.distance = 8.4
    cam_persp.azimuth = 90.0
    cam_persp.elevation = -46.0

    cam_over = mujoco.MjvCamera()
    cam_over.type = mujoco.mjtCamera.mjCAMERA_FIXED
    cam_over.fixedcamid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead")

    def rebuild_gpu_context() -> None:
        nonlocal scn, ctx
        ctx.free()
        scn = mujoco.MjvScene(env.model, maxgeom=2000)
        ctx = mujoco.MjrContext(env.model, mujoco.mjtFontScale.mjFONTSCALE_100)
        cam_over.fixedcamid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead")

    def on_key(_w, key, _scancode, action, _mods):
        if action != glfw.PRESS:
            return
        if key in (glfw.KEY_Q, glfw.KEY_ESCAPE):
            state["quit_requested"] = True
        elif key == glfw.KEY_SPACE:
            state["paused"] = not state["paused"]
        elif key == glfw.KEY_R:
            state["reset_requested"] = True
        elif key == glfw.KEY_N:
            state["seed"] += 1
            state["reset_requested"] = True
        elif key == glfw.KEY_M:
            idx = (VALID_MAPS.index(state["preset"]) + 1) % len(VALID_MAPS)
            state["preset"] = VALID_MAPS[idx]
            state["reset_requested"] = True
        elif key == glfw.KEY_P:
            state["policy_mode"] = "belief" if state["policy_mode"] == "intention" else "intention"
            state["reset_requested"] = True
        elif key == glfw.KEY_E:
            state["evader_mode"] = "ai" if state["evader_mode"] == "keyboard" else "keyboard"
            evader_ctrl.mode = state["evader_mode"]
        elif key in (glfw.KEY_RIGHT_BRACKET, glfw.KEY_EQUAL, glfw.KEY_KP_ADD):
            state["speed_mult"] = min(4.0, round(state["speed_mult"] + 0.5, 1))
        elif key in (glfw.KEY_LEFT_BRACKET, glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT):
            state["speed_mult"] = max(0.5, round(state["speed_mult"] - 0.5, 1))

    def on_mouse_button(window, button, action, _mods):
        if button == glfw.MOUSE_BUTTON_LEFT:
            state["dragging_left"] = action == glfw.PRESS
        elif button == glfw.MOUSE_BUTTON_RIGHT:
            state["dragging_right"] = action == glfw.PRESS
        state["last_cursor"] = glfw.get_cursor_pos(window)

    def on_cursor_pos(window, x, y):
        lx, ly = state["last_cursor"]
        dx, dy = x - lx, y - ly
        state["last_cursor"] = (x, y)
        if not (state["dragging_left"] or state["dragging_right"]):
            return
        win_w, win_h = glfw.get_window_size(window)
        if win_h <= 0:
            return
        action = (
            mujoco.mjtMouse.mjMOUSE_ROTATE_V
            if state["dragging_left"]
            else mujoco.mjtMouse.mjMOUSE_MOVE_V
        )
        mujoco.mjv_moveCamera(env.model, action, dx / win_h, dy / win_h, cam_persp)

    def on_scroll(_window, _xoff, yoff):
        mujoco.mjv_moveCamera(env.model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0.0, -0.05 * yoff, cam_persp)

    glfw.set_key_callback(win, on_key)
    glfw.set_mouse_button_callback(win, on_mouse_button)
    glfw.set_cursor_pos_callback(win, on_cursor_pos)
    glfw.set_scroll_callback(win, on_scroll)

    step = 0
    overlap_steps = 0
    captured = False
    timed_out = False
    frames_rendered = 0
    fps_ema = 30.0
    sim_acc = 0.0
    t_prev = time.perf_counter()
    header_h = 148

    print(
        "[PLAY] Fast GPU MuJoCo Active! Steer Red Evader with WASD or Arrow Keys (+ SHIFT boost).",
        flush=True,
    )
    print(
        "  Keys: [E] Human/AI Evader | [P] Intention/Belief AI | [M] Map | [R] Restart | [N] Seed+1 | [[ / ]] Speed | [Q] Quit",
        flush=True,
    )

    try:
        while not glfw.window_should_close(win) and not state["quit_requested"]:
            glfw.poll_events()

            t_now = time.perf_counter()
            frame_dt = min(0.10, max(1e-4, t_now - t_prev))
            t_prev = t_now
            fps_ema = 0.85 * fps_ema + 0.15 * (1.0 / frame_dt)

            if state["reset_requested"]:
                state["reset_requested"] = False
                env.close()
                env, policy, evader_ctrl, obs, info = create_episode(
                    state["preset"],
                    state["seed"],
                    state["policy_mode"],
                    state["evader_mode"],
                    args.evader_speed,
                    args.max_steps,
                    None,
                    weights_path,
                    direction_fn=read_glfw_evader_dir,
                )
                rebuild_gpu_context()
                step, overlap_steps, captured, timed_out = 0, 0, False, False
                sim_acc = 0.0
                state["paused"] = False

            if not state["paused"] and not (captured or timed_out):
                if args.smoke_frames > 0:
                    steps_to_run = max(1, int(round(state["speed_mult"])))
                else:
                    target_sim_hz = 40.0 * state["speed_mult"]
                    sim_acc += frame_dt * target_sim_hz
                    steps_to_run = min(3, int(sim_acc))
                    sim_acc -= steps_to_run
                step_limit = args.max_steps if args.max_steps > 0 else 10_000_000
                for _ in range(steps_to_run):
                    if step >= step_limit or captured or timed_out:
                        break
                    obs, info, overlap_steps, captured, timed_out = step_simulation(
                        env, policy, evader_ctrl, args.evader_speed, obs, info, overlap_steps
                    )
                    step += 1

            metrics = compute_step_metrics(env, info)
            fb_w, fb_h = glfw.get_framebuffer_size(win)
            half_w = max(1, fb_w // 2)
            view_h = max(1, fb_h - header_h)
            vp_left = mujoco.MjrRect(0, 0, half_w, view_h)
            vp_right = mujoco.MjrRect(half_w, 0, fb_w - half_w, view_h)
            vp_hdr_left = mujoco.MjrRect(0, view_h, half_w, header_h)
            vp_hdr_right = mujoco.MjrRect(half_w, view_h, fb_w - half_w, header_h)

            mujoco.mjv_updateScene(
                env.model, env.data, opt, None, cam_persp, mujoco.mjtCatBit.mjCAT_ALL, scn
            )
            mujoco.mjr_render(vp_left, scn, ctx)

            mujoco.mjv_updateScene(
                env.model, env.data, opt, None, cam_over, mujoco.mjtCatBit.mjCAT_ALL, scn
            )
            mujoco.mjr_render(vp_right, scn, ctx)

            # Dedicated top HUD bar (zero overlap with either arena viewport)
            mujoco.mjr_rectangle(mujoco.MjrRect(0, view_h, fb_w, header_h), 0.06, 0.09, 0.16, 1.0)
            if state["policy_mode"] == "intention":
                mujoco.mjr_rectangle(mujoco.MjrRect(0, view_h, fb_w, 3), 0.06, 0.72, 0.51, 1.0)
            else:
                mujoco.mjr_rectangle(mujoco.MjrRect(0, view_h, fb_w, 3), 0.96, 0.62, 0.04, 1.0)
            mujoco.mjr_rectangle(mujoco.MjrRect(half_w - 1, 0, 2, fb_h), 0.12, 0.16, 0.23, 1.0)

            ev_label = (
                "HUMAN (WASD / Arrows + SHIFT Boost)"
                if evader_ctrl.mode == "keyboard"
                else "AI (Deceptive Feinting)"
            )
            if evader_ctrl.boosting:
                ev_label += " [BOOSTING]"
            pol_label = "IS-CD-ET-DAG (Intention Sharing)" if state["policy_mode"] == "intention" else "CD-ET-DAG (Belief Only)"

            left_k = "3D View (Drag/Scroll)\nPursuer Policy\nEvader Control\nMap / Seed\nHotkeys"
            left_v = (
                "Orbit Left-Drag | Pan Right-Drag | Zoom Wheel\n"
                f"{pol_label}\n"
                f"{ev_label}\n"
                f"{state['preset']} | seed {state['seed']}\n"
                "[E] Evader  [P] Policy  [M] Map  [R] Reset  [N] Seed+1  [[/]] Speed"
            )
            mujoco.mjr_overlay(
                mujoco.mjtFont.mjFONT_NORMAL,
                mujoco.mjtGridPos.mjGRID_TOPLEFT,
                vp_hdr_left,
                left_k,
                left_v,
                ctx,
            )

            status_str = (
                "PINCER CAPTURE!"
                if captured
                else ("SURVIVED (TIME UP)!" if timed_out else ("PAUSED" if state["paused"] else "LIVE"))
            )
            los_str = "LOS LOCKED" if metrics["can_see"] else "OCCLUDED (PF)"
            sim_rate_hz = 40.0 * state["speed_mult"]
            step_str = f"{step:04d} (ENDLESS)" if args.max_steps <= 0 else f"{step:04d} / {args.max_steps}"
            right_k = "Top-Down View\nStatus / LOS\nStep\nMin Dist\nFlank / Overlap\nRate / Display"
            right_v = (
                "Fixed Tactical Overhead\n"
                f"{status_str} | {los_str}\n"
                f"{step_str}\n"
                f"{metrics['min_dist_m']:.2f} m\n"
                f"{metrics['flank_deg']:.1f} deg | {overlap_steps} steps\n"
                f"{sim_rate_hz:.0f} steps/s ({state['speed_mult']:.1f}x) | {fps_ema:.0f} FPS"
            )
            mujoco.mjr_overlay(
                mujoco.mjtFont.mjFONT_NORMAL,
                mujoco.mjtGridPos.mjGRID_TOPLEFT,
                vp_hdr_right,
                right_k,
                right_v,
                ctx,
            )

            if args.smoke_screenshot and frames_rendered == max(0, args.smoke_frames - 1):
                rgb = np.empty((fb_h, fb_w, 3), dtype=np.uint8)
                mujoco.mjr_readPixels(rgb, None, mujoco.MjrRect(0, 0, fb_w, fb_h), ctx)
                out_dir = os.path.dirname(os.path.abspath(args.smoke_screenshot))
                if out_dir:
                    os.makedirs(out_dir, exist_ok=True)
                Image.fromarray(np.flipud(rgb)).save(args.smoke_screenshot)
                print(f"[SMOKE] Saved GPU screenshot to {args.smoke_screenshot}", flush=True)

            glfw.swap_buffers(win)
            frames_rendered += 1
            if args.smoke_frames > 0 and frames_rendered >= args.smoke_frames:
                break
    finally:
        ctx.free()
        glfw.destroy_window(win)
        glfw.terminate()
        env.close()


# ==============================================================================
# MODE 2: Native MuJoCo Simulate GUI (--mode viewer)
# ==============================================================================
def _read_win32_arrows_or_wasd() -> Tuple[float, float, bool]:
    """Read real-time directional arrow/Shift keys on Windows without focusing Pygame."""
    dx, dy, boost = 0.0, 0.0, False
    if sys.platform != "win32":
        return dx, dy, boost
    import ctypes

    user32 = ctypes.windll.user32
    if user32.GetAsyncKeyState(0x26) & 0x8000:  # VK_UP
        dy -= 1.0
    if user32.GetAsyncKeyState(0x28) & 0x8000:  # VK_DOWN
        dy += 1.0
    if user32.GetAsyncKeyState(0x25) & 0x8000:  # VK_LEFT
        dx -= 1.0
    if user32.GetAsyncKeyState(0x27) & 0x8000:  # VK_RIGHT
        dx += 1.0
    if user32.GetAsyncKeyState(0x10) & 0x8000:  # VK_SHIFT
        boost = True
    return dx, dy, boost


def run_viewer_mode(args: argparse.Namespace, weights_path: str) -> None:
    """Launch MuJoCo's native interactive 3D GLFW viewer with Arrow-Key evader steering."""
    import mujoco.viewer

    env, policy, evader_ctrl, obs, info = create_episode(
        args.map,
        args.seed,
        args.policy,
        args.evader,
        args.evader_speed,
        args.max_steps,
        None,
        weights_path,
        direction_fn=_read_win32_arrows_or_wasd,
    )
    step = 0
    overlap_steps = 0
    captured = False
    timed_out = False
    frames_rendered = 0
    steps_per_frame = max(1, int(round(args.speed)))
    step_delay = 1.0 / max(1, args.fps if args.fps > 0 else 60)

    print(
        f"[VIEWER] Interactive MuJoCo GUI (Map={args.map}, Seed={args.seed}, Evader={args.evader})",
        flush=True,
    )
    if args.evader == "keyboard":
        print("  Steer Red Evader with ARROW KEYS (+ SHIFT boost). Mouse drags orbit 3D camera.", flush=True)

    try:
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            viewer.cam.lookat[:] = [0.0, -0.3, 0.2]
            viewer.cam.distance = 8.4
            viewer.cam.azimuth = 90.0
            viewer.cam.elevation = -42.0
            viewer.sync()

            while viewer.is_running():
                t0 = time.perf_counter()
                if not (captured or timed_out):
                    step_limit = args.max_steps if args.max_steps > 0 else 10_000_000
                    for _ in range(steps_per_frame):
                        if step >= step_limit or captured or timed_out:
                            break
                        obs, info, overlap_steps, captured, timed_out = step_simulation(
                            env, policy, evader_ctrl, args.evader_speed, obs, info, overlap_steps
                        )
                        step += 1
                        if step % 50 == 0 or captured or timed_out:
                            m = compute_step_metrics(env, info)
                            status = "CAPTURED" if captured else ("TIMEOUT" if timed_out else "TRACKING")
                            print(
                                f"  [{status}] step {step:04d} | dist={m['min_dist_m']:.2f}m | flank={m['flank_deg']:.1f} deg | overlap={overlap_steps}",
                                flush=True,
                            )
                viewer.sync()
                frames_rendered += 1
                if args.smoke_frames > 0 and frames_rendered >= args.smoke_frames:
                    break
                elapsed = time.perf_counter() - t0
                if elapsed < step_delay:
                    time.sleep(step_delay - elapsed)
    finally:
        env.close()


# ==============================================================================
# MODE 3: Fast Native Pygame Mode (--mode pygame)
# ==============================================================================
def run_pygame_mode(args: argparse.Namespace, weights_path: str) -> None:
    """Interactive dual-camera Pygame window (direct 480x640 rendering, native HUD)."""
    import pygame

    pygame.init()
    screen = pygame.display.set_mode((FRAME_W, FRAME_H))
    pygame.display.set_caption("MuJoCo Pursuit-Evasion (WASD / Arrows to Steer Evader)")
    clock = pygame.time.Clock()
    font_title = pygame.font.SysFont("segoeui", 19, bold=True)
    font_sub = pygame.font.SysFont("segoeui", 13)
    font_metric = pygame.font.SysFont("consolas", 17, bold=True)
    font_lbl = pygame.font.SysFont("segoeui", 11, bold=True)

    def read_pygame_evader_dir() -> Tuple[float, float, bool]:
        keys = pygame.key.get_pressed()
        dx, dy = 0.0, 0.0
        if keys[pygame.K_w] or keys[pygame.K_UP]:
            dy -= 1.0
        if keys[pygame.K_s] or keys[pygame.K_DOWN]:
            dy += 1.0
        if keys[pygame.K_a] or keys[pygame.K_LEFT]:
            dx -= 1.0
        if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
            dx += 1.0
        boost = bool(keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT])
        return dx, dy, boost

    def make_direct_renderer(env):
        return mujoco.Renderer(env.model, VIEW_H, VIEW_W)

    preset = args.map
    seed = args.seed
    policy_mode = args.policy
    evader_mode = args.evader
    steps_per_frame = max(1, int(round(args.speed)))
    paused = False

    env, policy, evader_ctrl, obs, info = create_episode(
        preset, seed, policy_mode, evader_mode, args.evader_speed, args.max_steps, None, weights_path, direction_fn=read_pygame_evader_dir
    )
    fast_renderer = make_direct_renderer(env)
    step, overlap_steps, captured, timed_out, frames_rendered = 0, 0, False, False, 0
    running = True

    def reset_ep():
        nonlocal env, policy, evader_ctrl, obs, info, fast_renderer, step, overlap_steps, captured, timed_out, paused
        fast_renderer.close()
        env.close()
        env, policy, evader_ctrl, obs, info = create_episode(
            preset, seed, policy_mode, evader_mode, args.evader_speed, args.max_steps, None, weights_path, direction_fn=read_pygame_evader_dir
        )
        fast_renderer = make_direct_renderer(env)
        step, overlap_steps, captured, timed_out, paused = 0, 0, False, False, False

    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_q, pygame.K_ESCAPE):
                        running = False
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_r:
                        reset_ep()
                    elif event.key == pygame.K_n:
                        seed += 1
                        reset_ep()
                    elif event.key == pygame.K_p:
                        policy_mode = "belief" if policy_mode == "intention" else "intention"
                        reset_ep()
                    elif event.key == pygame.K_e:
                        evader_mode = "ai" if evader_mode == "keyboard" else "keyboard"
                        evader_ctrl.mode = evader_mode
                    elif event.key == pygame.K_m:
                        preset = VALID_MAPS[(VALID_MAPS.index(preset) + 1) % len(VALID_MAPS)]
                        reset_ep()
                    elif event.key in (pygame.K_RIGHTBRACKET, pygame.K_EQUALS):
                        steps_per_frame = min(4, steps_per_frame + 1)
                    elif event.key in (pygame.K_LEFTBRACKET, pygame.K_MINUS):
                        steps_per_frame = max(1, steps_per_frame - 1)

            if not paused and not (captured or timed_out):
                step_limit = args.max_steps if args.max_steps > 0 else 10_000_000
                for _ in range(steps_per_frame):
                    if step >= step_limit or captured or timed_out:
                        break
                    obs, info, overlap_steps, captured, timed_out = step_simulation(
                        env, policy, evader_ctrl, args.evader_speed, obs, info, overlap_steps
                    )
                    step += 1

            fast_renderer.update_scene(env.data, camera="perspective")
            persp_rgb = fast_renderer.render()
            fast_renderer.update_scene(env.data, camera="overhead")
            over_rgb = fast_renderer.render()

            screen.fill((15, 23, 42))
            screen.blit(pygame.image.frombuffer(persp_rgb.tobytes(), (VIEW_W, VIEW_H), "RGB"), (0, HUD_HEIGHT))
            screen.blit(pygame.image.frombuffer(over_rgb.tobytes(), (VIEW_W, VIEW_H), "RGB"), (VIEW_W, HUD_HEIGHT))

            metrics = compute_step_metrics(env, info)
            accent = (16, 185, 129) if policy_mode == "intention" else (245, 158, 11)
            pygame.draw.line(screen, accent, (0, HUD_HEIGHT - 2), (FRAME_W, HUD_HEIGHT - 2), 2)
            pygame.draw.rect(screen, accent, (16, 16, 6, 60), border_radius=3)

            ev_str = "HUMAN (WASD/Arrows + SHIFT)" if evader_ctrl.mode == "keyboard" else "AI Feinting"
            screen.blit(font_title.render(policy.name, True, (248, 250, 252)), (32, 14))
            screen.blit(
                font_sub.render(f"Map: {preset} | Seed: {seed} | Evader: {ev_str} | {clock.get_fps():.0f} FPS ({steps_per_frame}x)", True, (148, 163, 184)),
                (32, 42),
            )
            screen.blit(
                font_sub.render("[E] Evader [P] Policy [M] Map [R] Restart [N] Seed+1 [SPACE] Pause [[]/]] Speed", True, (100, 116, 139)),
                (32, 64),
            )

            pg_step_str = f"{step:04d} (ENDLESS)" if args.max_steps <= 0 else f"{step:04d}/{args.max_steps}"
            pills = [
                (635, "STEP", pg_step_str, (248, 250, 252)),
                (790, "MIN DIST", f"{metrics['min_dist_m']:.2f} m", (52, 211, 153) if metrics["min_dist_px"] < 55 else (248, 250, 252)),
                (945, "FLANK", f"{metrics['flank_deg']:.1f} deg", (52, 211, 153) if metrics["flank_deg"] >= 60 else (251, 191, 36)),
                (1100, "STATUS", "CAPTURED" if captured else ("TIME UP" if timed_out else ("LOS LOCK" if metrics["can_see"] else "OCCLUDED")), (52, 211, 153) if (captured or metrics["can_see"]) else (251, 191, 36)),
            ]
            for px, lbl, val, col in pills:
                pygame.draw.rect(screen, (30, 41, 59), (px, 16, 145, 62), border_radius=8)
                screen.blit(font_lbl.render(lbl, True, (148, 163, 184)), (px + 10, 22))
                screen.blit(font_metric.render(val, True, col), (px + 10, 42))

            pygame.display.flip()
            frames_rendered += 1
            if args.smoke_frames > 0 and frames_rendered >= args.smoke_frames:
                break
            clock.tick(args.fps if args.fps > 0 else 60)
    finally:
        fast_renderer.close()
        env.close()
        pygame.quit()


# ==============================================================================
# MODE 4: Fast MP4 Export (--mode record)
# ==============================================================================
def _draw_pill_pil(draw: ImageDraw.ImageDraw, box, label: str, value: str, value_color, border_color=(51, 65, 85)):
    x0, y0, _, _ = box
    draw.rounded_rectangle(box, radius=8, fill=(30, 41, 59), outline=border_color, width=1)
    draw.text((x0 + 12, y0 + 9), label, font=PIL_FONTS["label"], fill=(148, 163, 184))
    draw.text((x0 + 12, y0 + 27), value, font=PIL_FONTS["metric"], fill=value_color)


def compose_record_frame(
    persp_rgb: np.ndarray,
    over_rgb: np.ndarray,
    preset: str,
    seed: int,
    policy_mode: str,
    step: int,
    max_steps: int,
    metrics: Dict,
    overlap_steps: int,
    captured: bool,
    timed_out: bool,
) -> np.ndarray:
    """Compose 1280x576 frame directly from 640x480 MuJoCo cameras + telemetry HUD."""
    canvas = Image.new("RGB", (FRAME_W, FRAME_H), color=(15, 23, 42))
    canvas.paste(Image.fromarray(persp_rgb), (0, HUD_HEIGHT))
    canvas.paste(Image.fromarray(over_rgb), (VIEW_W, HUD_HEIGHT))

    draw = ImageDraw.Draw(canvas, "RGBA")
    accent = (16, 185, 129) if policy_mode == "intention" else (245, 158, 11)
    draw.rectangle((0, 0, FRAME_W, HUD_HEIGHT), fill=(15, 23, 42, 255))
    draw.line((0, HUD_HEIGHT - 2, FRAME_W, HUD_HEIGHT - 2), fill=accent, width=2)
    draw.line((VIEW_W, HUD_HEIGHT, VIEW_W, FRAME_H), fill=(30, 41, 59, 255), width=2)

    policy_title = (
        "IS-CD-ET-DAG  (Intention Sharing - Ours)"
        if policy_mode == "intention"
        else "CD-ET-DAG  (Belief Sharing Only Baseline)"
    )
    draw.rounded_rectangle((18, 18, 25, 76), radius=3, fill=accent)
    draw.text((36, 17), policy_title, font=PIL_FONTS["title"], fill=(248, 250, 252))
    draw.text(
        (36, 46),
        f"MuJoCo 3-DOF Unicycle  |  Map: {preset}  |  Seed: {seed}",
        font=PIL_FONTS["subtitle"],
        fill=(148, 163, 184),
    )

    _draw_pill_pil(draw, (535, 16, 695, 78), "STEP", f"{step:04d} / {max_steps}", (248, 250, 252))
    _draw_pill_pil(draw, (707, 16, 862, 78), "MIN DIST", f"{metrics['min_dist_m']:.2f} m", (52, 211, 153) if metrics["min_dist_px"] < 55 else (248, 250, 252))
    _draw_pill_pil(draw, (874, 16, 1029, 78), "FLANK ANGLE", f"{metrics['flank_deg']:5.1f} deg", (52, 211, 153) if metrics["flank_deg"] >= 60 else (251, 191, 36))

    if captured:
        los_text, los_col, los_border = "CAPTURED", (52, 211, 153), (16, 185, 129)
    elif timed_out:
        los_text, los_col, los_border = "TIMEOUT", (248, 113, 113), (239, 68, 68)
    elif metrics["can_see"]:
        los_text, los_col, los_border = "LOS LOCK", (52, 211, 153), (16, 185, 129)
    else:
        los_text, los_col, los_border = "OCCLUDED (PF)", (251, 191, 36), (217, 119, 6)
    _draw_pill_pil(draw, (1041, 16, 1260, 78), "SENSING / STATUS", los_text, los_col, border_color=los_border)

    draw.rounded_rectangle((14, HUD_HEIGHT + 12, 186, HUD_HEIGHT + 36), radius=5, fill=(15, 23, 42, 205))
    draw.text((24, HUD_HEIGHT + 17), "3D PERSPECTIVE VIEW", font=PIL_FONTS["cam"], fill=(226, 232, 240))
    draw.rounded_rectangle((VIEW_W + 14, HUD_HEIGHT + 12, VIEW_W + 204, HUD_HEIGHT + 36), radius=5, fill=(15, 23, 42, 205))
    draw.text((VIEW_W + 24, HUD_HEIGHT + 17), "TOP-DOWN TACTICAL VIEW", font=PIL_FONTS["cam"], fill=(226, 232, 240))

    if captured or timed_out:
        bx0, by0, bx1, by1 = 240, FRAME_H - 64, FRAME_W - 240, FRAME_H - 16
        fill_rgba = (6, 78, 59, 235) if captured else (127, 29, 29, 235)
        outline_rgb = (52, 211, 153) if captured else (248, 113, 113)
        draw.rounded_rectangle((bx0, by0, bx1, by1), radius=10, fill=fill_rgba, outline=outline_rgb, width=2)
        msg = (
            f"PINCER CAPTURE AT STEP {step}   |   FLANK ANGLE: {metrics['flank_deg']:.1f} deg   |   OVERLAP: {overlap_steps} steps"
            if captured
            else f"EPISODE TIMED OUT AT STEP {step}   |   EVADER ESCAPED   |   OVERLAP: {overlap_steps} steps"
        )
        bbox = draw.textbbox((0, 0), msg, font=PIL_FONTS["banner"])
        draw.text(((FRAME_W - (bbox[2] - bbox[0])) // 2, by0 + ((by1 - by0) - (bbox[3] - bbox[1])) // 2 - 2), msg, font=PIL_FONTS["banner"], fill=(248, 250, 252))

    return np.asarray(canvas, dtype=np.uint8)


def run_record_mode(args: argparse.Namespace, weights_path: str) -> None:
    """Render an episode headlessly using direct 640x480 MuJoCo cameras and save MP4."""
    import imageio.v2 as imageio

    out_path = os.path.abspath(args.output)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    env, policy, evader_ctrl, obs, info = create_episode(
        args.map, args.seed, args.policy, args.evader, args.evader_speed, args.max_steps, None, weights_path, interactive=False
    )
    direct_renderer = mujoco.Renderer(env.model, VIEW_H, VIEW_W)
    fps = args.fps if args.fps > 0 else 25
    writer = imageio.get_writer(out_path, fps=fps, codec="libx264", quality=8, macro_block_size=16)
    step, overlap_steps, captured, timed_out = 0, 0, False, False

    def grab_frame(m):
        direct_renderer.update_scene(env.data, camera="perspective")
        p_rgb = direct_renderer.render()
        direct_renderer.update_scene(env.data, camera="overhead")
        o_rgb = direct_renderer.render()
        return compose_record_frame(p_rgb, o_rgb, args.map, args.seed, args.policy, step, args.max_steps, m, overlap_steps, captured, timed_out)

    try:
        metrics = compute_step_metrics(env, info)
        frame = grab_frame(metrics)
        writer.append_data(frame)
        limit = args.smoke_frames if args.smoke_frames > 0 else args.max_steps

        while step < limit and not (captured or timed_out):
            obs, info, overlap_steps, captured, timed_out = step_simulation(
                env, policy, evader_ctrl, args.evader_speed, obs, info, overlap_steps
            )
            step += 1
            metrics = compute_step_metrics(env, info)
            frame = grab_frame(metrics)
            writer.append_data(frame)

        if args.smoke_frames <= 0:
            for _ in range(max(1, int(fps * 1.6))):
                writer.append_data(frame)
    finally:
        writer.close()
        direct_renderer.close()
        env.close()

    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"[DONE] Saved {out_path} ({size_kb:.1f} KB) | Captured={captured} | Step={step} | Flank={metrics['flank_deg']:.1f} deg | Overlap={overlap_steps} steps", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fast 60 FPS MuJoCo pursuit-evasion player and recorder.")
    parser.add_argument(
        "--mode",
        choices=("play", "pygame", "viewer", "record"),
        default="play",
        help="play: fast 60 FPS GPU GLFW dual-camera (default); pygame: HUD window; viewer: MuJoCo Simulate GUI; record: MP4.",
    )
    parser.add_argument("--map", choices=VALID_MAPS, default="figure_8", help="Arena topology preset.")
    parser.add_argument("--seed", type=int, default=30569, help="Random seed.")
    parser.add_argument("--policy", choices=("intention", "belief"), default="intention", help="Pursuer planner policy.")
    parser.add_argument(
        "--evader",
        choices=("auto", "keyboard", "ai"),
        default="auto",
        help="Evader controller: auto -> keyboard in interactive modes, ai in record mode.",
    )
    parser.add_argument(
        "--evader-speed",
        type=float,
        default=None,
        help="Evader max speed multiplier (default: 1.35 for keyboard control, 1.0 for AI).",
    )
    parser.add_argument("--max-steps", type=int, default=None, help="Max steps per episode (default: 0 = unlimited in interactive modes, 1000 in record).")
    parser.add_argument("--output", default="mujoco_intention_demo.mp4", help="MP4 path for --mode record.")
    parser.add_argument("--fps", type=int, default=None, help="Target FPS (default: 60 interactive, 25 record; 0=uncapped).")
    parser.add_argument("--speed", type=float, default=1.0, help="Physics speed multiplier (1.0=40 steps/s, 2.0=80 steps/s).")
    parser.add_argument("--smoke-frames", type=int, default=0, help="Exit cleanly after N frames (for testing).")
    parser.add_argument("--smoke-screenshot", default=None, help="Save GPU framebuffer screenshot on last smoke frame.")
    args = parser.parse_args()

    if args.max_steps is None:
        args.max_steps = 1000 if args.mode == "record" else 0
    if args.evader == "auto":
        args.evader = "ai" if args.mode == "record" else "keyboard"
    if args.evader_speed is None:
        args.evader_speed = 1.35 if args.evader == "keyboard" else 1.0
    if args.fps is None:
        args.fps = 25 if args.mode == "record" else 60
    return args


def main() -> None:
    install_mujoco_pathfinder_cache(min_buffer=13.0)
    args = parse_args()
    weights_path = find_weights_path()
    if args.mode == "record":
        run_record_mode(args, weights_path)
    elif args.mode == "viewer":
        run_viewer_mode(args, weights_path)
    elif args.mode == "pygame":
        run_pygame_mode(args, weights_path)
    else:
        run_play_mode(args, weights_path)


if __name__ == "__main__":
    main()
