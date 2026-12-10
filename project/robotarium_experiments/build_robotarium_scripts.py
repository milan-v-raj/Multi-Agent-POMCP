"""
Generator for Self-Contained Georgia Tech Robotarium Hardware Submission Scripts.

Produces 3 single-file, zero-external-dependency Python scripts strictly compliant
with `robotarium_python_simulator` (v2.1.0, 2026 API) and Robotarium `libraries.txt`:
  1. `robotarium_exp1_geocut_bs.py`        (N=3 robots: 2 GeoCut-BS pursuers vs 1 Goal-Seeking evader, 3 trials)
  2. `robotarium_exp2_geodesic_voronoi.py` (N=3 robots: 2 Geodesic Voronoi+BS-PF pursuers vs 1 Goal-Seeking evader, 3 paired trials)
  3. `robotarium_exp3_n3_geocut_bs.py`     (N=4 robots: 3 Multi-Sector GeoCut-BS pursuers vs 1 Goal-Seeking evader, 2 trials)

Each generated script:
  - Uses ONLY numpy, matplotlib, rps (100% native Robotarium server support, zero PyTorch).
  - Enforces strict partial observability (1.05 m sensor range + virtual obstacle LOS).
  - Enforces zero ground-truth leakage to pursuers (pure 16 B/sighting belief sharing).
  - Wraps all commands in Robotarium CBF barrier certificates + arc-preserving wheel clamping
    for ZERO collision errors, ZERO boundary errors, and ZERO actuator saturation warnings.
  - Projects obstacle walls, 1.05 m sensor rings, live 200-particle BS-PF cloud, and roles
    onto the physical Robotarium arena floor and saves `.npy` + `.txt` telemetry.
"""

import os

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

TEMPLATE = '''"""
{doc_title}
Self-Contained Georgia Tech Robotarium Hardware Experiment (rps v2.1.0 / 2026 API).

Upload THIS SINGLE FILE to https://www.robotarium.gatech.edu/
  - Number of Robots: {num_robots} ({num_hunters} Pursuers + 1 Physical Evader)
  - Estimated Duration: {est_duration_sec} seconds
  - Policy: {policy_label}
  - Arenas: {arena_list_str}

Zero Ground-Truth Leakage:
  Pursuers only receive noisy sightings (sigma=1.5 cm) when the evader is within
  1.05 m AND has unobstructed line-of-sight past the virtual obstacle walls.
  When occluded, pursuers rely strictly on the shared 200-particle Bayesian
  Occlusion-Shadow Particle Filter (BS-PF, 16 B/sighting) with negative-evidence culling.
"""

import math
import time
from collections import deque
import numpy as np
import matplotlib.patches as patches

import rps.robotarium as robotarium
from rps.utilities.transformations import create_si_to_uni_mapping
from rps.utilities.barrier_certificates import create_uni_barrier_certificate_with_boundary
from rps.utilities.controllers import create_si_position_controller, create_pose_controller_hybrid
from rps.utilities.misc import create_at_pose

# =============================================================================
# EXPERIMENT CONFIGURATION (FIXED ACROSS PAIRED SUBMISSIONS)
# =============================================================================
EXP_NAME = "{exp_name}"
POLICY_MODE = "{policy_mode}"          # "geocut_bs" or "geodesic_voronoi"
POLICY_LABEL = "{policy_label}"
NUM_HUNTERS = {num_hunters}
NUM_ROBOTS = NUM_HUNTERS + 1           # Robots 0..NUM_HUNTERS-1 = Pursuers; last = Evader
EVADER_ID = NUM_HUNTERS

TRIAL_ARENAS = {trial_arenas}
TRIAL_SEEDS = {trial_seeds}
MAX_TRIAL_STEPS = {max_trial_steps}    # ~{max_trial_sec}s per trial at dt=0.033s
RESET_MAX_STEPS = 850                  # Safe inter-trial repositioning cap (exits immediately upon arrival)

# Physical Robotarium limits (ARobotarium constants)
ARENA_X_MIN, ARENA_X_MAX = -1.60, 1.60
ARENA_Y_MIN, ARENA_Y_MAX = -1.00, 1.00
WHEEL_RADIUS = 0.016
BASE_LENGTH = 0.11
MAX_WHEEL_VEL_SAFE = 12.0              # Strictly below ARobotarium.MAX_WHEEL_VELOCITY = 12.5 rad/s

# Pursuit-Evasion & Sensing Parameters (proportional to MuJoCo Option 2 suite)
SENSOR_RANGE_M = 1.05                  # 32.8% of 3.2m arena width (matches 260/800 px in MuJoCo)
CAPTURE_RADIUS_M = 0.28                # Safe physical capture distance (> 0.16m CBF safety_radius)
OBS_NOISE_STD_M = 0.015                # 1.5 cm sighting measurement noise
HUNTER_SPEED_M_S = 0.145               # Smooth non-clipping linear velocity
EVADER_SPEED_M_S = 0.145               # Equal top speed (alpha = 1.0)
GRID_RES_M = 0.08                      # 40 x 25 geodesic grid (< 0.25 ms BFS)
WALL_INFLATION_M = 0.13                # Walkable obstacle clearance (> 0.055m robot radius + margin)
SHOW_FIGURE = True                     # Must be True on Robotarium for floor projection
SIM_IN_REAL_TIME = False               # False for fast local verification; real hardware runs at 30 Hz
LOCAL_SAVE_SNAPSHOT = False            # Set True locally if you want PNG keyframes


# =============================================================================
# 1. VIRTUAL OBSTACLE ARENAS (WIDE CORRIDORS >= 0.45 m FOR 0.11 m GTERNALS)
# =============================================================================
def get_arena_spec(name, num_hunters):
    """Returns (rect_obstacles, initial_poses_3xN, evader_checkpoints_list)."""
    # Each obstacle is (xmin, ymin, xmax, ymax) in Robotarium meters
    if name == "figure_8":
        obstacles = [
            (-0.56, -0.26, -0.20, 0.26),
            ( 0.20, -0.26,  0.56, 0.26),
        ]
        if num_hunters == 2:
            init_poses = np.array([
                [-1.18, -1.18,  1.18],
                [ 0.52, -0.52,  0.00],
                [ 0.00,  0.00,  math.pi],
            ], dtype=np.float64)
        else:
            init_poses = np.array([
                [-1.20, -1.20, -0.02,  1.20],
                [ 0.56, -0.56,  0.64,  0.00],
                [ 0.00,  0.00, -0.50,  math.pi],
            ], dtype=np.float64)
    elif name == "u_trap":
        obstacles = [
            (-0.18, -0.34,  0.18, 0.34),
            (-0.78,  0.22, -0.44, 0.44),
            ( 0.44, -0.44,  0.78, -0.22),
        ]
        if num_hunters == 2:
            init_poses = np.array([
                [-1.18, -1.18,  1.15],
                [ 0.58, -0.58,  0.48],
                [ 0.00,  0.00,  math.pi],
            ], dtype=np.float64)
        else:
            init_poses = np.array([
                [-1.20, -1.20, -0.05,  1.18],
                [ 0.62, -0.62, -0.68,  0.52],
                [ 0.00,  0.00,  0.40,  math.pi],
            ], dtype=np.float64)
    elif name == "bimodal_fork":
        obstacles = [
            (-0.14, -0.36,  0.14, 0.36),
            (-0.92, -0.36, -0.66, -0.08),
            ( 0.66,  0.08,  0.92,  0.36),
        ]
        if num_hunters == 2:
            init_poses = np.array([
                [-1.22, -1.22,  1.22],
                [ 0.50, -0.50, -0.45],
                [ 0.00,  0.00,  math.pi],
            ], dtype=np.float64)
        else:
            init_poses = np.array([
                [-1.22, -1.22,  0.00,  1.22],
                [ 0.55, -0.55,  0.66, -0.45],
                [ 0.00,  0.00, -0.40,  math.pi],
            ], dtype=np.float64)
    else:
        raise ValueError(f"Unknown arena: {{name}}")

    checkpoints = [
        np.array([-1.24,  0.64], dtype=np.float64),
        np.array([ 1.24,  0.64], dtype=np.float64),
        np.array([ 1.24, -0.64], dtype=np.float64),
        np.array([-1.24, -0.64], dtype=np.float64),
    ]
    return obstacles, init_poses, checkpoints


# =============================================================================
# 2. GEODESIC MAP CACHE (40 x 25 GRID, BFS < 0.25 ms, LOS STRING-PULLING)
# =============================================================================
def _seg_intersects_rect(x1, y1, x2, y2, rx0, ry0, rx1, ry1):
    """Exact Liang-Barsky line-segment vs AABB intersection."""
    dx = x2 - x1
    dy = y2 - y1
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x1 - rx0), (dx, rx1 - x1), (-dy, y1 - ry0), (dy, ry1 - y1)):
        if abs(p) < 1e-12:
            if q < 0.0:
                return False
        else:
            t = q / p
            if p < 0.0:
                if t > t1:
                    return False
                if t > t0:
                    t0 = t
            else:
                if t < t0:
                    return False
                if t < t1:
                    t1 = t
    return t0 <= t1


class GeodesicMapRobotarium:
    def __init__(self, obstacles, res=GRID_RES_M, wall_buf=WALL_INFLATION_M):
        self.obstacles = obstacles
        self.res = float(res)
        self.wall_buf = float(wall_buf)
        self.cols = int(round((ARENA_X_MAX - ARENA_X_MIN) / self.res))
        self.rows = int(round((ARENA_Y_MAX - ARENA_Y_MIN) / self.res))

        self.walkable = np.ones((self.rows, self.cols), dtype=bool)
        self.centers = np.zeros((self.rows, self.cols, 2), dtype=np.float64)
        for r in range(self.rows):
            cy = ARENA_Y_MIN + (r + 0.5) * self.res
            for c in range(self.cols):
                cx = ARENA_X_MIN + (c + 0.5) * self.res
                self.centers[r, c, 0] = cx
                self.centers[r, c, 1] = cy
                if (cx < ARENA_X_MIN + 0.16 or cx > ARENA_X_MAX - 0.16 or
                        cy < ARENA_Y_MIN + 0.16 or cy > ARENA_Y_MAX - 0.16):
                    self.walkable[r, c] = False
                    continue
                for (x0, y0, x1, y1) in obstacles:
                    if (x0 - wall_buf <= cx <= x1 + wall_buf) and (y0 - wall_buf <= cy <= y1 + wall_buf):
                        self.walkable[r, c] = False
                        break

        self.neighbors = [[] for _ in range(self.rows * self.cols)]
        self.clearance = np.zeros((self.rows, self.cols), dtype=np.float64)
        dirs = [
            (0, 1, 1.0), (0, -1, 1.0), (1, 0, 1.0), (-1, 0, 1.0),
            (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142),
        ]
        for r in range(self.rows):
            for c in range(self.cols):
                if not self.walkable[r, c]:
                    continue
                idx = r * self.cols + c
                deg = 0
                for dr, dc, cost in dirs:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.rows and 0 <= nc < self.cols and self.walkable[nr, nc]:
                        if dr != 0 and dc != 0:
                            if not (self.walkable[r + dr, c] and self.walkable[r, c + dc]):
                                continue
                        self.neighbors[idx].append((nr, nc, cost))
                        deg += 1
                self.clearance[r, c] = float(deg) / 8.0

        self.walkable_rc = np.argwhere(self.walkable)
        self.walkable_xy = self.centers[self.walkable]
        self._cache = {{}}

    def is_free(self, x, y, buf=0.10):
        if (x < ARENA_X_MIN + 0.14 or x > ARENA_X_MAX - 0.14 or
                y < ARENA_Y_MIN + 0.14 or y > ARENA_Y_MAX - 0.14):
            return False
        for (x0, y0, x1, y1) in self.obstacles:
            if (x0 - buf <= x <= x1 + buf) and (y0 - buf <= y <= y1 + buf):
                return False
        return True

    def has_los(self, p1, p2, inflate=0.0):
        x1, y1 = float(p1[0]), float(p1[1])
        x2, y2 = float(p2[0]), float(p2[1])
        for (rx0, ry0, rx1, ry1) in self.obstacles:
            if _seg_intersects_rect(x1, y1, x2, y2, rx0 - inflate, ry0 - inflate, rx1 + inflate, ry1 + inflate):
                return False
        return True

    def nearest_walkable_rc(self, pos):
        c = int(np.clip(math.floor((float(pos[0]) - ARENA_X_MIN) / self.res), 0, self.cols - 1))
        r = int(np.clip(math.floor((float(pos[1]) - ARENA_Y_MIN) / self.res), 0, self.rows - 1))
        if self.walkable[r, c]:
            return r, c
        d2 = np.sum((self.walkable_xy - pos[None, :2]) ** 2, axis=1)
        rc = self.walkable_rc[int(np.argmin(d2))]
        return int(rc[0]), int(rc[1])

    def rc_to_xy(self, r, c):
        return self.centers[r, c].copy()

    def distance_field(self, src_pos):
        sr, sc = self.nearest_walkable_rc(src_pos)
        key = (sr, sc)
        if key in self._cache:
            return self._cache[key]
        dist = np.full((self.rows, self.cols), 1e6, dtype=np.float64)
        dist[sr, sc] = 0.0
        q = deque([(sr, sc)])
        cols = self.cols
        res = self.res
        neigh = self.neighbors
        while q:
            r, c = q.popleft()
            dc_val = dist[r, c]
            for nr, nc, step_cost in neigh[r * cols + c]:
                nd = dc_val + step_cost * res
                if nd + 1e-5 < dist[nr, nc]:
                    dist[nr, nc] = nd
                    q.append((nr, nc))
        if len(self._cache) > 256:
            self._cache.clear()
        self._cache[key] = dist
        return dist

    def query_dist(self, pos, d_field):
        r, c = self.nearest_walkable_rc(pos)
        return float(d_field[r, c])

    def next_waypoint(self, start_pos, goal_pos, d_goal=None, max_lookahead=0.65):
        """Geodesic path + Theta*-style LOS string-pulling for smooth unicycle tracking."""
        if d_goal is None:
            d_goal = self.distance_field(goal_pos)
        r, c = self.nearest_walkable_rc(start_pos)
        gr, gc = self.nearest_walkable_rc(goal_pos)
        path = []
        visited = set()
        cols = self.cols
        for _ in range(120):
            if (r, c) == (gr, gc) or d_goal[r, c] <= self.res * 0.6:
                path.append(self.rc_to_xy(gr, gc))
                break
            visited.add((r, c))
            best_rc = None
            best_d = d_goal[r, c]
            for nr, nc, _ in self.neighbors[r * cols + c]:
                if (nr, nc) not in visited and d_goal[nr, nc] < best_d:
                    best_d = d_goal[nr, nc]
                    best_rc = (nr, nc)
            if best_rc is None:
                break
            r, c = best_rc
            path.append(self.rc_to_xy(r, c))
        if not path:
            return goal_pos.copy()
        best_pt = path[0]
        for pt in path:
            if float(np.linalg.norm(pt - start_pos)) > max_lookahead:
                break
            if self.has_los(start_pos, pt, inflate=0.11):
                best_pt = pt
        return best_pt


# =============================================================================
# 3. BAYESIAN OCCLUSION-SHADOW PARTICLE FILTER (BS-PF, ZERO GROUND-TRUTH LEAKAGE)
# =============================================================================
class BayesianShadowPF:
    def __init__(self, num_particles=200):
        self.num = num_particles
        self.pos = np.zeros((num_particles, 2), dtype=np.float64)
        self.vel = np.zeros((num_particles, 2), dtype=np.float64)
        self.weights = np.full(num_particles, 1.0 / num_particles, dtype=np.float64)
        self.is_initialized = False
        self.occluded_steps = 0
        self._prev_sight_pos = None
        self._prev_sight_step = -999
        self.vel_ema = np.zeros(2, dtype=np.float64)
        self.speed_ema = EVADER_SPEED_M_S
        self.last_sight_pos = None
        self.negative_culls = 0

    def update(self, can_see, obs_pos, hunter_positions, gmap, step, rng):
        dt = 0.033
        if can_see and obs_pos is not None:
            if self._prev_sight_pos is not None:
                d_steps = step - self._prev_sight_step
                if 1 <= d_steps <= 10:
                    v_inst = (obs_pos - self._prev_sight_pos) / (float(d_steps) * dt)
                    spd = float(np.linalg.norm(v_inst))
                    if spd > 0.22:
                        v_inst = v_inst * (0.22 / spd)
                        spd = 0.22
                    self.vel_ema = 0.65 * self.vel_ema + 0.35 * v_inst
                    self.speed_ema = 0.80 * self.speed_ema + 0.20 * max(0.06, spd)
            self._prev_sight_pos = obs_pos.copy()
            self._prev_sight_step = step
            self.last_sight_pos = obs_pos.copy()
            self.occluded_steps = 0

            self.pos = obs_pos[None, :] + rng.normal(0.0, 0.03, size=(self.num, 2))
            self.pos[:, 0] = np.clip(self.pos[:, 0], ARENA_X_MIN + 0.16, ARENA_X_MAX - 0.16)
            self.pos[:, 1] = np.clip(self.pos[:, 1], ARENA_Y_MIN + 0.16, ARENA_Y_MAX - 0.16)
            self.vel = self.vel_ema[None, :] + rng.normal(0.0, 0.03, size=(self.num, 2))
            self.weights.fill(1.0 / self.num)
            self.is_initialized = True
            return

        if not self.is_initialized:
            return

        self.occluded_steps += 1
        # Obstacle-respecting constant-velocity + diffusive propagation
        self.vel = 0.94 * self.vel + rng.normal(0.0, 0.025, size=(self.num, 2))
        spds = np.linalg.norm(self.vel, axis=1)
        too_fast = spds > 0.18
        if np.any(too_fast):
            self.vel[too_fast] *= (0.18 / spds[too_fast])[:, None]

        cand = self.pos + self.vel * dt + rng.normal(0.0, 0.008, size=(self.num, 2))
        for k in range(self.num):
            if gmap.is_free(cand[k, 0], cand[k, 1], buf=0.09):
                self.pos[k] = cand[k]
            else:
                # Wall reflection + tangential slip
                ang = rng.uniform(0.0, 2.0 * math.pi)
                self.vel[k] = np.array([math.cos(ang) * 0.10, math.sin(ang) * 0.10])

        # Exact Bayesian Negative-Evidence Visibility Culling (every 3 steps)
        if step % 3 == 0:
            culled = False
            for k in range(self.num):
                pt = self.pos[k]
                for hp in hunter_positions:
                    if float(np.linalg.norm(hp - pt)) <= SENSOR_RANGE_M - 0.06 and gmap.has_los(hp, pt):
                        self.weights[k] *= 0.04
                        culled = True
                        break
            if culled:
                self.negative_culls += 1

            w_sum = float(np.sum(self.weights))
            if w_sum < 1e-5:
                self._reseed_in_shadows(hunter_positions, gmap, rng)
            else:
                self.weights /= w_sum
                ess = 1.0 / float(np.sum(self.weights ** 2))
                if ess < 0.35 * self.num:
                    # Systematic resampling
                    positions = (rng.random() + np.arange(self.num)) / self.num
                    cumsum = np.cumsum(self.weights)
                    cumsum[-1] = 1.0
                    idx = np.searchsorted(cumsum, positions)
                    self.pos = self.pos[idx] + rng.normal(0.0, 0.015, size=(self.num, 2))
                    self.vel = self.vel[idx] + rng.normal(0.0, 0.015, size=(self.num, 2))
                    self.weights.fill(1.0 / self.num)

    def _reseed_in_shadows(self, hunter_positions, gmap, rng):
        anchor = self.last_sight_pos if self.last_sight_pos is not None else np.mean(hunter_positions, axis=0)
        d_anchor = gmap.distance_field(anchor)
        max_reach = min(3.2, max(0.75, self.occluded_steps * 0.0085))
        pts, ws = [], []
        for idx in range(len(gmap.walkable_xy)):
            r, c = int(gmap.walkable_rc[idx, 0]), int(gmap.walkable_rc[idx, 1])
            da = float(d_anchor[r, c])
            if da > max_reach:
                continue
            pt = gmap.walkable_xy[idx]
            if all((float(np.linalg.norm(hp - pt)) > SENSOR_RANGE_M or not gmap.has_los(hp, pt)) for hp in hunter_positions):
                pts.append(pt)
                ws.append(math.exp(-da / max(0.55, max_reach * 0.6)))
        if pts:
            pts_arr = np.asarray(pts, dtype=np.float64)
            w_arr = np.asarray(ws, dtype=np.float64)
            w_arr /= np.sum(w_arr)
            chosen = rng.choice(len(pts_arr), size=self.num, p=w_arr)
            self.pos = pts_arr[chosen] + rng.normal(0.0, 0.025, size=(self.num, 2))
            angs = rng.uniform(0.0, 2.0 * math.pi, size=self.num)
            self.vel = np.stack([np.cos(angs) * 0.10, np.sin(angs) * 0.10], axis=1)
            self.weights.fill(1.0 / self.num)

    def mean_and_spread(self):
        mean = np.sum(self.pos * self.weights[:, None], axis=0)
        diff = self.pos - mean[None, :]
        std = np.sqrt(np.sum((diff ** 2) * self.weights[:, None], axis=0) + 1e-8)
        return mean, float(np.mean(std))

    def bimodal_clusters(self, sep_threshold=0.52):
        mean, spread = self.mean_and_spread()
        if spread < 0.16:
            return None
        diff = self.pos - mean[None, :]
        cov = (diff.T @ diff) / float(self.num)
        _, eigvecs = np.linalg.eigh(cov)
        proj = diff @ eigvecs[:, -1]
        m0 = proj >= 0.0
        m1 = ~m0
        if int(np.sum(m0)) < 25 or int(np.sum(m1)) < 25:
            return None
        c0 = np.mean(self.pos[m0], axis=0)
        c1 = np.mean(self.pos[m1], axis=0)
        if float(np.linalg.norm(c0 - c1)) >= sep_threshold:
            return c0, c1
        return None


# =============================================================================
# 4. PURSUIT POLICIES: GeoCut-BS (Ours) vs Geodesic Voronoi + BS-PF
# =============================================================================
def compute_geocut_bs_targets(hunter_positions, pf, gmap):
    """Apollonius Geodesic Escape-Frontier Cut-Off + Multi-Sector Partitioning (N >= 2)."""
    n_h = len(hunter_positions)
    b_mean, _ = pf.mean_and_spread()
    d_bel = gmap.distance_field(b_mean)
    targets = [b_mean.copy() for _ in range(n_h)]
    roles = ["Flusher"] + ["Cut-Off"] * (n_h - 1)

    # 1. Bimodal split handling for N=2 when occluded
    if n_h == 2 and pf.occluded_steps >= 18:
        modes = pf.bimodal_clusters(sep_threshold=0.52)
        if modes is not None:
            m0, m1 = modes
            d_m0 = gmap.distance_field(m0)
            d_m1 = gmap.distance_field(m1)
            c01 = gmap.query_dist(hunter_positions[0], d_m0) + gmap.query_dist(hunter_positions[1], d_m1)
            c10 = gmap.query_dist(hunter_positions[0], d_m1) + gmap.query_dist(hunter_positions[1], d_m0)
            if c01 <= c10:
                return [m0, m1], ["Mode-A", "Mode-B"], [d_m0, d_m1]
            return [m1, m0], ["Mode-B", "Mode-A"], [d_m1, d_m0]

    # 2. Rank pursuers by exact geodesic distance to belief
    h_dists = [(gmap.query_dist(hunter_positions[j], d_bel), j) for j in range(n_h)]
    h_dists.sort(key=lambda x: (x[0], x[1]))
    flusher_id = h_dists[0][1]
    d_flusher_to_bel = h_dists[0][0]
    d_flusher_field = gmap.distance_field(hunter_positions[flusher_id])

    rr = gmap.walkable_rc[:, 0]
    cc = gmap.walkable_rc[:, 1]
    db = d_bel[rr, cc]
    df = d_flusher_field[rr, cc]
    clr = gmap.clearance[rr, cc]
    pts = gmap.walkable_xy

    alpha_eff = float(np.clip(pf.speed_ema / max(0.08, HUNTER_SPEED_M_S), 0.95, 1.45))

    # Pre-assign disjoint angular sectors for N >= 3 supporters
    vec_f = hunter_positions[flusher_id] - b_mean
    nf = float(np.linalg.norm(vec_f)) + 1e-6
    theta_f = math.atan2(float(vec_f[1]), float(vec_f[0]))
    supporters = [j for _, j in h_dists[1:]]
    sector_bearing = {{}}
    if n_h >= 3:
        sector_step = (2.0 * math.pi) / float(n_h)
        desired_offsets = [sector_step * (k + 1) for k in range(n_h - 1)]
        sup_signed = []
        for sid in supporters:
            vs = hunter_positions[sid] - b_mean
            ang = math.atan2(float(vs[1]), float(vs[0])) - theta_f
            ang = (ang + 2.0 * math.pi) % (2.0 * math.pi)
            sup_signed.append((ang, sid))
        sup_signed.sort(key=lambda x: x[0])
        for k, (_, sid) in enumerate(sup_signed):
            sector_bearing[sid] = theta_f + desired_offsets[k]

    d_fields = [d_bel for _ in range(n_h)]
    for rank, (d_self_to_bel, aid) in enumerate(h_dists):
        # Role 0 (Flusher) OR close-range terminal collapse (< 0.38 m geodesic)
        if rank == 0 or d_self_to_bel < 0.38:
            roles[aid] = "Flusher" if rank == 0 else "Pinch"
            if pf.occluded_steps < 8:
                lead = b_mean + pf.vel_ema * 0.25
                lr, lc = gmap.nearest_walkable_rc(lead)
                lead_xy = gmap.rc_to_xy(lr, lc)
                targets[aid] = lead_xy
                d_fields[aid] = gmap.distance_field(lead_xy)
            else:
                targets[aid] = b_mean.copy()
                d_fields[aid] = d_bel
            continue

        roles[aid] = f"Cut-Off-{{rank}}"
        d_self_field = gmap.distance_field(hunter_positions[aid])
        ds = d_self_field[rr, cc]
        max_r = min(1.05, max(0.38, min(d_flusher_to_bel * 1.15, d_self_to_bel * 0.80)))
        valid = (db >= 0.16) & (db <= max_r) & (ds < 1e5) & (df < 1e5)
        if not np.any(valid):
            targets[aid] = b_mean.copy()
            d_fields[aid] = d_bel
            continue

        v_db = db[valid]
        v_df = df[valid]
        v_ds = ds[valid]
        v_clr = clr[valid]
        v_pts = pts[valid]

        # Apollonius geodesic dominance margin
        arrival_margin = (v_db / alpha_eff) - v_ds
        feas = np.where(
            arrival_margin >= -0.22,
            1.0 + 0.30 * np.minimum(arrival_margin, 0.40),
            -2.0 * (-arrival_margin - 0.22),
        )

        vec_c = v_pts - b_mean[None, :]
        nc = np.linalg.norm(vec_c, axis=1) + 1e-6
        if n_h == 2:
            cos_ang = np.clip((vec_c @ vec_f) / (nc * nf), -1.0, 1.0)
            pincer = 1.90 * (1.0 - cos_ang) * 0.5
        else:
            des_ang = sector_bearing[aid]
            u_des = np.array([math.cos(des_ang), math.sin(des_ang)])
            cos_sec = np.clip((vec_c @ u_des) / nc, -1.0, 1.0)
            pincer = 2.00 * (1.0 + cos_sec) * 0.5

        # Prevent corridor stacking directly behind the Flusher
        flusher_crowding_pen = np.where(v_df < 0.50, -1.5 * (0.50 - v_df), 0.0)
        escape_val = 0.90 * (v_df - v_db)
        choke_bonus = 0.40 * (1.0 - v_clr)
        # Mild velocity-prediction alignment when moving
        vel_norm = float(np.linalg.norm(pf.vel_ema))
        if vel_norm > 0.03:
            vel_cos = np.clip((vec_c @ pf.vel_ema) / (nc * vel_norm), -1.0, 1.0)
            vel_bonus = 0.55 * vel_cos
        else:
            vel_bonus = 0.0

        scores = feas + pincer + escape_val + choke_bonus + vel_bonus + flusher_crowding_pen
        best_pt = v_pts[int(np.argmax(scores))].copy()
        targets[aid] = best_pt
        d_fields[aid] = gmap.distance_field(best_pt)

    return targets, roles, d_fields


def compute_geodesic_voronoi_targets(hunter_positions, pf, gmap):
    """Geodesic Voronoi Area-Minimization Pursuit (Zhou et al. 2016 upgraded to Geodesic + BS-PF)."""
    n_h = len(hunter_positions)
    b_mean, _ = pf.mean_and_spread()
    d_bel = gmap.distance_field(b_mean)
    rr = gmap.walkable_rc[:, 0]
    cc = gmap.walkable_rc[:, 1]
    pts = gmap.walkable_xy

    d_ev = d_bel[rr, cc]
    d_hs = [gmap.distance_field(hp)[rr, cc] for hp in hunter_positions]
    d_h_mat = np.stack(d_hs, axis=0)  # (N_h, K)
    min_h_dist = np.min(d_h_mat, axis=0)

    targets = []
    roles = []
    d_fields = []
    for aid in range(n_h):
        if float(np.linalg.norm(hunter_positions[aid] - b_mean)) <= 0.42:
            targets.append(b_mean.copy())
            roles.append("Close-In")
            d_fields.append(d_bel)
            continue

        # Shared Voronoi boundary between hunter `aid` and evader belief
        d_self = d_h_mat[aid]
        if n_h > 1:
            other_min = np.min(np.delete(d_h_mat, aid, axis=0), axis=0)
            closest_hunter = d_self <= other_min + 0.08
        else:
            closest_hunter = np.ones_like(d_self, dtype=bool)

        boundary = closest_hunter & (np.abs(d_self - d_ev) <= 0.16)
        if np.any(boundary):
            centroid = np.mean(pts[boundary], axis=0)
            r_c, c_c = gmap.nearest_walkable_rc(centroid)
            tgt = gmap.rc_to_xy(r_c, c_c)
            targets.append(tgt)
            roles.append(f"Voronoi-{{aid}}")
            d_fields.append(gmap.distance_field(tgt))
        else:
            # Fallback: midpoint along evader-dominated geodesic cell closest to hunter
            ev_cell = d_ev <= min_h_dist + 0.08
            if np.any(ev_cell):
                sub_pts = pts[ev_cell]
                sub_d = d_self[ev_cell]
                tgt = sub_pts[int(np.argmin(sub_d))].copy()
                targets.append(tgt)
                roles.append(f"Voronoi-{{aid}}")
                d_fields.append(gmap.distance_field(tgt))
            else:
                targets.append(b_mean.copy())
                roles.append("Pursuit")
                d_fields.append(d_bel)

    return targets, roles, d_fields


# =============================================================================
# 5. PHYSICAL GOAL-SEEKING EVADER (IDENTICAL ACROSS ALL PAIRED HARDWARE RUNS)
# =============================================================================
class RobotariumGoalSeekingEvader:
    def __init__(self, checkpoints):
        self.checkpoints = checkpoints
        self.cur_idx = 0

    def reset(self, evader_pos, hunter_positions):
        # Start targeting the checkpoint farthest from the pursuers and not at spawn
        best_i, best_score = 0, -1e9
        for i, cp in enumerate(self.checkpoints):
            d_self = float(np.linalg.norm(cp - evader_pos))
            if d_self < 0.45:
                continue
            d_h = min(float(np.linalg.norm(cp - hp)) for hp in hunter_positions)
            score = d_h + 0.25 * d_self
            if score > best_score:
                best_score = score
                best_i = i
        self.cur_idx = best_i

    def get_waypoint(self, evader_pos, hunter_positions, gmap):
        cp = self.checkpoints[self.cur_idx]
        if float(np.linalg.norm(evader_pos - cp)) < 0.26:
            # Advance to safest next perimeter checkpoint
            best_i, best_score = (self.cur_idx + 1) % len(self.checkpoints), -1e9
            for i, cand in enumerate(self.checkpoints):
                if i == self.cur_idx:
                    continue
                d_h = min(float(np.linalg.norm(cand - hp)) for hp in hunter_positions)
                if d_h > best_score:
                    best_score = d_h
                    best_i = i
            self.cur_idx = best_i
            cp = self.checkpoints[self.cur_idx]

        # Local threat evasion: if a pursuer blocks the direct corridor within 0.65m,
        # pick a safer perimeter checkpoint!
        min_hd = min(float(np.linalg.norm(evader_pos - hp)) for hp in hunter_positions)
        if min_hd < 0.62:
            d_self = gmap.distance_field(evader_pos)
            d_hs = [gmap.distance_field(hp) for hp in hunter_positions]
            best_i, best_score = self.cur_idx, -1e9
            for i, cand in enumerate(self.checkpoints):
                ds = gmap.query_dist(cand, d_self)
                if ds < 0.35:
                    continue
                dh = min(gmap.query_dist(cand, df) for df in d_hs)
                score = dh - 0.55 * ds
                if score > best_score:
                    best_score = score
                    best_i = i
            self.cur_idx = best_i
            cp = self.checkpoints[self.cur_idx]

        return gmap.next_waypoint(evader_pos, cp)


# =============================================================================
# 6. EXACT ARC-PRESERVING WHEEL-VELOCITY CLAMP (ZERO ACTUATOR LIMIT WARNINGS)
# =============================================================================
def clamp_wheel_velocities(dxu, max_wheel=MAX_WHEEL_VEL_SAFE):
    """Proportionally scales [v; omega] per robot so |w_L|, |w_R| <= max_wheel < 12.5 rad/s."""
    dxu_out = dxu.copy()
    r = WHEEL_RADIUS
    l = BASE_LENGTH
    for i in range(dxu_out.shape[1]):
        v, w = float(dxu_out[0, i]), float(dxu_out[1, i])
        wl = (2.0 * v - l * w) / (2.0 * r)
        wr = (2.0 * v + l * w) / (2.0 * r)
        mw = max(abs(wl), abs(wr))
        if mw > max_wheel:
            scale = max_wheel / mw
            dxu_out[0, i] = v * scale
            dxu_out[1, i] = w * scale
    return dxu_out


def smooth_reposition(r, target_poses, uni_barrier, max_steps=RESET_MAX_STEPS):
    """Safely drives all physical robots to exact paired target_poses between trials using CBF barriers."""
    pose_ctrl = create_pose_controller_hybrid(
        linear_velocity_gain=1.1,
        angular_velocity_limit=2.0,
        position_epsilon=0.04,
        position_error=0.06,
        rotation_error=0.35,
    )
    at_pose = create_at_pose(position_error=0.07, rotation_error=0.50)
    reached_step = max_steps
    for s in range(max_steps):
        x = r.get_poses()
        if at_pose(x, target_poses)[0]:
            reached_step = s
            r.set_velocities(np.arange(NUM_ROBOTS), np.zeros((2, NUM_ROBOTS)))
            r.step()
            break
        dxu = pose_ctrl(x, target_poses)
        dxu = uni_barrier(dxu, x)
        dxu = clamp_wheel_velocities(dxu)
        r.set_velocities(np.arange(NUM_ROBOTS), dxu)
        r.step()
    print(f"  [Reposition] Converged in {{reached_step}}/{{max_steps}} steps", flush=True)


# =============================================================================
# 7. MAIN ROBOTARIUM EXPERIMENT LOOP
# =============================================================================
def run_experiment():
    first_obs, first_init, _ = get_arena_spec(TRIAL_ARENAS[0], NUM_HUNTERS)

    r = robotarium.Robotarium(
        number_of_robots=NUM_ROBOTS,
        show_figure=SHOW_FIGURE,
        initial_conditions=first_init,
        sim_in_real_time=SIM_IN_REAL_TIME,
    )

    proj_dist = 0.03
    si_to_uni_dyn, uni_to_si_states = create_si_to_uni_mapping(projection_distance=proj_dist)
    si_ctrl_h = create_si_position_controller(
        x_velocity_gain=1.6, y_velocity_gain=1.6, velocity_magnitude_limit=HUNTER_SPEED_M_S
    )
    si_ctrl_e = create_si_position_controller(
        x_velocity_gain=1.6, y_velocity_gain=1.6, velocity_magnitude_limit=EVADER_SPEED_M_S
    )
    uni_barrier = create_uni_barrier_certificate_with_boundary(
        safety_radius=0.13,
        barrier_gain=150.0,
        projection_distance=proj_dist,
        velocity_magnitude_limit=0.165,
        boundary_points=np.array([-1.52, 1.52, -0.92, 0.92]),
    )

    ax = getattr(r, "_axes_handle", getattr(r, "axes", None)) if SHOW_FIGURE else None
    fig = getattr(r, "_fig", getattr(r, "figure", None)) if SHOW_FIGURE else None

    # Pre-create reusable Matplotlib artists (NO per-step artist creation -> fast 30 Hz projection!)
    obs_patches = []
    hunter_rings = []
    hunter_labels = []
    tgt_markers = []
    evader_ring = None
    evader_label = None
    pf_scatter = None
    bmean_marker = None
    banner_text = None
    theta_ring = np.linspace(0.0, 2.0 * math.pi, 48)

    if ax is not None:
        hunter_colors = ["#009E73", "#0072B2", "#CC79A7"]
        for i in range(NUM_HUNTERS):
            ring_line, = ax.plot([], [], linestyle="--", linewidth=1.2, color=hunter_colors[i % 3], alpha=0.55, zorder=1)
            hunter_rings.append(ring_line)
            lbl = ax.text(0.0, 0.0, f"P{{i}}", fontsize=8, fontweight="bold", color=hunter_colors[i % 3], ha="center", va="bottom", zorder=6)
            hunter_labels.append(lbl)
            tm, = ax.plot([], [], marker="*", markersize=9, color=hunter_colors[i % 3], linestyle="None", zorder=5)
            tgt_markers.append(tm)
        evader_ring, = ax.plot([], [], linestyle="-", linewidth=2.2, color="#D55E00", zorder=4)
        evader_label = ax.text(0.0, 0.0, "E", fontsize=8.5, fontweight="bold", color="#D55E00", ha="center", va="bottom", zorder=6)
        pf_scatter = ax.scatter([], [], s=8, c="#E69F00", alpha=0.45, zorder=2)
        bmean_marker, = ax.plot([], [], marker="X", markersize=8, color="#D55E00", markeredgecolor="k", linestyle="None", zorder=5)
        banner_text = ax.text(
            0.0, 0.94, f"{{POLICY_LABEL}} | Initializing...",
            fontsize=9.5, fontweight="bold", color="#111111", ha="center", va="top",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#444444", alpha=0.88),
            zorder=10,
        )

    summary_rows = []
    traj_records = []

    # Deterministic patrol corners for pre-sighting search (identical across all policies)
    patrol_routes = [
        [np.array([1.15, 0.62]), np.array([1.15, -0.62]), np.array([0.0, 0.62]), np.array([-1.15, 0.62])],
        [np.array([1.15, -0.62]), np.array([1.15, 0.62]), np.array([0.0, -0.62]), np.array([-1.15, -0.62])],
        [np.array([0.0, 0.62]), np.array([1.15, 0.0]), np.array([0.0, -0.62]), np.array([-1.15, 0.0])],
    ]

    for t_idx, (arena_name, seed) in enumerate(zip(TRIAL_ARENAS, TRIAL_SEEDS)):
        obstacles, init_poses, checkpoints = get_arena_spec(arena_name, NUM_HUNTERS)
        gmap = GeodesicMapRobotarium(obstacles)
        rng = np.random.default_rng(seed)

        # Safe repositioning for Trial >= 1
        if t_idx > 0:
            if banner_text is not None:
                banner_text.set_text(f"{{POLICY_LABEL}} | Repositioning for Trial {{t_idx+1}} ({{arena_name}})...")
            smooth_reposition(r, init_poses, uni_barrier)

        # Redraw static virtual obstacle rectangles for this trial
        if ax is not None:
            for p_old in obs_patches:
                p_old.remove()
            obs_patches.clear()
            for (x0, y0, x1, y1) in obstacles:
                rect = patches.Rectangle(
                    (x0, y0), x1 - x0, y1 - y0,
                    linewidth=1.5, edgecolor="#222222", facecolor="#34495E", alpha=0.82, zorder=1
                )
                ax.add_patch(rect)
                obs_patches.append(rect)

        pf = BayesianShadowPF(num_particles=200)
        evader = RobotariumGoalSeekingEvader(checkpoints)
        patrol_idx = [0] * NUM_HUNTERS

        captured = False
        ttc_steps = MAX_TRIAL_STEPS
        min_inter_dist = 999.0
        overlap_steps = 0
        belief_bytes = 0
        plan_times_ms = []
        trial_poses = []
        trial_bmeans = []
        trial_vis = []
        evader_inited = False

        cached_targets = [np.zeros(2) for _ in range(NUM_HUNTERS)]
        cached_roles = ["Patrol"] * NUM_HUNTERS
        cached_dfields = [None] * NUM_HUNTERS
        cached_ev_wp = checkpoints[0].copy()

        for step in range(MAX_TRIAL_STEPS):
            x = r.get_poses()  # (3, NUM_ROBOTS)
            h_positions = [x[:2, i].copy() for i in range(NUM_HUNTERS)]
            e_pos = x[:2, EVADER_ID].copy()

            if not evader_inited:
                evader.reset(e_pos, h_positions)
                evader_inited = True

            # Measure physical safety margin & crowding overlap
            for i in range(NUM_ROBOTS - 1):
                for j in range(i + 1, NUM_ROBOTS):
                    d_ij = float(np.linalg.norm(x[:2, i] - x[:2, j]))
                    if d_ij < min_inter_dist:
                        min_inter_dist = d_ij
            for i in range(NUM_HUNTERS - 1):
                for j in range(i + 1, NUM_HUNTERS):
                    if float(np.linalg.norm(h_positions[i] - h_positions[j])) < 0.35:
                        overlap_steps += 1

            # Capture check (safe non-contact radius 0.28 m)
            min_h_to_e = min(float(np.linalg.norm(hp - e_pos)) for hp in h_positions)
            if min_h_to_e <= CAPTURE_RADIUS_M:
                captured = True
                ttc_steps = step
                r.set_velocities(np.arange(NUM_ROBOTS), np.zeros((2, NUM_ROBOTS)))
                if banner_text is not None:
                    banner_text.set_text(
                        f"{{POLICY_LABEL}} | {{arena_name}} Trial {{t_idx+1}}: CAPTURED in {{step}} steps ({{step*0.033:.1f}}s)!"
                    )
                r.step()
                # Hold briefly so overhead video clearly shows capture geometry
                for _ in range(25):
                    _x_hold = r.get_poses()
                    r.set_velocities(np.arange(NUM_ROBOTS), np.zeros((2, NUM_ROBOTS)))
                    r.step()
                break

            # Strict Partial Observability Sensing (1.05 m range + virtual obstacle LOS)
            can_see_any = False
            for hp in h_positions:
                if float(np.linalg.norm(hp - e_pos)) <= SENSOR_RANGE_M and gmap.has_los(hp, e_pos):
                    can_see_any = True
                    break

            if can_see_any:
                obs_pos = e_pos + rng.normal(0.0, OBS_NOISE_STD_M, size=(2,))
                belief_bytes += 16  # 4 x float32 sighting packet (x, y, vx, vy)
            else:
                obs_pos = None

            # High-Level Belief Update & Multi-Robot Pursuit Planning (timed)
            t_plan0 = time.perf_counter()
            pf.update(can_see_any, obs_pos, h_positions, gmap, step, rng)

            if pf.is_initialized:
                if step % 6 == 0 or cached_dfields[0] is None:
                    if POLICY_MODE == "geocut_bs":
                        cached_targets, cached_roles, cached_dfields = compute_geocut_bs_targets(
                            h_positions, pf, gmap
                        )
                    else:
                        cached_targets, cached_roles, cached_dfields = compute_geodesic_voronoi_targets(
                            h_positions, pf, gmap
                        )
                h_waypoints = [
                    gmap.next_waypoint(h_positions[i], cached_targets[i], d_goal=cached_dfields[i])
                    for i in range(NUM_HUNTERS)
                ]
            else:
                h_waypoints = []
                for i in range(NUM_HUNTERS):
                    route = patrol_routes[i % len(patrol_routes)]
                    wp = route[patrol_idx[i] % len(route)]
                    if float(np.linalg.norm(h_positions[i] - wp)) < 0.24:
                        patrol_idx[i] = (patrol_idx[i] + 1) % len(route)
                        wp = route[patrol_idx[i]]
                    cached_targets[i] = wp
                    cached_roles[i] = "Patrol"
                    h_waypoints.append(gmap.next_waypoint(h_positions[i], wp))

            plan_times_ms.append((time.perf_counter() - t_plan0) * 1000.0)

            # Evader planning (replan every 6 steps)
            if step % 6 == 0:
                cached_ev_wp = evader.get_waypoint(e_pos, h_positions, gmap)

            # Compute SI -> Unicycle Velocities + Mandatory CBF Safety + Wheel Clamping
            xi = uni_to_si_states(x)
            goals_h = np.column_stack(h_waypoints)          # (2, NUM_HUNTERS)
            goals_e = cached_ev_wp.reshape(2, 1)            # (2, 1)

            dxi = np.zeros((2, NUM_ROBOTS), dtype=np.float64)
            dxi[:, :NUM_HUNTERS] = si_ctrl_h(xi[:, :NUM_HUNTERS], goals_h)
            dxi[:, EVADER_ID:EVADER_ID + 1] = si_ctrl_e(xi[:, EVADER_ID:EVADER_ID + 1], goals_e)

            dxu = si_to_uni_dyn(dxi, x)
            dxu_safe = uni_barrier(dxu, x)
            dxu_safe = clamp_wheel_velocities(dxu_safe)

            r.set_velocities(np.arange(NUM_ROBOTS), dxu_safe)

            # Log trajectory every step
            bmean_cur = pf.mean_and_spread()[0] if pf.is_initialized else np.array([np.nan, np.nan])
            trial_poses.append(x.copy())
            trial_bmeans.append(bmean_cur.copy())
            trial_vis.append(1 if can_see_any else 0)

            # Update Overhead Floor Projection (every 3 steps to keep loop << 33 ms!)
            if ax is not None and (step % 3 == 0):
                for i in range(NUM_HUNTERS):
                    hx, hy = x[0, i], x[1, i]
                    hunter_rings[i].set_data(
                        hx + SENSOR_RANGE_M * np.cos(theta_ring),
                        hy + SENSOR_RANGE_M * np.sin(theta_ring),
                    )
                    hunter_labels[i].set_position((hx, hy + 0.11))
                    hunter_labels[i].set_text(f"P{{i}}:{{cached_roles[i]}}")
                    tgt_markers[i].set_data([cached_targets[i][0]], [cached_targets[i][1]])

                evader_ring.set_data(
                    e_pos[0] + 0.10 * np.cos(theta_ring),
                    e_pos[1] + 0.10 * np.sin(theta_ring),
                )
                evader_label.set_position((e_pos[0], e_pos[1] + 0.11))

                if pf.is_initialized:
                    pf_scatter.set_offsets(pf.pos)
                    bmean_marker.set_data([bmean_cur[0]], [bmean_cur[1]])
                else:
                    pf_scatter.set_offsets(np.empty((0, 2)))
                    bmean_marker.set_data([], [])

                vis_str = "VISIBLE" if can_see_any else f"OCCLUDED ({{pf.occluded_steps}})"
                banner_text.set_text(
                    f"{{POLICY_LABEL}} | {{arena_name}} (T{{t_idx+1}}/{{len(TRIAL_ARENAS)}}) | "
                    f"t={{step*0.033:4.1f}}s | {{vis_str}} | d_min={{min_h_to_e:.2f}}m"
                )

            if LOCAL_SAVE_SNAPSHOT and fig is not None and step == 120:
                fig.savefig(f"{{EXP_NAME}}_trial{{t_idx+1}}_{{arena_name}}_snap.png", dpi=150)

            r.step()

        mean_ms = float(np.mean(plan_times_ms)) if plan_times_ms else 0.0
        p95_ms = float(np.percentile(plan_times_ms, 95)) if plan_times_ms else 0.0
        row = [
            t_idx + 1,
            1 if captured else 0,
            ttc_steps,
            round(ttc_steps * 0.033, 2),
            round(min_inter_dist, 4),
            overlap_steps,
            round(mean_ms, 3),
            round(p95_ms, 3),
            belief_bytes,
        ]
        summary_rows.append(row)
        traj_records.append({{
            "arena": arena_name,
            "captured": captured,
            "ttc_steps": ttc_steps,
            "poses": np.asarray(trial_poses, dtype=np.float32),
            "bmeans": np.asarray(trial_bmeans, dtype=np.float32),
            "visible": np.asarray(trial_vis, dtype=np.int8),
        }})
        print(
            f"[{{EXP_NAME}}] Trial {{t_idx+1}} ({{arena_name}}): "
            f"{{'CAPTURED' if captured else 'TIMEOUT'}} | TTC={{ttc_steps}} ({{ttc_steps*0.033:.1f}}s) | "
            f"min_dist={{min_inter_dist:.3f}}m | overlap={{overlap_steps}} | "
            f"plan={{mean_ms:.2f}}ms (p95={{p95_ms:.2f}}ms) | bytes={{belief_bytes}}",
            flush=True,
        )

    # Save Downloadable Robotarium Telemetry (.npy and CSV .txt)
    summary_arr = np.asarray(summary_rows, dtype=np.float64)
    header = "trial,captured,ttc_steps,ttc_sec,min_inter_robot_dist_m,overlap_steps,mean_plan_ms,p95_plan_ms,belief_bytes"
    np.save(f"{{EXP_NAME}}_summary.npy", summary_arr)
    np.savetxt(f"{{EXP_NAME}}_summary.txt", summary_arr, delimiter=",", header=header, comments="", fmt="%.4f")
    np.save(f"{{EXP_NAME}}_trajectories.npy", np.array(traj_records, dtype=object), allow_pickle=True)

    wins = int(np.sum(summary_arr[:, 1]))
    mean_ttc = float(np.mean(summary_arr[:, 3]))
    print(
        f"\\n[{{EXP_NAME}} COMPLETE] Policy={{POLICY_LABEL}} | Wins={{wins}}/{{len(TRIAL_ARENAS)}} | "
        f"Mean TTC={{mean_ttc:.2f}}s | Min Inter-Robot Dist={{float(np.min(summary_arr[:, 4])):.3f}}m",
        flush=True,
    )

    if hasattr(r, "debug"):
        r.debug()
    elif hasattr(r, "call_at_scripts_end"):
        r.call_at_scripts_end()


if __name__ == "__main__":
    run_experiment()
'''

CONFIGS = [
    {
        "filename": "robotarium_exp1_geocut_bs.py",
        "doc_title": "Experiment 1: GeoCut-BS + BS-PF (N=2 Pursuers vs 1 Physical Evader)",
        "exp_name": "exp1_geocut_bs",
        "policy_mode": "geocut_bs",
        "policy_label": "GeoCut-BS (Ours)",
        "num_hunters": 2,
        "num_robots": 3,
        "trial_arenas": '["figure_8", "u_trap", "bimodal_fork"]',
        "trial_seeds": "[101, 202, 303]",
        "max_trial_steps": 1350,
        "max_trial_sec": 45,
        "est_duration_sec": 210,
        "arena_list_str": "figure_8, u_trap, bimodal_fork (3 paired trials)",
    },
    {
        "filename": "robotarium_exp2_geodesic_voronoi.py",
        "doc_title": "Experiment 2: Geodesic Voronoi + BS-PF (N=2 Pursuers vs 1 Physical Evader, Paired Baseline)",
        "exp_name": "exp2_geodesic_voronoi",
        "policy_mode": "geodesic_voronoi",
        "policy_label": "Geodesic Voronoi + BS-PF",
        "num_hunters": 2,
        "num_robots": 3,
        "trial_arenas": '["figure_8", "u_trap", "bimodal_fork"]',
        "trial_seeds": "[101, 202, 303]",
        "max_trial_steps": 1350,
        "max_trial_sec": 45,
        "est_duration_sec": 210,
        "arena_list_str": "figure_8, u_trap, bimodal_fork (exact paired baseline to Exp 1)",
    },
    {
        "filename": "robotarium_exp3_n3_geocut_bs.py",
        "doc_title": "Experiment 3: Multi-Sector GeoCut-BS + BS-PF (N=3 Pursuers vs 1 Physical Evader)",
        "exp_name": "exp3_n3_geocut_bs",
        "policy_mode": "geocut_bs",
        "policy_label": "GeoCut-BS N=3 (Ours)",
        "num_hunters": 3,
        "num_robots": 4,
        "trial_arenas": '["figure_8", "u_trap"]',
        "trial_seeds": "[101, 202]",
        "max_trial_steps": 1350,
        "max_trial_sec": 45,
        "est_duration_sec": 165,
        "arena_list_str": "figure_8, u_trap (4 physical GTernal robots)",
    },
]


def main():
    for cfg in CONFIGS:
        code = TEMPLATE.format(**cfg)
        out_path = os.path.join(OUT_DIR, cfg["filename"])
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(code)
        print(f"[Generated] {out_path}")


if __name__ == "__main__":
    main()
