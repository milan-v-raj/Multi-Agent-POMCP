"""
High-Fidelity Continuous Multi-Body Robotics Simulation Environment for Deep-POMCP
Powered by MuJoCo (Multi-Joint Dynamics with Contact).

Replaces 2D heuristic collision handling with:
  1. Continuous 3D rigid-body contact mechanics & Coulomb friction
  2. Viscous velocity damping & torque-bounded motor actuators
  3. Continuous 3D optical Line-of-Sight (LOS) raycasting via `mj_ray`
  4. Photorealistic 3D off-screen rendering via `mujoco.Renderer`
  5. 100% API parity with `PursuitEvasionEnv` for drop-in policy evaluation
"""

import math
import random
from typing import Dict, List, Tuple, Optional, Any, Union
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

from .scenarios import Obstacle, ScenarioConfig, ScenarioGenerator
from .evaders import BaseEvader, SmartRaycastEvader, DeceptiveFeintingEvader
from .core_env import ParticleFilterInternal


class MujocoPursuitEvasionEnv(gym.Env):
    """
    Standardized Gymnasium environment for Multi-Agent Pursuit-Evasion
    simulated inside the MuJoCo physics engine.
    """
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    # Scaling: 800 px x 600 px mapped to 8.0 m x 6.0 m in MuJoCo space
    # (Center of arena at (0, 0), x in [-4.0, +4.0], y in [-3.0, +3.0])
    SCALE = 0.01  # 1 px = 0.01 meters

    # Non-Holonomic Unicycle Kinematic Parameters
    K_YAW = 4.5       # Proportional yaw steering gain
    D_YAW = 0.6       # Derivative yaw damping gain
    TAU_MAX = 2.5     # Maximum steering torque (N*m)
    OMEGA_MAX = 3.5   # Maximum angular yaw rate (rad/s ≈ 200 deg/s)
    FORCE_MAG = 8.5   # Longitudinal forward force (N)
    FORCE_MAG_EVADER = 10.5 # Agile evader forward force (N)

    ACTION_VECTORS = [
        np.array([0.0,  FORCE_MAG], dtype=np.float32),  # 0: UP (in Pygame y is down, in MuJoCo y is up)
        np.array([0.0, -FORCE_MAG], dtype=np.float32),  # 1: DOWN
        np.array([-FORCE_MAG, 0.0], dtype=np.float32),  # 2: LEFT
        np.array([ FORCE_MAG, 0.0], dtype=np.float32),  # 3: RIGHT
        np.array([0.0, 0.0], dtype=np.float32)          # 4: WAIT
    ]

    def __init__(
        self,
        config: Optional[ScenarioConfig] = None,
        evader_policy: Optional[BaseEvader] = None,
        render_mode: Optional[str] = None,
        physics_substeps: int = 8,
        comm_mode: str = "belief_plus_intention",
        comm_dropout: float = 0.0,
        comm_latency_steps: int = 0,
        comm_range_px: Optional[float] = None,
        obs_noise_std: float = 1.0,
        friction_scale: float = 1.0,
        yaw_damping_scale: float = 1.0,
        sensor_range_px: Optional[float] = None
    ):
        super().__init__()
        self.config = config if config is not None else ScenarioConfig()
        self.render_mode = render_mode
        self.evader_policy = evader_policy if evader_policy is not None else SmartRaycastEvader()
        self.physics_substeps = physics_substeps
        self.dt_step = self.physics_substeps * 0.005  # 0.040s (25 Hz control loop)

        # Decentralized communication & sim-to-real randomization settings
        self.comm_mode = comm_mode
        self.comm_dropout = float(np.clip(comm_dropout, 0.0, 1.0))
        self.comm_latency_steps = max(0, int(comm_latency_steps))
        self.comm_range_px = comm_range_px
        self.obs_noise_std = float(max(0.0, obs_noise_std))
        self.friction_scale = float(max(0.1, friction_scale))
        self.yaw_damping_scale = float(max(0.1, yaw_damping_scale))
        self.sensor_range_px = float(sensor_range_px) if sensor_range_px is not None else None

        self.width = self.config.width
        self.height = self.config.height
        self.num_hunters = self.config.num_hunters
        self.max_steps = self.config.max_steps
        self.capture_radius = self.config.capture_radius  # 35 px -> 0.35m

        self.max_speed_hunter = 5.0
        self.max_speed_evader = 7.0 * self.config.evader_speed_mult

        self.rng = random.Random()
        self.np_rng = np.random.default_rng()

        self.obstacles: List[Obstacle] = []
        # Decentralized per-agent particle filters
        self.pfs: List[ParticleFilterInternal] = [
            ParticleFilterInternal(num_particles=200, width=self.width, height=self.height)
            for _ in range(self.num_hunters)
        ]
        self.can_see_agents = [False] * self.num_hunters
        self.can_see_global = False
        self.last_seen_steps = [0] * self.num_hunters
        self.last_seen_step = 0
        self.current_step = 0
        self._sighting_queues: List[List[Tuple[int, np.ndarray, np.ndarray]]] = [
            [] for _ in range(self.num_hunters)
        ]
        self.bytes_transmitted_belief: int = 0
        self.sighting_packets_sent: int = 0
        self.sighting_packets_dropped: int = 0

        # MuJoCo Engine Objects
        self.model: Optional[mujoco.MjModel] = None
        self.data: Optional[mujoco.MjData] = None
        self.renderer: Optional[mujoco.Renderer] = None

        obs_dim = 4 + (4 * (self.num_hunters - 1)) + 7 + 121
        self.action_space = spaces.Dict({
            f"agent_{i}": spaces.Discrete(len(self.ACTION_VECTORS))
            for i in range(self.num_hunters)
        })
        self.observation_space = spaces.Dict({
            f"agent_{i}": spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
            for i in range(self.num_hunters)
        })

    def _px_to_m(self, pos_px: np.ndarray) -> np.ndarray:
        """Converts [0, 800] x [0, 600] Pygame coords to [-4.0, 4.0] x [-3.0, 3.0] MuJoCo coords."""
        x_m = (pos_px[0] - self.width / 2.0) * self.SCALE
        y_m = -(pos_px[1] - self.height / 2.0) * self.SCALE  # Invert Y so up is positive
        return np.array([x_m, y_m], dtype=np.float64)

    def _m_to_px(self, pos_m: np.ndarray) -> np.ndarray:
        """Converts [-4.0, 4.0] x [-3.0, 3.0] MuJoCo coords to [0, 800] x [0, 600] Pygame coords."""
        px_x = (pos_m[0] / self.SCALE) + self.width / 2.0
        px_y = (-pos_m[1] / self.SCALE) + self.height / 2.0
        return np.array([px_x, px_y], dtype=np.float32)

    def _build_mujoco_xml(
        self,
        obstacles: List[Obstacle],
        h_spawns: List[np.ndarray],
        e_spawn: np.ndarray
    ) -> str:
        """Generates dynamic continuous 3D physics arena XML for MuJoCo."""
        half_w = (self.width / 2.0) * self.SCALE
        half_h = (self.height / 2.0) * self.SCALE
        wall_thick = 0.15
        wall_h = 0.50

        xml_lines = [
            "<mujoco model='deep_pomcp_arena'>",
            "  <option timestep='0.005' gravity='0 0 -9.81' iterations='50'/>",
            "  <visual>",
            "    <global offwidth='960' offheight='720'/>",
            "  </visual>",
            "  <asset>",
            "    <texture name='grid' type='2d' builtin='checker' width='512' height='512' rgb1='0.12 0.16 0.22' rgb2='0.16 0.21 0.28'/>",
            "    <material name='grid_mat' texture='grid' texrepeat='8 6' reflectance='0.15'/>",
            "    <material name='wall_mat' rgba='0.28 0.35 0.45 1.0' reflectance='0.2'/>",
            "    <material name='obs_mat' rgba='0.40 0.48 0.58 1.0' reflectance='0.1'/>",
            "    <material name='wheel_mat' rgba='0.12 0.12 0.12 1.0'/>",
            "  </asset>",
            "  <worldbody>",
            "    <light diffuse='0.9 0.9 0.9' dir='0 0 -1' pos='0 0 6.0'/>",
            "    <camera name='overhead' pos='0 -0.2 9.2' zaxis='0 0 1' fovy='54'/>",
            "    <camera name='perspective' pos='0 -5.8 5.6' xyaxes='1 0 0 0 0.7 0.7' fovy='58'/>",
            "    <!-- Floor -->",
            f"    <geom name='floor' type='plane' size='{half_w} {half_h} 0.1' material='grid_mat'/>",
            "    <!-- Boundary Walls -->",
            f"    <geom name='wall_n' type='box' pos='0 {half_h + wall_thick} {wall_h/2}' size='{half_w + wall_thick*2} {wall_thick} {wall_h/2}' material='wall_mat'/>",
            f"    <geom name='wall_s' type='box' pos='0 {-half_h - wall_thick} {wall_h/2}' size='{half_w + wall_thick*2} {wall_thick} {wall_h/2}' material='wall_mat'/>",
            f"    <geom name='wall_w' type='box' pos='{-half_w - wall_thick} 0 {wall_h/2}' size='{wall_thick} {half_h} {wall_h/2}' material='wall_mat'/>",
            f"    <geom name='wall_e' type='box' pos='{half_w + wall_thick} 0 {wall_h/2}' size='{wall_thick} {half_h} {wall_h/2}' material='wall_mat'/>",
        ]

        # Add 3D Box Obstacles
        for idx, obs in enumerate(obstacles):
            obs_cx_px = obs.x + obs.width / 2.0
            obs_cy_px = obs.y + obs.height / 2.0
            obs_pos_m = self._px_to_m(np.array([obs_cx_px, obs_cy_px]))
            obs_size_m = np.array([obs.width / 2.0, obs.height / 2.0]) * self.SCALE
            xml_lines.append(
                f"    <geom name='obs_{idx}' type='box' pos='{obs_pos_m[0]:.3f} {obs_pos_m[1]:.3f} {wall_h/2}' "
                f"size='{obs_size_m[0]:.3f} {obs_size_m[1]:.3f} {wall_h/2}' material='obs_mat'/>"
            )

        # Add Pursuer Robots (Hunters) - Non-Holonomic Differential Drive
        hunter_colors = ["0.22 0.52 0.95 1.0", "0.10 0.78 0.85 1.0", "0.55 0.35 0.90 1.0"]
        h_fric = 0.8 * self.friction_scale
        h_yaw_damp = 0.8 * self.yaw_damping_scale
        for i in range(self.num_hunters):
            h_m = self._px_to_m(h_spawns[i])
            c_rgba = hunter_colors[i % len(hunter_colors)]
            xml_lines.extend([
                f"    <body name='hunter_{i}' pos='{h_m[0]:.3f} {h_m[1]:.3f} 0.12'>",
                f"      <joint name='h{i}_x' type='slide' axis='1 0 0' damping='1.2'/>",
                f"      <joint name='h{i}_y' type='slide' axis='0 1 0' damping='1.2'/>",
                f"      <joint name='h{i}_yaw' type='hinge' axis='0 0 1' damping='{h_yaw_damp:.3f}'/>",
                f"      <geom name='h{i}_geom' type='cylinder' size='0.14 0.07' mass='1.2' rgba='{c_rgba}' friction='{h_fric:.3f} 0.1 0.1'/>",
                f"      <geom name='h{i}_dome' type='sphere' size='0.07' pos='0 0 0.07' mass='0.05' rgba='0.95 0.95 0.95 1.0'/>",
                f"      <geom name='h{i}_nose' type='box' size='0.06 0.035 0.02' pos='0.12 0 0.04' mass='0.02' rgba='0.95 0.95 0.20 1.0'/>",
                f"      <geom name='h{i}_wleft' type='cylinder' size='0.05 0.02' pos='0 0.13 -0.02' zaxis='0 1 0' material='wheel_mat' mass='0.1'/>",
                f"      <geom name='h{i}_wright' type='cylinder' size='0.05 0.02' pos='0 -0.13 -0.02' zaxis='0 1 0' material='wheel_mat' mass='0.1'/>",
                f"      <geom name='h{i}_caster' type='sphere' size='0.03' pos='-0.10 0 -0.04' material='wheel_mat' mass='0.02'/>",
                "    </body>"
            ])

        # Add Evader Robot - Non-Holonomic Differential Drive
        e_m = self._px_to_m(e_spawn)
        xml_lines.extend([
            f"    <body name='evader' pos='{e_m[0]:.3f} {e_m[1]:.3f} 0.12'>",
            "      <joint name='evader_x' type='slide' axis='1 0 0' damping='1.2'/>",
            "      <joint name='evader_y' type='slide' axis='0 1 0' damping='1.2'/>",
            "      <joint name='evader_yaw' type='hinge' axis='0 0 1' damping='0.8'/>",
            "      <geom name='evader_geom' type='cylinder' size='0.14 0.07' mass='1.0' rgba='0.92 0.25 0.25 1.0' friction='0.8 0.1 0.1'/>",
            "      <geom name='evader_dome' type='sphere' size='0.07' pos='0 0 0.07' mass='0.05' rgba='0.95 0.85 0.20 1.0'/>",
            "      <geom name='evader_nose' type='box' size='0.06 0.035 0.02' pos='0.12 0 0.04' mass='0.02' rgba='0.15 0.15 0.15 1.0'/>",
            "      <geom name='evader_wleft' type='cylinder' size='0.05 0.02' pos='0 0.13 -0.02' zaxis='0 1 0' material='wheel_mat' mass='0.1'/>",
            "      <geom name='evader_wright' type='cylinder' size='0.05 0.02' pos='0 -0.13 -0.02' zaxis='0 1 0' material='wheel_mat' mass='0.1'/>",
            "      <geom name='evader_caster' type='sphere' size='0.03' pos='-0.10 0 -0.04' material='wheel_mat' mass='0.02'/>",
            "    </body>"
        ])

        xml_lines.append("  </worldbody>")
        xml_lines.append("</mujoco>")

        return "\n".join(xml_lines)

    @property
    def pf(self) -> ParticleFilterInternal:
        """Backward-compatible alias to agent 0's particle filter."""
        return self.pfs[0]

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.rng.seed(seed)
            self.np_rng = np.random.default_rng(seed)

        self.current_step = 0
        self.last_seen_step = 0
        self.last_seen_steps = [0] * self.num_hunters
        self._sighting_queues = [[] for _ in range(self.num_hunters)]
        self.bytes_transmitted_belief = 0
        self.sighting_packets_sent = 0
        self.sighting_packets_dropped = 0

        # Generate scenario obstacles & spawns
        self.obstacles, h_spawns, e_spawn = ScenarioGenerator.generate(self.config, self.rng)
        self._build_occupancy_map()

        # Build & compile MuJoCo continuous physics model
        xml_str = self._build_mujoco_xml(self.obstacles, h_spawns, e_spawn)
        self.model = mujoco.MjModel.from_xml_string(xml_str)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

        if hasattr(self.evader_policy, "reset_state"):
            self.evader_policy.reset_state()

        for pf in self.pfs:
            pf.clear()
        self._update_sensing()

        if self.render_mode in ("rgb_array", "human"):
            self.renderer = mujoco.Renderer(self.model, 720, 960)

        observations = self._get_observations()
        info = self._get_info()
        return observations, info

    def step(
        self,
        actions: Dict[str, Union[int, np.ndarray]]
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float], Dict[str, bool], Dict[str, bool], Dict[str, Any]]:
        self.current_step += 1
        self.data.qfrc_applied[:] = 0.0

        # 1. Non-Holonomic Unicycle Kinematic Steering & Thrust for Hunters
        for i in range(self.num_hunters):
            act = actions.get(f"agent_{i}", 4)
            if isinstance(act, (int, np.integer)):
                # Convert discrete action index (0: UP, 1: DOWN, 2: LEFT, 3: RIGHT, 4: STAY)
                # Note: in Pygame Y is downward; in MuJoCo Y is upward.
                if act == 0:    target_phi =  math.pi / 2.0  # UP (+Y in MuJoCo)
                elif act == 1:  target_phi = -math.pi / 2.0  # DOWN (-Y in MuJoCo)
                elif act == 2:  target_phi =  math.pi         # LEFT (-X in MuJoCo)
                elif act == 3:  target_phi =  0.0             # RIGHT (+X in MuJoCo)
                else:           target_phi = None             # WAIT / IDLE
            else:
                fx = float(act[0])
                fy = -float(act[1])  # Convert Pygame down to MuJoCo up
                if math.hypot(fx, fy) > 1e-3:
                    target_phi = math.atan2(fy, fx)
                else:
                    target_phi = None

            h_th = float(self.data.qpos[i * 3 + 2])
            h_om = float(self.data.qvel[i * 3 + 2])

            if target_phi is not None:
                err_phi = (target_phi - h_th + math.pi) % (2.0 * math.pi) - math.pi
                tau_yaw = float(np.clip(self.K_YAW * err_phi - self.D_YAW * h_om, -self.TAU_MAX, self.TAU_MAX))
                align_cos = math.cos(err_phi)
                # Forward thrust scales with heading alignment (unicycle kinematics)
                f_fwd = float(self.FORCE_MAG * max(0.0, align_cos)) if abs(err_phi) < (math.pi * 0.6) else 0.0
            else:
                tau_yaw = float(-self.D_YAW * h_om)
                f_fwd = 0.0

            self.data.qfrc_applied[i * 3]     = f_fwd * math.cos(h_th)
            self.data.qfrc_applied[i * 3 + 1] = f_fwd * math.sin(h_th)
            self.data.qfrc_applied[i * 3 + 2] = tau_yaw

        # 2. Non-Holonomic Unicycle Steering & Thrust for Evader
        h_pos_px = [self._get_hunter_pos_px(i) for i in range(self.num_hunters)]
        e_pos_px = self._get_evader_pos_px()
        e_vel_px = self._get_evader_vel_px()

        e_force = self.evader_policy.get_action(
            e_pos_px, e_vel_px, h_pos_px, self.obstacles, self.width, self.height
        )
        efx = float(e_force[0])
        efy = -float(e_force[1])

        e_dof_idx = self.num_hunters * 3
        e_th = float(self.data.qpos[e_dof_idx + 2])
        e_om = float(self.data.qvel[e_dof_idx + 2])

        if math.hypot(efx, efy) > 1e-3:
            e_target_phi = math.atan2(efy, efx)
            e_err_phi = (e_target_phi - e_th + math.pi) % (2.0 * math.pi) - math.pi
            e_tau = float(np.clip(self.K_YAW * e_err_phi - self.D_YAW * e_om, -self.TAU_MAX, self.TAU_MAX))
            e_align = math.cos(e_err_phi)
            e_fwd = float(self.FORCE_MAG_EVADER * max(0.0, e_align)) if abs(e_err_phi) < (math.pi * 0.6) else 0.0
        else:
            e_tau = float(-self.D_YAW * e_om)
            e_fwd = 0.0

        self.data.qfrc_applied[e_dof_idx]     = e_fwd * math.cos(e_th)
        self.data.qfrc_applied[e_dof_idx + 1] = e_fwd * math.sin(e_th)
        self.data.qfrc_applied[e_dof_idx + 2] = e_tau

        # 3. Step MuJoCo Continuous Dynamics with Lateral No-Slip Tire Constraint
        v_max_hunter_m_s = (self.max_speed_hunter * self.SCALE) / self.dt_step
        v_max_evader_m_s = (self.max_speed_evader * self.SCALE) / self.dt_step

        for _ in range(self.physics_substeps):
            mujoco.mj_step(self.model, self.data)

            # Enforce non-holonomic zero-lateral-slip tire constraint for all agents
            for a in range(self.num_hunters + 1):
                idx = a * 3
                th = self.data.qpos[idx + 2]
                vx = self.data.qvel[idx]
                vy = self.data.qvel[idx + 1]
                omega = self.data.qvel[idx + 2]

                v_long = vx * math.cos(th) + vy * math.sin(th)
                v_lat = -vx * math.sin(th) + vy * math.cos(th)

                # Heavy lateral tire grip (zero sideways slipping)
                v_lat *= 0.04

                self.data.qvel[idx]     = v_long * math.cos(th) - v_lat * math.sin(th)
                self.data.qvel[idx + 1] = v_long * math.sin(th) + v_lat * math.cos(th)

                v_lim = v_max_hunter_m_s if a < self.num_hunters else v_max_evader_m_s
                cur_spd = math.hypot(self.data.qvel[idx], self.data.qvel[idx + 1])
                if cur_spd > v_lim:
                    sc = v_lim / cur_spd
                    self.data.qvel[idx]     *= sc
                    self.data.qvel[idx + 1] *= sc

                if abs(omega) > self.OMEGA_MAX:
                    self.data.qvel[idx + 2] = math.copysign(self.OMEGA_MAX, omega)

        # 4. Sensing & Continuous 3D Optical LOS Raycasts
        self._update_sensing()

        # 5. Check Termination Conditions (Continuous Contact / Distance Threshold)
        dists_to_evader = [
            float(np.linalg.norm(self._get_hunter_pos_px(i) - e_pos_px))
            for i in range(self.num_hunters)
        ]
        min_dist = min(dists_to_evader)
        captured = min_dist < self.capture_radius
        timeout = self.current_step >= self.max_steps

        terminated = {f"agent_{i}": captured for i in range(self.num_hunters)}
        terminated["__all__"] = captured
        truncated = {f"agent_{i}": timeout for i in range(self.num_hunters)}
        truncated["__all__"] = timeout

        # 6. Rewards, Observations, and Info
        wall_hits = [self._check_hunter_contact_wall(i) for i in range(self.num_hunters)]
        rewards = self._compute_rewards(min_dist, captured, wall_hits)

        observations = self._get_observations()
        info = self._get_info()
        info["captured"] = captured
        info["timeout"] = timeout
        info["min_dist_to_evader"] = min_dist
        info["wall_hits"] = sum(wall_hits)
        info["mujoco_contacts"] = int(self.data.ncon)

        return observations, rewards, terminated, truncated, info

    def _get_hunter_pos_px(self, agent_id: int) -> np.ndarray:
        m_pos = self.data.body(f"hunter_{agent_id}").xpos[:2]
        return self._m_to_px(m_pos)

    def _get_hunter_vel_px(self, agent_id: int) -> np.ndarray:
        vx_m_s = float(self.data.qvel[agent_id * 3])
        vy_m_s = float(self.data.qvel[agent_id * 3 + 1])
        vx_px = (vx_m_s * self.dt_step) / self.SCALE
        vy_px = -(vy_m_s * self.dt_step) / self.SCALE  # Invert Y for Pygame coordinate consistency
        return np.array([vx_px, vy_px], dtype=np.float32)

    def _get_hunter_heading(self, agent_id: int) -> float:
        return float(self.data.qpos[agent_id * 3 + 2])

    @property
    def evader_pos(self) -> np.ndarray:
        return self._get_evader_pos_px()

    @property
    def evader_vel(self) -> np.ndarray:
        return self._get_evader_vel_px()

    def _get_evader_pos_px(self) -> np.ndarray:
        m_pos = self.data.body("evader").xpos[:2]
        return self._m_to_px(m_pos)

    def _get_evader_vel_px(self) -> np.ndarray:
        e_idx = self.num_hunters * 3
        evx_m_s = float(self.data.qvel[e_idx])
        evy_m_s = float(self.data.qvel[e_idx + 1])
        evx_px = (evx_m_s * self.dt_step) / self.SCALE
        evy_px = -(evy_m_s * self.dt_step) / self.SCALE
        return np.array([evx_px, evy_px], dtype=np.float32)

    def _get_evader_heading(self) -> float:
        return float(self.data.qpos[self.num_hunters * 3 + 2])

    def _check_hunter_contact_wall(self, agent_id: int) -> bool:
        """Queries MuJoCo contact manifold for collision with obstacles or outer boundary."""
        h_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"hunter_{agent_id}")
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            body1 = self.model.geom_bodyid[con.geom1]
            body2 = self.model.geom_bodyid[con.geom2]
            if body1 == h_body_id or body2 == h_body_id:
                other_geom = con.geom2 if body1 == h_body_id else con.geom1
                other_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, other_geom)
                if other_name and (other_name.startswith("obs_") or other_name.startswith("wall_")):
                    return True
        return False

    def _update_sensing(self):
        """Executes exact 3D optical Line-of-Sight raycasts inside MuJoCo."""
        self.can_see_global = False
        e_pos_3d = self.data.body("evader").xpos.copy()

        for i in range(self.num_hunters):
            h_pos_3d = self.data.body(f"hunter_{i}").xpos.copy()
            ray_dir = e_pos_3d - h_pos_3d
            ray_len = float(np.linalg.norm(ray_dir))

            can_see = True
            if self.sensor_range_px is not None and ray_len > (self.sensor_range_px * self.SCALE):
                can_see = False
            elif ray_len > 1e-4:
                ray_unit = ray_dir / ray_len
                geom_id = np.zeros(1, dtype=np.int32)
                h_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"hunter_{i}")

                # Cast ray from hunter toward evader excluding own hunter body
                hit_dist = mujoco.mj_ray(
                    self.model, self.data, h_pos_3d, ray_unit,
                    None, True, h_body_id, geom_id
                )

                if hit_dist >= 0:
                    hit_geom_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id[0])
                    # If ray hit an obstacle or wall before reaching the evader (within 0.15m tolerance)
                    if hit_geom_name and (hit_geom_name.startswith("obs_") or hit_geom_name.startswith("wall_")):
                        if hit_dist < (ray_len - 0.12):
                            can_see = False

            self.can_see_agents[i] = can_see
            if can_see:
                self.can_see_global = True

        e_pos_px = self._get_evader_pos_px()
        e_vel_px = self._get_evader_vel_px()
        h_positions = [self._get_hunter_pos_px(i) for i in range(self.num_hunters)]
        share_beliefs = self.comm_mode in ("belief_only", "belief_plus_intention")

        if self.can_see_global:
            self.last_seen_step = self.current_step

        # Step 1: Local onboard sightings + optional wireless sighting broadcast
        local_obs: List[Optional[Tuple[np.ndarray, np.ndarray]]] = [None] * self.num_hunters
        for i in range(self.num_hunters):
            if self.can_see_agents[i]:
                obs = e_pos_px + self.np_rng.normal(0.0, self.obs_noise_std, size=2)
                vel_obs = e_vel_px + self.np_rng.normal(0.0, self.obs_noise_std * 0.15, size=2)
                local_obs[i] = (obs.astype(np.float32), vel_obs.astype(np.float32))
                if share_beliefs:
                    for j in range(self.num_hunters):
                        if j == i:
                            continue
                        if self.comm_range_px is not None:
                            if float(np.linalg.norm(h_positions[i] - h_positions[j])) > self.comm_range_px:
                                self.sighting_packets_dropped += 1
                                continue
                        # 16 bytes: 4 x float32 (obs_x, obs_y, vel_x, vel_y)
                        self.bytes_transmitted_belief += 16
                        self.sighting_packets_sent += 1
                        if self.comm_dropout > 0.0 and self.np_rng.random() < self.comm_dropout:
                            self.sighting_packets_dropped += 1
                            continue
                        deliver_step = self.current_step + self.comm_latency_steps
                        self._sighting_queues[j].append((deliver_step, obs.astype(np.float32), vel_obs.astype(np.float32)))

        # Step 2: Update each agent's own decentralized particle filter
        for i in range(self.num_hunters):
            pf_i = self.pfs[i]
            received_obs: List[Tuple[np.ndarray, np.ndarray]] = []
            if local_obs[i] is not None:
                received_obs.append(local_obs[i])

            if share_beliefs and self._sighting_queues[i]:
                remaining = []
                for deliver_step, rx_pos, rx_vel in self._sighting_queues[i]:
                    if deliver_step <= self.current_step:
                        received_obs.append((rx_pos, rx_vel))
                    else:
                        remaining.append((deliver_step, rx_pos, rx_vel))
                self._sighting_queues[i] = remaining

            if received_obs:
                self.last_seen_steps[i] = self.current_step
                # Fuse all received sightings for this tick (average position/velocity)
                obs_fused = np.mean([r[0] for r in received_obs], axis=0).astype(np.float32)
                vel_fused = np.mean([r[1] for r in received_obs], axis=0).astype(np.float32)
                if not pf_i.is_initialized:
                    pf_i.initialize(obs_fused, vel_fused, self.np_rng)
                else:
                    pf_i.update(obs_fused, vel_fused, self.np_rng)
            else:
                if pf_i.is_initialized:
                    if (self.current_step - self.last_seen_steps[i]) > 600:
                        pf_i.clear()
                    else:
                        pf_i.predict(self.obstacles, self.np_rng)

    def _build_occupancy_map(self):
        res = 10.0
        rows = int(self.height / res)
        cols = int(self.width / res)
        self.occupancy_map = np.zeros((rows, cols), dtype=np.float32)
        for obs in self.obstacles:
            r_min = max(0, int(obs.y / res))
            r_max = min(rows, int(math.ceil((obs.y + obs.height) / res)))
            c_min = max(0, int(obs.x / res))
            c_max = min(cols, int(math.ceil((obs.x + obs.width) / res)))
            self.occupancy_map[r_min:r_max, c_min:c_max] = 1.0

    def _get_local_occupancy_grid(self, pos_px: np.ndarray, grid_size: int = 11, res: float = 10.0) -> np.ndarray:
        rows, cols = self.occupancy_map.shape
        center_r = int(pos_px[1] / res)
        center_c = int(pos_px[0] / res)
        half = grid_size // 2

        r_start = center_r - half
        r_end = r_start + grid_size
        c_start = center_c - half
        c_end = c_start + grid_size

        subgrid = np.ones((grid_size, grid_size), dtype=np.float32)
        src_r_min = max(0, r_start)
        src_r_max = min(rows, r_end)
        src_c_min = max(0, c_start)
        src_c_max = min(cols, c_end)

        dst_r_min = src_r_min - r_start
        dst_r_max = dst_r_min + (src_r_max - src_r_min)
        dst_c_min = src_c_min - c_start
        dst_c_max = dst_c_min + (src_c_max - src_c_min)

        if src_r_max > src_r_min and src_c_max > src_c_min:
            subgrid[dst_r_min:dst_r_max, dst_c_min:dst_c_max] = self.occupancy_map[src_r_min:src_r_max, src_c_min:src_c_max]
        return subgrid.flatten()

    def _compute_rewards(self, min_dist: float, captured: bool, wall_hits: List[bool]) -> Dict[str, float]:
        rewards = {}
        for i in range(self.num_hunters):
            r = 0.0
            if captured:
                r += 500.0
            r -= 0.01 * (min_dist / 10.0)
            r -= 0.2
            if wall_hits[i]:
                r -= 10.0
            rewards[f"agent_{i}"] = float(r)
        rewards["__all__"] = float(sum(rewards.values()) / self.num_hunters)
        return rewards

    def _get_observations(self) -> Dict[str, np.ndarray]:
        h_positions = [self._get_hunter_pos_px(i) for i in range(self.num_hunters)]
        h_velocities = [self._get_hunter_vel_px(i) for i in range(self.num_hunters)]

        obs_dict = {}
        for i in range(self.num_hunters):
            b_mean, b_std, b_spread = self.pfs[i].get_belief_stats()
            blind_time_ratio = min(1.0, (self.current_step - self.last_seen_steps[i]) / 600.0)
            self_feat = [
                h_positions[i][0] / self.width,
                h_positions[i][1] / self.height,
                h_velocities[i][0] / self.max_speed_hunter,
                h_velocities[i][1] / self.max_speed_hunter
            ]
            team_feat = []
            for j in range(self.num_hunters):
                if i != j:
                    rel_pos = (h_positions[j] - h_positions[i]) / np.array([self.width, self.height])
                    rel_vel = (h_velocities[j] - h_velocities[i]) / self.max_speed_hunter
                    team_feat.extend([rel_pos[0], rel_pos[1], rel_vel[0], rel_vel[1]])

            belief_feat = [
                b_mean[0] / self.width,
                b_mean[1] / self.height,
                b_std[0] / self.width,
                b_std[1] / self.height,
                b_spread / 500.0,
                1.0 if self.can_see_agents[i] else 0.0,
                blind_time_ratio
            ]
            grid_feat = self._get_local_occupancy_grid(h_positions[i])
            full_vec = np.array(self_feat + team_feat + belief_feat + list(grid_feat), dtype=np.float32)
            obs_dict[f"agent_{i}"] = full_vec
        return obs_dict

    def get_particle_array(self, agent_id: int = 0) -> np.ndarray:
        pf_i = self.pfs[agent_id]
        norm_pos = pf_i.particles_pos / np.array([self.width, self.height], dtype=np.float32)
        norm_vel = pf_i.particles_vel / self.max_speed_evader
        return np.hstack([norm_pos, norm_vel]).astype(np.float32)

    def _get_info(self) -> Dict[str, Any]:
        b_mean, _, b_spread = self.pfs[0].get_belief_stats()
        h_positions = np.array([self._get_hunter_pos_px(i) for i in range(self.num_hunters)], dtype=np.float32)
        h_velocities = np.array([self._get_hunter_vel_px(i) for i in range(self.num_hunters)], dtype=np.float32)
        h_headings = [self._get_hunter_heading(i) for i in range(self.num_hunters)]

        agent_beliefs = []
        for i in range(self.num_hunters):
            bm_i, _, bs_i = self.pfs[i].get_belief_stats()
            agent_beliefs.append({
                "belief_mean": np.copy(bm_i) if self.pfs[i].is_initialized else None,
                "belief_spread": float(bs_i) if self.pfs[i].is_initialized else 0.0,
                "is_belief_active": bool(self.pfs[i].is_initialized),
                "can_see": bool(self.can_see_agents[i]),
                "last_seen_step": int(self.last_seen_steps[i]),
                "particles": self.get_particle_array(i) if self.pfs[i].is_initialized else None,
            })

        return {
            "current_step": self.current_step,
            "evader_ground_truth": np.copy(self._get_evader_pos_px()),
            "evader_heading": self._get_evader_heading(),
            "hunter_headings": h_headings,
            "belief_mean": np.copy(b_mean) if self.pfs[0].is_initialized else None,
            "belief_spread": b_spread if self.pfs[0].is_initialized else 0.0,
            "is_belief_active": self.pfs[0].is_initialized,
            "can_see_global": self.can_see_global,
            "can_see_agents": list(self.can_see_agents),
            "agent_beliefs": agent_beliefs,
            "comm_mode": self.comm_mode,
            "comm_dropout": self.comm_dropout,
            "comm_latency_steps": self.comm_latency_steps,
            "sensor_range_px": self.sensor_range_px,
            "bytes_transmitted_belief": self.bytes_transmitted_belief,
            "sighting_packets_sent": self.sighting_packets_sent,
            "sighting_packets_dropped": self.sighting_packets_dropped,
            "hunter_positions": h_positions,
            "hunter_velocities": h_velocities,
            "particles": self.get_particle_array(0) if self.pfs[0].is_initialized else None,
            "kinematics": "non_holonomic_unicycle"
        }

    def render(self, camera_name: str = "perspective") -> np.ndarray:
        """Renders photorealistic 3D camera view of the MuJoCo simulation."""
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, 720, 960)
        self.renderer.update_scene(self.data, camera=camera_name)
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
