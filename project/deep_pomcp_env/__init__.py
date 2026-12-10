"""
Deep-POMCP Multi-Agent Pursuit-Evasion Benchmark Environment Package.
"""

from typing import Optional
from .scenarios import Obstacle, ScenarioConfig, ScenarioGenerator
from .evaders import BaseEvader, SmartRaycastEvader, RandomEvader, KeyboardEvader, StrategicAdversarialEvader, DeceptiveFeintingEvader, MinimaxVisibilityEvader, GeodesicAdversarialEvader, StealthHidingEvader, GoalSeekingEvader, RLAdaptiveEvader
from .stats_logger import StatsLogger, EpisodeStats
from .pathfinder import Pathfinder
from .core_env import PursuitEvasionEnv
from .mujoco_env import MujocoPursuitEvasionEnv

def make_env(density_preset: str = "dense_maze",
             num_hunters: int = 2,
             evader_speed_mult: float = 1.0,
             evader_policy: Optional[BaseEvader] = None,
             render_mode: str = None,
             seed: int = None,
             max_steps: int = 1500,
             comm_mode: str = "belief_plus_intention",
             comm_dropout: float = 0.0,
             comm_latency_steps: int = 0,
             comm_range_px: Optional[float] = None,
             obs_noise_std: float = 1.0,
             sensor_range_px: Optional[float] = None) -> PursuitEvasionEnv:
    """Factory helper to quickly construct configured environments."""
    config = ScenarioConfig(
        density_preset=density_preset,
        num_hunters=num_hunters,
        evader_speed_mult=evader_speed_mult,
        max_steps=max_steps,
        seed=seed
    )
    return PursuitEvasionEnv(
        config=config,
        evader_policy=evader_policy,
        render_mode=render_mode,
        comm_mode=comm_mode,
        comm_dropout=comm_dropout,
        comm_latency_steps=comm_latency_steps,
        comm_range_px=comm_range_px,
        obs_noise_std=obs_noise_std,
        sensor_range_px=sensor_range_px
    )

def make_mujoco_env(density_preset: str = "dense_maze",
                    num_hunters: int = 2,
                    evader_speed_mult: float = 1.0,
                    evader_policy: Optional[BaseEvader] = None,
                    render_mode: str = None,
                    seed: int = None,
                    max_steps: int = 1500,
                    physics_substeps: int = 5,
                    comm_mode: str = "belief_plus_intention",
                    comm_dropout: float = 0.0,
                    comm_latency_steps: int = 0,
                    comm_range_px: Optional[float] = None,
                    obs_noise_std: float = 1.0,
                    friction_scale: float = 1.0,
                    yaw_damping_scale: float = 1.0,
                    sensor_range_px: Optional[float] = None) -> MujocoPursuitEvasionEnv:
    """Factory helper to quickly construct configured MuJoCo continuous physics environments."""
    config = ScenarioConfig(
        density_preset=density_preset,
        num_hunters=num_hunters,
        evader_speed_mult=evader_speed_mult,
        max_steps=max_steps,
        seed=seed
    )
    return MujocoPursuitEvasionEnv(
        config=config,
        evader_policy=evader_policy,
        render_mode=render_mode,
        physics_substeps=physics_substeps,
        comm_mode=comm_mode,
        comm_dropout=comm_dropout,
        comm_latency_steps=comm_latency_steps,
        comm_range_px=comm_range_px,
        obs_noise_std=obs_noise_std,
        friction_scale=friction_scale,
        yaw_damping_scale=yaw_damping_scale,
        sensor_range_px=sensor_range_px
    )

__all__ = [
    "PursuitEvasionEnv",
    "MujocoPursuitEvasionEnv",
    "ScenarioConfig",
    "ScenarioGenerator",
    "Obstacle",
    "BaseEvader",
    "SmartRaycastEvader",
    "StrategicAdversarialEvader",
    "DeceptiveFeintingEvader",
    "MinimaxVisibilityEvader",
    "GeodesicAdversarialEvader",
    "StealthHidingEvader",
    "GoalSeekingEvader",
    "RLAdaptiveEvader",
    "RandomEvader",
    "KeyboardEvader",
    "StatsLogger",
    "EpisodeStats",
    "make_env",
    "make_mujoco_env"
]
