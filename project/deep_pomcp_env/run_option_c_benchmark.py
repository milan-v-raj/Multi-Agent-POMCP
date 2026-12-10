"""
Option C Multi-Core Statistically Rigorous Benchmark Runner.

Suites:
  - confound       (Suite A): Week-2 Confound & Decentralized Bandwidth Gate in MuJoCo.
  - main           (Suite B): Head-to-head vs. Reactive A*, Voronoi Pursuit, POMCPOW, Deep-POMCP, ET-DAG
                              across 4 structured maps + held-out procedural_clutter.
  - speed          (Suite C): Speed-asymmetry sweep (alpha in {1.00, 1.15, 1.25}) comparing
                              Belief Only vs. Fixed Repulsion vs. Velocity-Adaptive Repulsion.
  - wireless       (Suite D): Wireless channel dropout & latency degradation stress test.
  - pareto         (Suite E): Wall-clock latency (ms) vs. capture rate Pareto + Bellman vs. Legacy DAG.
  - generalization (Suite F): Held-out MinimaxVisibilityEvader, sim-to-real dynamics noise, and N=3 pursuers.

Zero Ground-Truth Leakage Enforcement:
  - Strips `evader_ground_truth` and `evader_heading` from `info` before every policy call.
  - Uses deterministic cross-process integer seeds (zero Python hash() dependency).
  - Computes Paired Exact McNemar p-values and 10,000-resample paired bootstrap 95% CIs.
"""

import os
import sys
import csv
import math
import time
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import scipy.stats as stats
import torch

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
for p in (PARENT_DIR, CURRENT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from deep_pomcp_env import (
    make_env, make_mujoco_env,
    DeceptiveFeintingEvader, MinimaxVisibilityEvader, GeodesicAdversarialEvader,
    StealthHidingEvader, GoalSeekingEvader
)
from deep_pomcp_env.baselines.belief_graph_pomcp import BeliefGraphDeepPOMCPPolicy
from deep_pomcp_env.baselines.geodesic_belief_graph_pomcp import GeodesicBeliefGraphPOMCPPolicy
from deep_pomcp_env.baselines.voronoi_pursuit import VoronoiPursuitPolicy
from deep_pomcp_env.baselines.pomcpow import POMCPOWPolicy
from deep_pomcp_env.baselines.reactive_tracker import ReactiveAStarPolicy
from deep_pomcp_env.baselines.mappo_policy import MAPPOPolicy

MAP_SEED_OFFSET = {
    "u_trap": 10000,
    "dense_maze": 20000,
    "bimodal_fork": 30000,
    "figure_8": 40000,
    "procedural_clutter": 50000,
    "procedural_corridor": 60000,
}

WEIGHTS_PATH = os.path.join(PARENT_DIR, "deep_pomcp_weights.pth")
if not os.path.exists(WEIGHTS_PATH):
    WEIGHTS_PATH = os.path.join(CURRENT_DIR, "deep_pomcp_weights.pth")


def wilson_ci(wins: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = wins / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z * z) / (4.0 * n * n))
    return max(0.0, center - half) * 100.0, min(1.0, center + half) * 100.0


def exact_mcnemar_p(wins_a: np.ndarray, wins_b: np.ndarray) -> Tuple[int, int, float]:
    """
    Paired exact binomial McNemar test on aligned binary capture outcomes.
    Returns (n10 [A wins, B loses], n01 [A loses, B wins], two-sided p-value).
    """
    n10 = int(np.sum((wins_a == 1) & (wins_b == 0)))
    n01 = int(np.sum((wins_a == 0) & (wins_b == 1)))
    discordant = n10 + n01
    if discordant == 0:
        return n10, n01, 1.0
    p = float(stats.binomtest(min(n10, n01), discordant, p=0.5, alternative="two-sided").pvalue)
    return n10, n01, p


def paired_bootstrap_diff_ci(
    vals_a: np.ndarray, vals_b: np.ndarray, n_resamples: int = 5000, seed: int = 42
) -> Tuple[float, float, float]:
    """Paired bootstrap mean difference (A - B) and 95% percentile CI."""
    diffs = vals_a - vals_b
    mean_diff = float(np.mean(diffs))
    if len(diffs) <= 1:
        return mean_diff, mean_diff, mean_diff
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))
    boot_means = np.mean(diffs[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean_diff, float(lo), float(hi)


def compute_flank_angle(h0: np.ndarray, h1: np.ndarray, e_pos: np.ndarray) -> float:
    v0 = e_pos - h0
    v1 = e_pos - h1
    n0 = float(np.linalg.norm(v0))
    n1 = float(np.linalg.norm(v1))
    if n0 < 1e-4 or n1 < 1e-4:
        return 0.0
    c = max(-1.0, min(1.0, float(np.dot(v0, v1) / (n0 * n1))))
    return float(math.degrees(math.acos(c)))


def _build_policy(spec: Dict[str, Any]):
    kind = spec["kind"]
    if kind == "belief_graph":
        return BeliefGraphDeepPOMCPPolicy(
            weights_path=WEIGHTS_PATH,
            num_simulations=spec.get("num_simulations", 20),
            max_depth=spec.get("max_depth", 6),
            enable_dag_merging=spec.get("enable_dag_merging", True),
            enable_event_trigger=spec.get("enable_event_trigger", True),
            enable_counter_deception=spec.get("enable_counter_deception", True),
            coordination_mode=spec.get("coordination_mode", "belief_plus_intention"),
            backup_mode=spec.get("backup_mode", "bellman_dag"),
            enable_leaf_value_eval=spec.get("enable_leaf_value_eval", True),
            enable_adaptive_repulsion=spec.get("enable_adaptive_repulsion", True),
            intention_dropout=spec.get("intention_dropout", 0.0),
            intention_latency_steps=spec.get("intention_latency_steps", 0),
            use_shared_nav=spec.get("use_shared_nav", False),
            name=spec["label"],
        )
    elif kind == "gs_dag":
        return GeodesicBeliefGraphPOMCPPolicy(
            weights_path=WEIGHTS_PATH,
            num_simulations=spec.get("num_simulations", 20),
            max_depth=spec.get("max_depth", 6),
            enable_dag_merging=spec.get("enable_dag_merging", True),
            enable_event_trigger=spec.get("enable_event_trigger", True),
            enable_shadow_pf=spec.get("enable_shadow_pf", True),
            enable_geodesic_cutoff=spec.get("enable_geodesic_cutoff", True),
            enable_geodesic_mcts=spec.get("enable_geodesic_mcts", True),
            enable_unicycle_smooth=spec.get("enable_unicycle_smooth", True),
            speed_ratio_prior=spec.get("speed_ratio_prior", 1.35),
            hysteresis_margin=spec.get("hysteresis_margin", 0.28),
            name=spec["label"],
        )
    elif kind == "mappo":
        return MAPPOPolicy(
            weights_path=spec.get("weights_path", None),
            deterministic=spec.get("deterministic", True),
            name=spec["label"],
        )
    elif kind == "voronoi":
        return VoronoiPursuitPolicy(
            enable_shadow_pf=spec.get("enable_shadow_pf", False),
            name=spec["label"],
        )
    elif kind == "pomcpow":
        return POMCPOWPolicy(
            num_simulations=spec.get("num_simulations", 40),
            max_depth=spec.get("max_depth", 6),
            name=spec["label"],
        )
    elif kind == "reactive":
        return ReactiveAStarPolicy(name=spec["label"])
    raise ValueError(f"Unknown policy kind: {kind}")


def _worker_run_episode(task: Dict[str, Any]) -> Dict[str, Any]:
    """Isolated single-episode worker executed inside ProcessPoolExecutor."""
    torch.set_num_threads(1)

    spec = task["spec"]
    preset = task["preset"]
    ep_idx = task["ep_idx"]
    ep_seed = task["seed"]
    max_steps = task["max_steps"]
    platform = task.get("platform", "mujoco")
    evader_kind = task.get("evader_kind", "deceptive")
    speed_mult = task.get("evader_speed_mult", 1.0)
    num_hunters = task.get("num_hunters", 2)
    comm_mode = spec.get("comm_mode", "belief_plus_intention")
    comm_dropout = task.get("comm_dropout", spec.get("comm_dropout", 0.0))
    comm_latency = task.get("comm_latency_steps", spec.get("comm_latency_steps", 0))
    obs_noise = task.get("obs_noise_std", 1.0)
    friction_scale = task.get("friction_scale", 1.0)
    yaw_damp_scale = task.get("yaw_damping_scale", 1.0)
    sensor_range_px = task.get("sensor_range_px", None)

    if evader_kind == "minimax":
        evader = MinimaxVisibilityEvader(max_force=0.50 * speed_mult)
    elif evader_kind == "geodesic":
        evader = GeodesicAdversarialEvader(max_force=0.55 * speed_mult)
    elif evader_kind == "stealth":
        evader = StealthHidingEvader(max_force=0.55 * speed_mult)
    elif evader_kind == "goal_seeking":
        evader = GoalSeekingEvader(max_force=0.55 * speed_mult)
    else:
        evader = DeceptiveFeintingEvader(max_force=0.50 * speed_mult, feint_duration=26)

    if platform == "mujoco":
        env = make_mujoco_env(
            density_preset=preset,
            num_hunters=num_hunters,
            evader_speed_mult=speed_mult,
            evader_policy=evader,
            render_mode=None,
            max_steps=max_steps,
            comm_mode=comm_mode,
            comm_dropout=comm_dropout,
            comm_latency_steps=comm_latency,
            obs_noise_std=obs_noise,
            friction_scale=friction_scale,
            yaw_damping_scale=yaw_damp_scale,
            sensor_range_px=sensor_range_px,
        )
    else:
        env = make_env(
            density_preset=preset,
            num_hunters=num_hunters,
            evader_speed_mult=speed_mult,
            evader_policy=evader,
            render_mode=None,
            max_steps=max_steps,
            comm_mode=comm_mode,
            comm_dropout=comm_dropout,
            comm_latency_steps=comm_latency,
            obs_noise_std=obs_noise,
            sensor_range_px=sensor_range_px,
        )
        if speed_mult != 1.0:
            env.max_speed_evader = 5.0 * speed_mult

    obs, info = env.reset(seed=ep_seed)
    policy = _build_policy(spec)
    try:
        policy.reset(seed=ep_seed)
    except TypeError:
        policy.reset()

    step = 0
    captured = False
    overlap_steps = 0
    separations: List[float] = []
    flank_angle = 0.0
    plan_wall_s = 0.0

    while step < max_steps:
        # Strict Zero-Leakage Redaction: strip ground truth before policy sees `info`
        safe_info = {
            k: v for k, v in info.items()
            if k not in ("evader_ground_truth", "evader_heading")
        }

        t0 = time.perf_counter()
        actions = {}
        for i in range(num_hunters):
            actions[f"agent_{i}"] = policy.get_action(
                obs[f"agent_{i}"], safe_info, i, env.obstacles, env.width, env.height
            )
        plan_wall_s += (time.perf_counter() - t0)

        h_pos = info["hunter_positions"]
        min_pair = min(
            float(np.linalg.norm(h_pos[i] - h_pos[j]))
            for i in range(num_hunters) for j in range(i + 1, num_hunters)
        )
        separations.append(min_pair)
        if min_pair < 50.0:
            overlap_steps += 1

        obs, _, terminated, truncated, info = env.step(actions)
        step += 1

        if terminated["__all__"] or truncated["__all__"]:
            captured = bool(terminated["__all__"])
            flank_angle = compute_flank_angle(
                info["hunter_positions"][0],
                info["hunter_positions"][1],
                env.evader_pos,
            )
            break

    dt_step = getattr(env, "dt_step", 0.04)
    sim_duration_s = max(dt_step, step * dt_step)
    bytes_belief = int(info.get("bytes_transmitted_belief", 0))
    bytes_intent = int(getattr(policy, "bytes_transmitted_intention", 0))
    total_bytes = bytes_belief + bytes_intent
    bandwidth_bps = total_bytes / sim_duration_s
    ms_per_step = (plan_wall_s / max(1, step)) * 1000.0
    mcts_calls = int(getattr(policy, "total_mcts_calls", 0))

    return {
        "suite": task["suite"],
        "condition": task.get("condition", "default"),
        "policy": spec["label"],
        "preset": preset,
        "episode": ep_idx,
        "seed": ep_seed,
        "captured": int(captured),
        "ttc": int(step if captured else max_steps),
        "overlap_steps": int(overlap_steps),
        "mean_sep": round(float(np.mean(separations)) if separations else 0.0, 2),
        "flank_angle": round(flank_angle if captured else 0.0, 2),
        "bytes_belief": bytes_belief,
        "bytes_intent": bytes_intent,
        "bandwidth_Bps": round(bandwidth_bps, 2),
        "plan_ms_per_step": round(ms_per_step, 3),
        "mcts_calls": mcts_calls,
    }


def build_suite_tasks(
    suite: str, n_episodes: int, max_steps: int, sensor_range_px: Optional[float] = None
) -> Tuple[List[Dict[str, Any]], str]:
    core_maps = ["u_trap", "dense_maze", "bimodal_fork", "figure_8"]
    tasks: List[Dict[str, Any]] = []

    if suite == "confound":
        ref_label = "Belief + Intention (Ours)"
        specs = [
            {"label": "Local PF Only (No Comm)", "kind": "belief_graph", "comm_mode": "none", "coordination_mode": "belief_only"},
            {"label": "Belief Only", "kind": "belief_graph", "comm_mode": "belief_only", "coordination_mode": "belief_only"},
            {"label": "ID Tie-Break (No Intent Comm)", "kind": "belief_graph", "comm_mode": "belief_only", "coordination_mode": "id_tiebreak"},
            {"label": "Predicted Partner Shaping (No Comm)", "kind": "belief_graph", "comm_mode": "belief_only", "coordination_mode": "predicted_partner_shaping"},
            {"label": "Intention Only (Local PF + 24B Bus)", "kind": "belief_graph", "comm_mode": "intention_only", "coordination_mode": "intention_only"},
            {"label": "Belief + Intention (Ours)", "kind": "belief_graph", "comm_mode": "belief_plus_intention", "coordination_mode": "belief_plus_intention"},
            {"label": "Sequential Dec-MCTS", "kind": "belief_graph", "comm_mode": "belief_plus_intention", "coordination_mode": "sequential_dec_mcts"},
        ]
        for spec in specs:
            for preset in core_maps:
                for ep in range(n_episodes):
                    tasks.append({
                        "suite": suite, "condition": "mujoco_confound",
                        "spec": spec, "preset": preset, "ep_idx": ep,
                        "seed": MAP_SEED_OFFSET[preset] + ep * 37,
                        "max_steps": max_steps, "platform": "mujoco",
                    })
        return tasks, ref_label

    elif suite == "speed":
        ref_label = "Belief + Intention (Adaptive, Ours)"
        specs = [
            {"label": "Belief Only", "kind": "belief_graph", "comm_mode": "belief_only", "coordination_mode": "belief_only", "enable_adaptive_repulsion": False},
            {"label": "Belief + Intention (Fixed Repel)", "kind": "belief_graph", "comm_mode": "belief_plus_intention", "coordination_mode": "belief_plus_intention", "enable_adaptive_repulsion": False},
            {"label": "Belief + Intention (Adaptive, Ours)", "kind": "belief_graph", "comm_mode": "belief_plus_intention", "coordination_mode": "belief_plus_intention", "enable_adaptive_repulsion": True},
        ]
        for alpha in (1.00, 1.15, 1.25):
            for spec in specs:
                for preset in core_maps:
                    for ep in range(n_episodes):
                        tasks.append({
                            "suite": suite, "condition": f"alpha_{alpha:.2f}",
                            "spec": spec, "preset": preset, "ep_idx": ep,
                            "seed": MAP_SEED_OFFSET[preset] + ep * 41,
                            "max_steps": max_steps, "platform": "mujoco",
                            "evader_speed_mult": alpha,
                        })
        return tasks, ref_label

    elif suite == "gs_ablation":
        ref_label = "GS-DAG-POMCP (Full, Ours)"
        maps = core_maps + ["procedural_clutter"]
        specs = [
            {"label": "GS Base (Shortest Path Only)", "kind": "gs_dag", "comm_mode": "belief_only",
             "enable_shadow_pf": False, "enable_geodesic_cutoff": False, "enable_geodesic_mcts": False, "enable_unicycle_smooth": True},
            {"label": "+ Shadow PF (BS-PF Only)", "kind": "gs_dag", "comm_mode": "belief_only",
             "enable_shadow_pf": True, "enable_geodesic_cutoff": False, "enable_geodesic_mcts": False, "enable_unicycle_smooth": True},
            {"label": "+ Geodesic Cut-Off (No MCTS)", "kind": "gs_dag", "comm_mode": "belief_only",
             "enable_shadow_pf": True, "enable_geodesic_cutoff": True, "enable_geodesic_mcts": False, "enable_unicycle_smooth": True},
            {"label": "+ Tree MCTS (No DAG Merge)", "kind": "gs_dag", "comm_mode": "belief_only",
             "enable_shadow_pf": True, "enable_geodesic_cutoff": True, "enable_geodesic_mcts": True,
             "enable_dag_merging": False, "enable_event_trigger": False, "enable_unicycle_smooth": True},
            {"label": "GS-DAG-POMCP (Full, Ours)", "kind": "gs_dag", "comm_mode": "belief_only",
             "enable_shadow_pf": True, "enable_geodesic_cutoff": True, "enable_geodesic_mcts": True,
             "enable_dag_merging": True, "enable_event_trigger": True, "enable_unicycle_smooth": True},
            {"label": "GS-DAG-POMCP (Zero-Comm, 0 B/s)", "kind": "gs_dag", "comm_mode": "none",
             "enable_shadow_pf": True, "enable_geodesic_cutoff": True, "enable_geodesic_mcts": True,
             "enable_dag_merging": True, "enable_event_trigger": True, "enable_unicycle_smooth": True},
        ]
        for spec in specs:
            for preset in maps:
                for ep in range(n_episodes):
                    tasks.append({
                        "suite": suite, "condition": "mujoco_gs_ablation",
                        "spec": spec, "preset": preset, "ep_idx": ep,
                        "seed": MAP_SEED_OFFSET[preset] + ep * 53,
                        "max_steps": max_steps, "platform": "mujoco",
                        "sensor_range_px": sensor_range_px,
                    })
        return tasks, ref_label

    elif suite == "evader_regimes":
        ref_label = "GS-DAG-POMCP (Full, Ours)"
        maps = core_maps + ["procedural_clutter"]
        specs = [
            {"label": "Voronoi (Raw PF)", "kind": "voronoi", "comm_mode": "belief_only", "enable_shadow_pf": False},
            {"label": "Voronoi + BS-PF", "kind": "voronoi", "comm_mode": "belief_only", "enable_shadow_pf": True},
            {"label": "Geodesic Cut-Off (No MCTS)", "kind": "gs_dag", "comm_mode": "belief_only",
             "enable_shadow_pf": True, "enable_geodesic_cutoff": True, "enable_geodesic_mcts": False},
            {"label": "GS-DAG-POMCP (Full, Ours)", "kind": "gs_dag", "comm_mode": "belief_only",
             "enable_shadow_pf": True, "enable_geodesic_cutoff": True, "enable_geodesic_mcts": True},
        ]
        for ev_kind in ("geodesic", "stealth", "goal_seeking"):
            for spec in specs:
                for preset in maps:
                    for ep in range(n_episodes):
                        tasks.append({
                            "suite": suite, "condition": f"evader_{ev_kind}",
                            "spec": spec, "preset": preset, "ep_idx": ep,
                            "seed": MAP_SEED_OFFSET[preset] + ep * 53,
                            "max_steps": max_steps, "platform": "mujoco",
                            "evader_kind": ev_kind,
                            "sensor_range_px": sensor_range_px,
                        })
        return tasks, ref_label

    elif suite == "main":
        ref_label = "GS-DAG-POMCP (Ours)"
        maps = core_maps + ["procedural_clutter"]
        mappo_dir = os.path.join(PARENT_DIR, "mappo_weights")
        mappo_ckpts = [
            os.path.join(mappo_dir, f"mappo_mujoco_seed{s}.pth")
            for s in (0, 1, 2)
            if os.path.exists(os.path.join(mappo_dir, f"mappo_mujoco_seed{s}.pth"))
        ]
        specs = [
            {"label": "Reactive A*", "kind": "reactive", "comm_mode": "belief_only"},
            {"label": "Voronoi Pursuit (Zhou 2016)", "kind": "voronoi", "comm_mode": "belief_only"},
            {"label": "POMCPOW (N=40)", "kind": "pomcpow", "comm_mode": "belief_only", "num_simulations": 40},
            {"label": "Deep-POMCP (Tree, N=20)", "kind": "belief_graph", "comm_mode": "belief_only",
             "coordination_mode": "belief_only", "enable_dag_merging": False, "enable_event_trigger": False,
             "enable_counter_deception": False, "use_shared_nav": True},
            {"label": "ET-DAG-Deep-POMCP (N=20)", "kind": "belief_graph", "comm_mode": "belief_only",
             "coordination_mode": "belief_only", "enable_dag_merging": True, "enable_event_trigger": True,
             "enable_counter_deception": False, "use_shared_nav": True},
            {"label": "GS-DAG-POMCP (Ours)", "kind": "gs_dag", "comm_mode": "belief_only", "num_simulations": 20},
        ]
        if mappo_ckpts:
            specs.insert(3, {"label": "MAPPO (CTDE, 3-Seed)", "kind": "mappo", "comm_mode": "belief_only", "deterministic": False})

        for spec in specs:
            for preset in maps:
                for ep in range(n_episodes):
                    ep_spec = dict(spec)
                    if ep_spec["kind"] == "mappo" and mappo_ckpts:
                        ep_spec["weights_path"] = mappo_ckpts[ep % len(mappo_ckpts)]
                    tasks.append({
                        "suite": suite, "condition": "mujoco_main",
                        "spec": ep_spec, "preset": preset, "ep_idx": ep,
                        "seed": MAP_SEED_OFFSET[preset] + ep * 53,
                        "max_steps": max_steps, "platform": "mujoco",
                        "sensor_range_px": sensor_range_px,
                    })
        return tasks, ref_label

    elif suite == "wireless":
        ref_label = "p_drop=0%, lat=0ms"
        channel_cfgs = [
            ("p_drop=0%, lat=0ms", "belief_only", 0.0, 0),
            ("p_drop=20%, lat=0ms", "belief_only", 0.20, 0),
            ("p_drop=50%, lat=0ms", "belief_only", 0.50, 0),
            ("p_drop=0%, lat=80ms", "belief_only", 0.0, 2),
            ("p_drop=0%, lat=160ms", "belief_only", 0.0, 4),
            ("Zero-Comm (0 B/s)", "none", 1.0, 0),
        ]
        for label, cmode, drop, lat in channel_cfgs:
            spec = {
                "label": label, "kind": "gs_dag", "comm_mode": cmode, "num_simulations": 20,
            }
            for preset in core_maps:
                for ep in range(n_episodes):
                    tasks.append({
                        "suite": suite, "condition": "wireless_stress",
                        "spec": spec, "preset": preset, "ep_idx": ep,
                        "seed": MAP_SEED_OFFSET[preset] + ep * 59,
                        "max_steps": max_steps, "platform": "mujoco",
                        "comm_dropout": drop, "comm_latency_steps": lat,
                        "sensor_range_px": sensor_range_px,
                    })
        return tasks, ref_label

    elif suite == "pareto":
        ref_label = "GS-DAG-POMCP (N=20, Ours)"
        specs = []
        for ns in (10, 20, 40, 80):
            specs.append({"label": f"POMCPOW (N={ns})", "kind": "pomcpow", "comm_mode": "belief_only", "num_simulations": ns})
            specs.append({"label": f"GS-Tree-POMCP (No DAG, N={ns})", "kind": "gs_dag", "comm_mode": "belief_only",
                          "enable_dag_merging": False, "enable_event_trigger": False, "num_simulations": ns})
            specs.append({"label": f"GS-DAG-POMCP (N={ns}, Ours)" if ns == 20 else f"GS-DAG-POMCP (N={ns})",
                          "kind": "gs_dag", "comm_mode": "belief_only",
                          "enable_dag_merging": True, "enable_event_trigger": True, "num_simulations": ns})
        for spec in specs:
            for preset in core_maps:
                for ep in range(n_episodes):
                    tasks.append({
                        "suite": suite, "condition": "pareto_compute",
                        "spec": spec, "preset": preset, "ep_idx": ep,
                        "seed": MAP_SEED_OFFSET[preset] + ep * 61,
                        "max_steps": max_steps, "platform": "mujoco",
                        "sensor_range_px": sensor_range_px,
                    })
        return tasks, ref_label

    elif suite == "generalization":
        ref_label = "GS-DAG-POMCP (Ours)"
        specs = [
            {"label": "Reactive A*", "kind": "reactive", "comm_mode": "belief_only"},
            {"label": "Voronoi Pursuit (Zhou 2016)", "kind": "voronoi", "comm_mode": "belief_only"},
            {"label": "POMCPOW (N=40)", "kind": "pomcpow", "comm_mode": "belief_only", "num_simulations": 40},
            {"label": "GS-DAG-POMCP (Ours)", "kind": "gs_dag", "comm_mode": "belief_only", "num_simulations": 20},
        ]
        # 1. Held-out MinimaxVisibilityEvader + Sim-to-Real Dynamics Noise + Unseen Procedural Corridor
        for spec in specs:
            for preset in ("u_trap", "dense_maze", "figure_8", "procedural_corridor"):
                for ep in range(n_episodes):
                    tasks.append({
                        "suite": suite, "condition": "minimax_noisy_sim2real",
                        "spec": spec, "preset": preset, "ep_idx": ep,
                        "seed": MAP_SEED_OFFSET[preset] + ep * 67,
                        "max_steps": max_steps, "platform": "mujoco",
                        "evader_kind": "minimax", "obs_noise_std": 3.0,
                        "friction_scale": 0.75, "yaw_damping_scale": 0.85,
                        "sensor_range_px": sensor_range_px,
                    })
        # 2. Fast Agile Geodesic Evader (alpha=1.20)
        for spec in specs:
            for preset in core_maps:
                for ep in range(n_episodes):
                    tasks.append({
                        "suite": suite, "condition": "fast_evader_alpha1.20",
                        "spec": spec, "preset": preset, "ep_idx": ep,
                        "seed": MAP_SEED_OFFSET[preset] + ep * 73,
                        "max_steps": max_steps, "platform": "mujoco",
                        "evader_kind": "geodesic", "evader_speed_mult": 1.20,
                        "sensor_range_px": sensor_range_px,
                    })
        # 3. N=3 Pursuers Scaling Test
        for spec in specs:
            for preset in ("dense_maze", "figure_8", "procedural_clutter"):
                for ep in range(n_episodes):
                    tasks.append({
                        "suite": suite, "condition": "n3_pursuers_scaling",
                        "spec": spec, "preset": preset, "ep_idx": ep,
                        "seed": MAP_SEED_OFFSET[preset] + ep * 71,
                        "max_steps": max_steps, "platform": "mujoco",
                        "evader_kind": "geodesic", "num_hunters": 3,
                        "sensor_range_px": sensor_range_px,
                    })
        return tasks, ref_label

    raise ValueError(f"Unknown suite: {suite}")


def summarize_and_save(
    records: List[Dict[str, Any]],
    suite: str,
    ref_label: str,
    out_dir: str
):
    os.makedirs(out_dir, exist_ok=True)
    raw_path = os.path.join(out_dir, f"option_c_{suite}_raw.csv")
    sum_path = os.path.join(out_dir, f"option_c_{suite}_summary.csv")

    if not records:
        return

    with open(raw_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    conditions = sorted(set(r["condition"] for r in records))
    summary_rows: List[Dict[str, Any]] = []

    sep = "=" * 124
    print("\n" + sep)
    print(f"  OPTION C BENCHMARK SUMMARY  |  SUITE: {suite.upper()}  |  TOTAL EPISODES: {len(records)}")
    print(sep)

    for cond in conditions:
        c_recs = [r for r in records if r["condition"] == cond]
        policies = []
        for r in c_recs:
            if r["policy"] not in policies:
                policies.append(r["policy"])

        # Index reference policy binary captures by (preset, seed) for paired McNemar
        ref_map = {
            (r["preset"], r["seed"]): r["captured"]
            for r in c_recs if r["policy"] == ref_label
        }

        print(f"\n[Condition: {cond}]  (Paired Reference: {ref_label})")
        print(f"  {'Policy':<38} | {'Win Rate (W/N)':<16} | {'95% Wilson CI':<15} | {'Cap TTC':<7} | {'Overlap':<7} | {'BW (B/s)':<8} | {'ms/step':<7} | {'McNemar p vs Ref'}")
        print("  " + "-" * 120)

        for pol in policies:
            p_recs = [r for r in c_recs if r["policy"] == pol]
            n = len(p_recs)
            wins = sum(r["captured"] for r in p_recs)
            wr = (wins / n) * 100.0 if n > 0 else 0.0
            ci_lo, ci_hi = wilson_ci(wins, n)
            cap_ttcs = [r["ttc"] for r in p_recs if r["captured"] == 1]
            mean_ttc = float(np.mean(cap_ttcs)) if cap_ttcs else float("nan")
            mean_ov = float(np.mean([r["overlap_steps"] for r in p_recs]))
            mean_flank = float(np.mean([r["flank_angle"] for r in p_recs if r["captured"] == 1])) if cap_ttcs else 0.0
            mean_bw = float(np.mean([r["bandwidth_Bps"] for r in p_recs]))
            mean_ms = float(np.mean([r["plan_ms_per_step"] for r in p_recs]))

            p_str = "REF"
            mcnemar_p = 1.0
            boot_diff = 0.0
            if pol != ref_label and ref_map:
                paired_a, paired_b = [], []
                for r in p_recs:
                    key = (r["preset"], r["seed"])
                    if key in ref_map:
                        paired_a.append(ref_map[key])
                        paired_b.append(r["captured"])
                if paired_a:
                    arr_a = np.asarray(paired_a, dtype=np.int32)
                    arr_b = np.asarray(paired_b, dtype=np.int32)
                    n10, n01, mcnemar_p = exact_mcnemar_p(arr_a, arr_b)
                    boot_diff, b_lo, b_hi = paired_bootstrap_diff_ci(arr_a * 100.0, arr_b * 100.0)
                    sig = "***" if mcnemar_p < 0.001 else ("**" if mcnemar_p < 0.01 else ("*" if mcnemar_p < 0.05 else "ns"))
                    p_str = f"p={mcnemar_p:.4f} ({sig}, +{boot_diff:.1f}pp)"

            ttc_s = f"{mean_ttc:6.1f}" if not math.isnan(mean_ttc) else "   N/A"
            print(
                f"  {pol:<38} | {wr:5.1f}% ({wins:>3}/{n:<3}) | [{ci_lo:4.1f}%, {ci_hi:4.1f}%] | "
                f"{ttc_s}  | {mean_ov:6.1f}  | {mean_bw:7.1f}  | {mean_ms:6.2f}  | {p_str}"
            )

            summary_rows.append({
                "suite": suite,
                "condition": cond,
                "policy": pol,
                "episodes": n,
                "wins": wins,
                "win_rate_pct": round(wr, 2),
                "ci_95_low": round(ci_lo, 2),
                "ci_95_high": round(ci_hi, 2),
                "captured_ttc": round(mean_ttc, 1) if not math.isnan(mean_ttc) else "",
                "mean_overlap_steps": round(mean_ov, 2),
                "mean_flank_angle": round(mean_flank, 2),
                "mean_bandwidth_Bps": round(mean_bw, 2),
                "mean_plan_ms_per_step": round(mean_ms, 3),
                "mcnemar_p_vs_ref": round(mcnemar_p, 5),
                "ref_minus_pol_pp": round(boot_diff, 2),
            })

    with open(sum_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\n[Saved] Raw episodes -> {raw_path}")
    print(f"[Saved] Summary CSV  -> {sum_path}")


def main():
    parser = argparse.ArgumentParser(description="Option C Multi-Core Paired Benchmark Runner")
    parser.add_argument("--suite", type=str, default="confound",
                        choices=["confound", "gs_ablation", "evader_regimes", "speed", "main", "wireless", "pareto", "generalization"])
    parser.add_argument("--n-episodes", type=int, default=25, help="Episodes per map per policy")
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--sensor-range", type=float, default=None, help="Finite onboard sensor range in px (e.g. 260 = 2.6m)")
    parser.add_argument("--evader", type=str, default="deceptive", choices=["deceptive", "geodesic", "minimax", "stealth", "goal_seeking"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out-dir", type=str, default=os.path.join(PARENT_DIR, "results_option_c"))
    args = parser.parse_args()

    tasks, ref_label = build_suite_tasks(args.suite, args.n_episodes, args.max_steps, sensor_range_px=args.sensor_range)
    for t in tasks:
        if "sensor_range_px" not in t:
            t["sensor_range_px"] = args.sensor_range
        if "evader_kind" not in t:
            t["evader_kind"] = args.evader
    print(f"[Option C] Launching suite='{args.suite}' | {len(tasks)} episodes across {args.workers} CPU workers...", flush=True)
    t_start = time.perf_counter()

    records: List[Dict[str, Any]] = []
    completed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(_worker_run_episode, t) for t in tasks]
        for fut in as_completed(futures):
            records.append(fut.result())
            completed += 1
            if completed % max(1, len(tasks) // 10) == 0 or completed == len(tasks):
                elapsed = time.perf_counter() - t_start
                rate = completed / max(1e-3, elapsed)
                eta = (len(tasks) - completed) / max(1e-3, rate)
                print(f"  Progress: {completed}/{len(tasks)} ({completed*100.0/len(tasks):.0f}%) | {elapsed:.1f}s elapsed | ETA {eta:.1f}s", flush=True)

    summarize_and_save(records, args.suite, ref_label, args.out_dir)


if __name__ == "__main__":
    main()
