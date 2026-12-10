"""
Isolated Single-Core Wall-Clock Latency Benchmark (Option 2).

Pins the Python process to a single physical CPU core (`cpu_affinity([0])`) and
sets `torch.set_num_threads(1)` so wall-clock planning latencies are measured
with ZERO parallel-worker contention. Reports mean, median, p95 ms/step and Hz.
"""

import os
import sys
import csv
import time
import argparse
import psutil
import numpy as np
import torch

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
for p in (PARENT_DIR, CURRENT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from deep_pomcp_env import make_mujoco_env, GeodesicAdversarialEvader
from deep_pomcp_env.baselines.reactive_tracker import ReactiveAStarPolicy
from deep_pomcp_env.baselines.voronoi_pursuit import VoronoiPursuitPolicy
from deep_pomcp_env.baselines.pomcpow import POMCPOWPolicy
from deep_pomcp_env.baselines.hier_mappo_policy import HierMAPPOPolicy
from deep_pomcp_env.baselines.geodesic_belief_graph_pomcp import GeodesicBeliefGraphPOMCPPolicy

WEIGHTS_PATH = os.path.join(PARENT_DIR, "deep_pomcp_weights.pth")
HIER_MAPPO_CKPT = os.path.join(PARENT_DIR, "hier_mappo_weights", "hier_mappo_seed0.pth")


def benchmark_policy(label: str, make_pol, n_episodes: int = 10, max_steps: int = 400):
    presets = ["u_trap", "dense_maze", "bimodal_fork", "figure_8", "procedural_clutter"]
    per_step_ms = []

    for ep in range(n_episodes):
        preset = presets[ep % len(presets)]
        seed = 90000 + ep * 31
        env = make_mujoco_env(
            density_preset=preset, num_hunters=2,
            evader_policy=GeodesicAdversarialEvader(max_force=0.55),
            max_steps=max_steps, comm_mode="belief_only", sensor_range_px=260.0
        )
        obs, info = env.reset(seed=seed)
        pol = make_pol()
        pol.reset(seed=seed)

        for _ in range(max_steps):
            safe_info = {k: v for k, v in info.items() if k not in ("evader_ground_truth", "evader_heading")}
            t0 = time.perf_counter()
            acts = {
                f"agent_{i}": pol.get_action(obs[f"agent_{i}"], safe_info, i, env.obstacles, env.width, env.height)
                for i in range(2)
            }
            dt_ms = (time.perf_counter() - t0) * 1000.0
            per_step_ms.append(dt_ms)
            obs, _, term, trunc, info = env.step(acts)
            if term["__all__"] or trunc["__all__"]:
                break

    arr = np.asarray(per_step_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    med_ms = float(np.median(arr))
    p95_ms = float(np.percentile(arr, 95))
    hz = 1000.0 / max(1e-6, mean_ms)
    return {
        "policy": label,
        "ticks_measured": len(arr),
        "mean_ms": round(mean_ms, 3),
        "median_ms": round(med_ms, 3),
        "p95_ms": round(p95_ms, 3),
        "effective_hz": round(hz, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--out-dir", type=str, default=os.path.join(PARENT_DIR, "results_option_2"))
    args = parser.parse_args()

    # Pin to isolated single CPU core with 1 PyTorch thread
    torch.set_num_threads(1)
    try:
        psutil.Process().cpu_affinity([0])
        print("[Isolated Timing] Pinned process affinity to CPU core 0 (torch threads=1).", flush=True)
    except Exception as e:
        print(f"[Isolated Timing] Warning: could not pin affinity ({e}); torch threads=1.", flush=True)

    contenders = [
        ("Reactive A*", lambda: ReactiveAStarPolicy()),
        ("Euclidean Voronoi + BS-PF", lambda: VoronoiPursuitPolicy(enable_shadow_pf=True, geodesic_metric=False)),
        ("Geodesic Voronoi + BS-PF", lambda: VoronoiPursuitPolicy(enable_shadow_pf=True, geodesic_metric=True)),
        ("Hierarchical MAPPO (CTDE)", lambda: HierMAPPOPolicy(weights_path=HIER_MAPPO_CKPT, deterministic=True)),
        ("GeoCut-BS (Ours)", lambda: GeodesicBeliefGraphPOMCPPolicy(
            weights_path=WEIGHTS_PATH, enable_shadow_pf=True, enable_geodesic_cutoff=True, enable_geodesic_mcts=False
        )),
        ("GS-DAG-POMCP (Ours + MCTS N=20)", lambda: GeodesicBeliefGraphPOMCPPolicy(
            weights_path=WEIGHTS_PATH, num_simulations=20, enable_shadow_pf=True, enable_geodesic_cutoff=True, enable_geodesic_mcts=True
        )),
        ("POMCPOW (N=40)", lambda: POMCPOWPolicy(num_simulations=40)),
    ]

    rows = []
    print(f"\n  {'Policy':<34} | {'Mean (ms)':<9} | {'Median':<8} | {'p95 (ms)':<9} | {'Rate (Hz)':<9} | {'Ticks'}")
    print("  " + "-" * 90)
    for label, fn in contenders:
        res = benchmark_policy(label, fn, n_episodes=args.n_episodes, max_steps=args.max_steps)
        rows.append(res)
        print(
            f"  {res['policy']:<34} | {res['mean_ms']:8.3f}  | {res['median_ms']:7.3f} | "
            f"{res['p95_ms']:8.3f}  | {res['effective_hz']:8.1f}  | {res['ticks_measured']}",
            flush=True
        )

    os.makedirs(args.out_dir, exist_ok=True)
    out_csv = os.path.join(args.out_dir, "option2_isolated_latency.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n[Saved] Isolated single-core timing -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
