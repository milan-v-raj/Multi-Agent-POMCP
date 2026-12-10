"""
Option 2 High-Power Paired Benchmark Suite with Holm-Bonferroni Correction.

Evaluates `GeoCut-BS` (Apollonius Geodesic Escape-Frontier Cut-Off + Bayesian
Occlusion-Shadow Particle Filter) against:
  - Reactive A*
  - Euclidean Voronoi + BS-PF (Zhou et al. 2016 + identical shadow filter)
  - Geodesic Voronoi + BS-PF (strongest non-Apollonius geometric baseline)
  - Hierarchical Subgoal MAPPO (CTDE, 3 trained seeds, identical navigator + BS-PF)
  - POMCPOW (N=40, Sunberg & Kochenderfer 2018)
  - GS-DAG-POMCP (Ours + MCTS ablation)

Suites:
  - gate      : Fast Week-1 Gate (N=10/map) verifying N=3 sectoring, RL Evader, and Hier-MAPPO.
  - regimes   : 4 Diverse Evader Regimes (Geodesic Fleeing, GoalSeeking, Stealth, RL-Adaptive)
                across 5 maps incl. unseen `procedural_clutter` (default N=50/map = 250/evader).
  - highpower : High-power N=100/map (500 paired eps/evader) head-to-head on key contenders.
  - scaling   : N=3 Pursuers multi-sector scaling + Speed-Asymmetry sweep (alpha=1.0, 1.15, 1.25).
"""

import os
import sys
import csv
import math
import time
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, Any, List, Tuple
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
    make_mujoco_env,
    GeodesicAdversarialEvader,
    GoalSeekingEvader,
    StealthHidingEvader,
    RLAdaptiveEvader,
)
from deep_pomcp_env.baselines.reactive_tracker import ReactiveAStarPolicy
from deep_pomcp_env.baselines.voronoi_pursuit import VoronoiPursuitPolicy
from deep_pomcp_env.baselines.pomcpow import POMCPOWPolicy
from deep_pomcp_env.baselines.hier_mappo_policy import HierMAPPOPolicy
from deep_pomcp_env.baselines.geodesic_belief_graph_pomcp import GeodesicBeliefGraphPOMCPPolicy

WEIGHTS_PATH = os.path.join(PARENT_DIR, "deep_pomcp_weights.pth")
HIER_MAPPO_DIR = os.path.join(PARENT_DIR, "hier_mappo_weights")
RL_EVADER_DIR = os.path.join(PARENT_DIR, "rl_evader_weights")

MAP_SEED_OFFSET = {
    "u_trap": 10000,
    "dense_maze": 20000,
    "bimodal_fork": 30000,
    "figure_8": 40000,
    "procedural_clutter": 50000,
    "procedural_corridor": 60000,
}


def wilson_ci(wins: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = wins / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z * z) / (4.0 * n * n))
    return max(0.0, center - half) * 100.0, min(1.0, center + half) * 100.0


def exact_mcnemar_p(wins_a: np.ndarray, wins_b: np.ndarray) -> float:
    n10 = int(np.sum((wins_a == 1) & (wins_b == 0)))
    n01 = int(np.sum((wins_a == 0) & (wins_b == 1)))
    disc = n10 + n01
    if disc == 0:
        return 1.0
    return float(stats.binomtest(min(n10, n01), disc, p=0.5, alternative="two-sided").pvalue)


def holm_bonferroni(p_vals: List[float]) -> List[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving input order."""
    m = len(p_vals)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_vals), key=lambda x: x[1])
    adj = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def _build_policy(spec: Dict[str, Any]):
    k = spec["kind"]
    if k == "reactive":
        return ReactiveAStarPolicy(name=spec["label"])
    elif k == "voronoi":
        return VoronoiPursuitPolicy(
            enable_shadow_pf=spec.get("enable_shadow_pf", True),
            geodesic_metric=spec.get("geodesic_metric", False),
            name=spec["label"],
        )
    elif k == "pomcpow":
        return POMCPOWPolicy(num_simulations=spec.get("num_simulations", 40), name=spec["label"])
    elif k == "hier_mappo":
        return HierMAPPOPolicy(
            weights_path=spec.get("weights_path", None),
            deterministic=spec.get("deterministic", True),
            name=spec["label"],
        )
    elif k == "geocut":
        return GeodesicBeliefGraphPOMCPPolicy(
            weights_path=WEIGHTS_PATH,
            num_simulations=spec.get("num_simulations", 20),
            enable_shadow_pf=spec.get("enable_shadow_pf", True),
            enable_geodesic_cutoff=spec.get("enable_geodesic_cutoff", True),
            enable_geodesic_mcts=spec.get("enable_geodesic_mcts", False),
            enable_unicycle_smooth=True,
            name=spec["label"],
        )
    raise ValueError(f"Unknown policy kind: {k}")


def _worker_run(task: Dict[str, Any]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    spec = task["spec"]
    preset = task["preset"]
    ep_seed = task["seed"]
    max_steps = task["max_steps"]
    num_hunters = task.get("num_hunters", 2)
    speed_mult = task.get("evader_speed_mult", 1.0)
    ev_kind = task["evader_kind"]
    sensor_range_px = task.get("sensor_range_px", 260.0)

    if ev_kind == "geodesic":
        evader = GeodesicAdversarialEvader(max_force=0.55 * speed_mult)
    elif ev_kind == "goal_seeking":
        evader = GoalSeekingEvader(max_force=0.55 * speed_mult)
    elif ev_kind == "stealth":
        evader = StealthHidingEvader(max_force=0.55 * speed_mult)
    elif ev_kind == "rl_adaptive":
        evader = RLAdaptiveEvader(weights_path=task["rl_evader_ckpt"], max_force=0.55 * speed_mult, deterministic=True)
    else:
        raise ValueError(f"Unknown evader_kind: {ev_kind}")

    env = make_mujoco_env(
        density_preset=preset,
        num_hunters=num_hunters,
        evader_speed_mult=speed_mult,
        evader_policy=evader,
        render_mode=None,
        max_steps=max_steps,
        comm_mode="belief_only",
        sensor_range_px=sensor_range_px,
    )
    obs, info = env.reset(seed=ep_seed)
    pol = _build_policy(spec)
    pol.reset(seed=ep_seed)

    step = 0
    captured = False
    overlap_steps = 0

    while step < max_steps:
        safe_info = {k: v for k, v in info.items() if k not in ("evader_ground_truth", "evader_heading")}
        acts = {
            f"agent_{i}": pol.get_action(obs[f"agent_{i}"], safe_info, i, env.obstacles, env.width, env.height)
            for i in range(num_hunters)
        }
        hp = info["hunter_positions"]
        min_pair = min(
            float(np.linalg.norm(hp[i] - hp[j]))
            for i in range(num_hunters) for j in range(i + 1, num_hunters)
        )
        if min_pair < 50.0:
            overlap_steps += 1

        obs, _, term, trunc, info = env.step(acts)
        step += 1
        if term["__all__"] or trunc["__all__"]:
            captured = bool(term["__all__"])
            break

    return {
        "suite": task["suite"],
        "condition": task["condition"],
        "policy": spec["label"],
        "preset": preset,
        "episode": task["ep_idx"],
        "seed": ep_seed,
        "captured": int(captured),
        "ttc": int(step if captured else max_steps),
        "overlap_steps": int(overlap_steps),
    }


def _get_ckpts(directory: str, prefix: str) -> List[str]:
    return [
        os.path.join(directory, f"{prefix}{s}.pth")
        for s in (0, 1, 2)
        if os.path.exists(os.path.join(directory, f"{prefix}{s}.pth"))
    ]


def build_tasks(suite: str, n_episodes: int, max_steps: int) -> Tuple[List[Dict[str, Any]], str]:
    maps = ["u_trap", "dense_maze", "bimodal_fork", "figure_8", "procedural_clutter"]
    hm_ckpts = _get_ckpts(HIER_MAPPO_DIR, "hier_mappo_seed")
    rl_ckpts = _get_ckpts(RL_EVADER_DIR, "rl_evader_seed")
    ref_label = "GeoCut-BS (Ours)"
    tasks: List[Dict[str, Any]] = []

    full_specs = [
        {"label": "Reactive A*", "kind": "reactive"},
        {"label": "Euclidean Voronoi + BS-PF", "kind": "voronoi", "enable_shadow_pf": True, "geodesic_metric": False},
        {"label": "Geodesic Voronoi + BS-PF", "kind": "voronoi", "enable_shadow_pf": True, "geodesic_metric": True},
        {"label": "POMCPOW (N=40)", "kind": "pomcpow", "num_simulations": 40},
        {"label": "GeoCut-BS (Ours)", "kind": "geocut", "enable_geodesic_mcts": False},
        {"label": "GS-DAG-POMCP (Ours + MCTS)", "kind": "geocut", "enable_geodesic_mcts": True, "num_simulations": 20},
    ]
    if hm_ckpts:
        full_specs.insert(4, {"label": "Hierarchical MAPPO (3-Seed)", "kind": "hier_mappo", "deterministic": True})

    core_specs = [
        {"label": "Euclidean Voronoi + BS-PF", "kind": "voronoi", "enable_shadow_pf": True, "geodesic_metric": False},
        {"label": "Geodesic Voronoi + BS-PF", "kind": "voronoi", "enable_shadow_pf": True, "geodesic_metric": True},
        {"label": "GeoCut-BS (Ours)", "kind": "geocut", "enable_geodesic_mcts": False},
    ]
    if hm_ckpts:
        core_specs.insert(2, {"label": "Hierarchical MAPPO (3-Seed)", "kind": "hier_mappo", "deterministic": True})

    if suite == "gate":
        # Fast Week-1 Gate: RL-Adaptive Evader + GoalSeeking + N=3 Scaling
        for ev_k in (("rl_adaptive", "goal_seeking") if rl_ckpts else ("goal_seeking",)):
            for spec in core_specs:
                for preset in maps:
                    for ep in range(n_episodes):
                        ep_spec = dict(spec)
                        if ep_spec["kind"] == "hier_mappo" and hm_ckpts:
                            ep_spec["weights_path"] = hm_ckpts[ep % len(hm_ckpts)]
                        t = {
                            "suite": suite, "condition": f"gate_{ev_k}",
                            "spec": ep_spec, "preset": preset, "ep_idx": ep,
                            "seed": MAP_SEED_OFFSET[preset] + ep * 53,
                            "max_steps": max_steps, "evader_kind": ev_k,
                        }
                        if ev_k == "rl_adaptive":
                            t["rl_evader_ckpt"] = rl_ckpts[ep % len(rl_ckpts)]
                        tasks.append(t)
        # N=3 Multi-Sector Scaling Gate
        for spec in core_specs:
            if spec["kind"] == "hier_mappo":
                continue
            for preset in ("dense_maze", "figure_8", "procedural_clutter"):
                for ep in range(n_episodes):
                    tasks.append({
                        "suite": suite, "condition": "gate_n3_scaling",
                        "spec": dict(spec), "preset": preset, "ep_idx": ep,
                        "seed": MAP_SEED_OFFSET[preset] + ep * 71,
                        "max_steps": max_steps, "evader_kind": "geodesic",
                        "num_hunters": 3,
                    })
        return tasks, ref_label

    elif suite == "regimes":
        ev_list = ["geodesic", "goal_seeking", "stealth"] + (["rl_adaptive"] if rl_ckpts else [])
        for ev_k in ev_list:
            for spec in full_specs:
                for preset in maps:
                    for ep in range(n_episodes):
                        ep_spec = dict(spec)
                        if ep_spec["kind"] == "hier_mappo" and hm_ckpts:
                            ep_spec["weights_path"] = hm_ckpts[ep % len(hm_ckpts)]
                        t = {
                            "suite": suite, "condition": f"evader_{ev_k}",
                            "spec": ep_spec, "preset": preset, "ep_idx": ep,
                            "seed": MAP_SEED_OFFSET[preset] + ep * 53,
                            "max_steps": max_steps, "evader_kind": ev_k,
                        }
                        if ev_k == "rl_adaptive":
                            t["rl_evader_ckpt"] = rl_ckpts[ep % len(rl_ckpts)]
                        tasks.append(t)
        return tasks, ref_label

    elif suite == "highpower":
        ev_list = ["goal_seeking"] + (["rl_adaptive"] if rl_ckpts else [])
        for ev_k in ev_list:
            for spec in core_specs:
                for preset in maps:
                    for ep in range(n_episodes):
                        ep_spec = dict(spec)
                        if ep_spec["kind"] == "hier_mappo" and hm_ckpts:
                            ep_spec["weights_path"] = hm_ckpts[ep % len(hm_ckpts)]
                        t = {
                            "suite": suite, "condition": f"highpower_{ev_k}",
                            "spec": ep_spec, "preset": preset, "ep_idx": ep,
                            "seed": MAP_SEED_OFFSET[preset] + ep * 59,
                            "max_steps": max_steps, "evader_kind": ev_k,
                        }
                        if ev_k == "rl_adaptive":
                            t["rl_evader_ckpt"] = rl_ckpts[ep % len(rl_ckpts)]
                        tasks.append(t)
        return tasks, ref_label

    elif suite == "scaling":
        scale_specs = [
            {"label": "Reactive A*", "kind": "reactive"},
            {"label": "Euclidean Voronoi + BS-PF", "kind": "voronoi", "enable_shadow_pf": True, "geodesic_metric": False},
            {"label": "Geodesic Voronoi + BS-PF", "kind": "voronoi", "enable_shadow_pf": True, "geodesic_metric": True},
            {"label": "GeoCut-BS (Ours)", "kind": "geocut", "enable_geodesic_mcts": False},
        ]
        # 1. N=3 Pursuers across Geodesic & GoalSeeking evaders
        for ev_k in ("geodesic", "goal_seeking"):
            for spec in scale_specs:
                for preset in ("dense_maze", "figure_8", "procedural_clutter", "u_trap"):
                    for ep in range(n_episodes):
                        tasks.append({
                            "suite": suite, "condition": f"n3_{ev_k}",
                            "spec": dict(spec), "preset": preset, "ep_idx": ep,
                            "seed": MAP_SEED_OFFSET[preset] + ep * 71,
                            "max_steps": max_steps, "evader_kind": ev_k,
                            "num_hunters": 3,
                        })
        # 2. Speed Asymmetry alpha=1.20 on GoalSeeking & Geodesic
        for ev_k in ("geodesic", "goal_seeking"):
            for spec in scale_specs:
                for preset in ("u_trap", "dense_maze", "bimodal_fork", "figure_8"):
                    for ep in range(n_episodes):
                        tasks.append({
                            "suite": suite, "condition": f"fast1.20_{ev_k}",
                            "spec": dict(spec), "preset": preset, "ep_idx": ep,
                            "seed": MAP_SEED_OFFSET[preset] + ep * 79,
                            "max_steps": max_steps, "evader_kind": ev_k,
                            "evader_speed_mult": 1.20,
                        })
        return tasks, ref_label

    raise ValueError(f"Unknown suite: {suite}")


def summarize_and_save(records: List[Dict[str, Any]], suite: str, ref_label: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    raw_path = os.path.join(out_dir, f"option2_{suite}_raw.csv")
    sum_path = os.path.join(out_dir, f"option2_{suite}_summary.csv")

    with open(raw_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)

    conditions = sorted(set(r["condition"] for r in records))
    summary_rows: List[Dict[str, Any]] = []

    sep = "=" * 124
    print("\n" + sep)
    print(f"  OPTION 2 BENCHMARK SUMMARY (HOLM-BONFERRONI CORRECTED) | SUITE: {suite.upper()} | EPISODES: {len(records)}")
    print(sep)

    for cond in conditions:
        c_recs = [r for r in records if r["condition"] == cond]
        pols = list(dict.fromkeys(r["policy"] for r in c_recs))
        ref_map = {(r["preset"], r["seed"]): r["captured"] for r in c_recs if r["policy"] == ref_label}
        ref_ttc_map = {(r["preset"], r["seed"]): r["ttc"] for r in c_recs if r["policy"] == ref_label}

        # Compute raw McNemar p-values (win rate) & Wilcoxon p-values (all-episode TTC), then Holm-adjust
        non_ref_pols = [p for p in pols if p != ref_label]
        raw_ps = []
        raw_ttc_ps = []
        diffs_pp = {}
        for pol in non_ref_pols:
            p_recs = [r for r in c_recs if r["policy"] == pol]
            pa, pb, ta, tb = [], [], [], []
            for r in p_recs:
                key = (r["preset"], r["seed"])
                if key in ref_map:
                    pa.append(ref_map[key])
                    pb.append(r["captured"])
                    ta.append(ref_ttc_map[key])
                    tb.append(r["ttc"])
            if pa:
                arr_a, arr_b = np.asarray(pa, dtype=np.int32), np.asarray(pb, dtype=np.int32)
                raw_ps.append(exact_mcnemar_p(arr_a, arr_b))
                diffs_pp[pol] = float(np.mean(arr_a - arr_b) * 100.0)
                tdiff = np.asarray(ta, dtype=np.float64) - np.asarray(tb, dtype=np.float64)
                if np.any(tdiff != 0):
                    raw_ttc_ps.append(float(stats.wilcoxon(tdiff).pvalue))
                else:
                    raw_ttc_ps.append(1.0)
            else:
                raw_ps.append(1.0)
                raw_ttc_ps.append(1.0)
                diffs_pp[pol] = 0.0

        holm_ps = dict(zip(non_ref_pols, holm_bonferroni(raw_ps)))
        holm_ttc_ps = dict(zip(non_ref_pols, holm_bonferroni(raw_ttc_ps)))
        raw_p_map = dict(zip(non_ref_pols, raw_ps))

        print(f"\n[Condition: {cond}]  (Paired Reference: {ref_label})")
        print(f"  {'Policy':<32} | {'Win Rate (W/N)':<16} | {'95% Wilson CI':<15} | {'Cap TTC':<7} | {'Overlap':<7} | {'Holm p_win (diff) / p_ttc'}")
        print("  " + "-" * 124)

        for pol in pols:
            p_recs = [r for r in c_recs if r["policy"] == pol]
            n = len(p_recs)
            wins = sum(r["captured"] for r in p_recs)
            wr = (wins / n) * 100.0 if n > 0 else 0.0
            lo, hi = wilson_ci(wins, n)
            cap_ttcs = [r["ttc"] for r in p_recs if r["captured"] == 1]
            m_ttc = float(np.mean(cap_ttcs)) if cap_ttcs else float("nan")
            m_ov = float(np.mean([r["overlap_steps"] for r in p_recs]))

            if pol == ref_label:
                p_str = "REF"
                rp, hp, htp, dpp = 1.0, 1.0, 1.0, 0.0
            else:
                rp = raw_p_map[pol]
                hp = holm_ps[pol]
                htp = holm_ttc_ps[pol]
                dpp = diffs_pp[pol]
                sig = "***" if hp < 0.001 else ("**" if hp < 0.01 else ("*" if hp < 0.05 else "ns"))
                tsig = "***" if htp < 0.001 else ("**" if htp < 0.01 else ("*" if htp < 0.05 else "ns"))
                p_str = f"p={hp:.4f}({sig},{dpp:+.1f}pp) | ttc_p={htp:.4f}({tsig})"

            ttc_s = f"{m_ttc:6.1f}" if not math.isnan(m_ttc) else "   N/A"
            print(f"  {pol:<32} | {wr:5.1f}% ({wins:>3}/{n:<3}) | [{lo:4.1f}%, {hi:4.1f}%] | {ttc_s}  | {m_ov:6.1f}  | {p_str}")

            summary_rows.append({
                "suite": suite, "condition": cond, "policy": pol,
                "episodes": n, "wins": wins, "win_rate_pct": round(wr, 2),
                "ci_95_low": round(lo, 2), "ci_95_high": round(hi, 2),
                "captured_ttc": round(m_ttc, 1) if not math.isnan(m_ttc) else "",
                "mean_overlap_steps": round(m_ov, 2),
                "mcnemar_p_raw": round(rp, 5),
                "mcnemar_p_holm": round(hp, 5),
                "wilcoxon_ttc_p_holm": round(htp, 5),
                "ref_minus_pol_pp": round(dpp, 2),
            })

    with open(sum_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"\n[Saved] {raw_path}")
    print(f"[Saved] {sum_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", type=str, default="gate", choices=["gate", "regimes", "highpower", "scaling"])
    p.add_argument("--n-episodes", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=800)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out-dir", type=str, default=os.path.join(PARENT_DIR, "results_option_2"))
    args = p.parse_args()

    tasks, ref_label = build_tasks(args.suite, args.n_episodes, args.max_steps)
    print(f"[Option 2] Launching suite='{args.suite}' | {len(tasks)} episodes across {args.workers} CPU workers...", flush=True)
    t0 = time.perf_counter()
    records = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_worker_run, t) for t in tasks]
        for fut in as_completed(futs):
            records.append(fut.result())
            done += 1
            if done % max(1, len(tasks) // 10) == 0 or done == len(tasks):
                el = time.perf_counter() - t0
                eta = (len(tasks) - done) / max(1e-3, done / max(1e-3, el))
                print(f"  Progress: {done}/{len(tasks)} ({done*100.0/len(tasks):.0f}%) | {el:.1f}s elapsed | ETA {eta:.1f}s", flush=True)

    summarize_and_save(records, args.suite, ref_label, args.out_dir)


if __name__ == "__main__":
    main()
