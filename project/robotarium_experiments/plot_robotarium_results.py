"""
Camera-Ready IEEE Trajectory & Telemetry Plotter for Robotarium Experiments.

Works identically on:
  - Local `rps` simulator outputs (`project/robotarium_experiments/sim_test_outputs/`), AND
  - Real GTernal physical hardware telemetry downloaded from the Robotarium portal
    (`exp1_geocut_bs_trajectories.npy`, `exp2_geodesic_voronoi_trajectories.npy`,
     `exp3_n3_geocut_bs_trajectories.npy` + `*_summary.txt`).

Usage:
    python plot_robotarium_results.py --data-dir "d:/Btech Project/project/robotarium_experiments/sim_test_outputs" --tag sim
    python plot_robotarium_results.py --data-dir "path/to/downloaded_hardware_data" --tag hardware
"""

import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 7.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

ARENA_OBS = {
    "figure_8": [(-0.56, -0.26, -0.20, 0.26), (0.20, -0.26, 0.56, 0.26)],
    "u_trap": [(-0.18, -0.34, 0.18, 0.34), (-0.78, 0.22, -0.44, 0.44), (0.44, -0.44, 0.78, -0.22)],
    "bimodal_fork": [(-0.14, -0.36, 0.14, 0.36), (-0.92, -0.36, -0.66, -0.08), (0.66, 0.08, 0.92, 0.36)],
}


def check_obstacle_penetration(trajs, label):
    """Audit check: verify physical robot centers never penetrate virtual obstacle interiors."""
    max_pen = 0
    for rec in trajs:
        obs_list = ARENA_OBS.get(rec["arena"], [])
        poses = rec["poses"]  # (T, 3, N)
        for t in range(poses.shape[0]):
            for i in range(poses.shape[2]):
                x, y = float(poses[t, 0, i]), float(poses[t, 1, i])
                for (x0, y0, x1, y1) in obs_list:
                    if x0 < x < x1 and y0 < y < y1:
                        max_pen += 1
    print(f"[Audit] {label}: virtual-obstacle interior penetrations = {max_pen}")
    return max_pen


def plot_panel(ax, rec, title, num_hunters):
    poses = rec["poses"]     # (T, 3, N)
    bmeans = rec["bmeans"]   # (T, 2)
    arena = rec["arena"]
    obs_list = ARENA_OBS.get(arena, [])

    ax.set_xlim(-1.62, 1.62)
    ax.set_ylim(-1.02, 1.02)
    ax.set_aspect("equal")

    # Arena border
    ax.add_patch(patches.Rectangle((-1.6, -1.0), 3.2, 2.0, fill=False, edgecolor="#111111", linewidth=1.2))
    # Virtual obstacles
    for (x0, y0, x1, y1) in obs_list:
        ax.add_patch(patches.Rectangle(
            (x0, y0), x1 - x0, y1 - y0,
            facecolor="#34495E", edgecolor="#1A252F", linewidth=0.9, alpha=0.85, zorder=2
        ))

    h_cols = ["#009E73", "#0072B2", "#CC79A7"]
    # Plot trajectories
    for i in range(num_hunters):
        ax.plot(poses[:, 0, i], poses[:, 1, i], color=h_cols[i % 3], linewidth=1.35, alpha=0.88,
                label=f"Pursuer {i+1}" if i < 3 else None, zorder=3)
        ax.scatter(poses[0, 0, i], poses[0, 1, i], color=h_cols[i % 3], marker="o", s=22, edgecolor="k", linewidth=0.5, zorder=5)
        ax.scatter(poses[-1, 0, i], poses[-1, 1, i], color=h_cols[i % 3], marker="^", s=34, edgecolor="k", linewidth=0.6, zorder=6)

    ev_id = num_hunters
    ax.plot(poses[:, 0, ev_id], poses[:, 1, ev_id], color="#D55E00", linewidth=1.4, linestyle="--", alpha=0.9, label="Evader", zorder=3)
    ax.scatter(poses[0, 0, ev_id], poses[0, 1, ev_id], color="#D55E00", marker="s", s=24, edgecolor="k", linewidth=0.5, zorder=5)
    ax.scatter(poses[-1, 0, ev_id], poses[-1, 1, ev_id], color="#D55E00", marker="X", s=46, edgecolor="k", linewidth=0.6, zorder=6)

    # Belief mean trajectory (BS-PF)
    valid_b = ~np.isnan(bmeans[:, 0])
    if np.any(valid_b):
        ax.plot(bmeans[valid_b, 0], bmeans[valid_b, 1], color="#E69F00", linewidth=0.8, linestyle=":", alpha=0.75, label="BS-PF Belief", zorder=2)

    if rec["captured"]:
        circ = patches.Circle((poses[-1, 0, ev_id], poses[-1, 1, ev_id]), 0.28, fill=False,
                              edgecolor="#009E73", linestyle="-", linewidth=1.1, zorder=5)
        ax.add_patch(circ)

    status = f"Captured ({rec['ttc_steps']*0.033:.1f}s)" if rec["captured"] else f"Timeout ({rec['ttc_steps']*0.033:.1f}s)"
    ax.set_title(f"{title}\n{arena}: {status}", fontsize=7.8, pad=3)
    ax.set_xticks([-1.5, 0.0, 1.5])
    ax.set_yticks([-1.0, 0.0, 1.0])
    ax.tick_params(length=2.5, pad=1.5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--tag", type=str, default="sim")
    args = p.parse_args()

    p1 = os.path.join(args.data_dir, "exp1_geocut_bs_trajectories.npy")
    p2 = os.path.join(args.data_dir, "exp2_geodesic_voronoi_trajectories.npy")
    p3 = os.path.join(args.data_dir, "exp3_n3_geocut_bs_trajectories.npy")

    t1 = np.load(p1, allow_pickle=True)
    t2 = np.load(p2, allow_pickle=True)
    t3 = np.load(p3, allow_pickle=True)

    check_obstacle_penetration(t1, "Exp 1 (GeoCut-BS N=2)")
    check_obstacle_penetration(t2, "Exp 2 (Geodesic Voronoi N=2)")
    check_obstacle_penetration(t3, "Exp 3 (GeoCut-BS N=3)")

    fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.65), dpi=300)
    # Row 0: Exp 1 GeoCut-BS (3 trials) + Exp 3 N=3 figure_8
    for k in range(3):
        plot_panel(axes[0, k], t1[k], "GeoCut-BS (N=2)", 2)
    plot_panel(axes[0, 3], t3[0], "GeoCut-BS (N=3)", 3)

    # Row 1: Exp 2 Geodesic Voronoi (3 paired trials) + Exp 3 N=3 u_trap
    for k in range(3):
        plot_panel(axes[1, k], t2[k], "Geodesic Voronoi (N=2)", 2)
    plot_panel(axes[1, 3], t3[1], "GeoCut-BS (N=3)", 3)

    handles, labels = axes[0, 3].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.04), frameon=False, fontsize=7.5)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    for ext in ("pdf", "png"):
        out = os.path.join(args.data_dir, f"fig_robotarium_{args.tag}_trajectories.{ext}")
        fig.savefig(out, bbox_inches="tight", dpi=300)
        print(f"[Saved] {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
