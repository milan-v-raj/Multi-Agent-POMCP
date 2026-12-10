"""
Camera-Ready IEEE Double-Column Figure Generator for Option 2 (GeoCut-BS).

Reads audited CSVs from `project/results_option_2/` and outputs 300-DPI PDF & PNG
figures with clean Okabe-Ito colorblind-safe palette and zero label overlap:
  - fig_o2_regimes.pdf/.png          (4 Diverse Evader Regimes x 7 Contenders)
  - fig_o2_highpower.pdf/.png        (N=500/Evader High-Power Win Rate & TTC)
  - fig_o2_scaling.pdf/.png          (N=3 Multi-Sector Scaling & Fast Evader alpha=1.20)
  - fig_o2_isolated_latency.pdf/.png (Pinned Single-Core Mean/Median/p95 Latency)
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)

COLORS = {
    "Reactive A*": "#0072B2",
    "Euclidean Voronoi + BS-PF": "#D55E00",
    "Geodesic Voronoi + BS-PF": "#E69F00",
    "POMCPOW (N=40)": "#CC79A7",
    "Hierarchical MAPPO (3-Seed)": "#56B4E9",
    "Hierarchical MAPPO (CTDE)": "#56B4E9",
    "GS-DAG-POMCP (Ours + MCTS)": "#7F8C8D",
    "GS-DAG-POMCP (Ours + MCTS N=20)": "#7F8C8D",
    "GeoCut-BS (Ours)": "#009E73",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _star(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def plot_regimes(res_dir: str, fig_dir: str):
    path = os.path.join(res_dir, "option2_regimes_summary.csv")
    if not os.path.exists(path):
        print(f"[Skip] {path}")
        return
    df = pd.read_csv(path)
    conds = list(dict.fromkeys(df["condition"].tolist()))
    pols = list(dict.fromkeys(df["policy"].tolist()))
    cond_lbl = {
        "evader_geodesic": "Geodesic Fleeing\n(Voronoi Turf)",
        "evader_goal_seeking": "Goal-Seeking\n(Perimeter Breach)",
        "evader_stealth": "Stealth Hiding\n(Hide-and-Seek)",
        "evader_rl_adaptive": "RL-Adaptive\n(3-Seed PPO)",
    }

    fig, ax = plt.subplots(figsize=(7.16, 3.25), dpi=300)
    x = np.arange(len(conds))
    w = 0.82 / max(1, len(pols))

    for idx, pol in enumerate(pols):
        vals, elo, ehi = [], [], []
        for c in conds:
            sub = df[(df["condition"] == c) & (df["policy"] == pol)]
            if len(sub) > 0:
                v = float(sub["win_rate_pct"].iloc[0])
                vals.append(v)
                elo.append(max(0.0, v - float(sub["ci_95_low"].iloc[0])))
                ehi.append(max(0.0, float(sub["ci_95_high"].iloc[0]) - v))
            else:
                vals.append(0.0); elo.append(0.0); ehi.append(0.0)
        off = (idx - (len(pols) - 1) / 2.0) * w
        is_ours = pol == "GeoCut-BS (Ours)"
        ax.bar(
            x + off, vals, yerr=[elo, ehi], width=w * 0.90, capsize=1.8,
            label=pol, color=COLORS.get(pol, "#4D4D4D"),
            edgecolor="#111111", linewidth=0.85 if is_ours else 0.45,
            error_kw={"elinewidth": 0.7}
        )

    ax.set_xticks(x)
    ax.set_xticklabels([cond_lbl.get(c, c) for c in conds])
    ax.set_ylabel("Capture Win Rate (%)  [95% CI]")
    ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncol=4 if len(pols) > 6 else 3, loc="upper center", bbox_to_anchor=(0.5, 1.25), frameon=False)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fig_dir, f"fig_o2_regimes.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("[Saved] fig_o2_regimes.pdf/.png")


def plot_highpower(res_dir: str, fig_dir: str):
    path = os.path.join(res_dir, "option2_highpower_summary.csv")
    if not os.path.exists(path):
        print(f"[Skip] {path}")
        return
    df = pd.read_csv(path)
    conds = list(dict.fromkeys(df["condition"].tolist()))
    pols = list(dict.fromkeys(df["policy"].tolist()))
    cond_lbl = {
        "highpower_goal_seeking": "Goal-Seeking Breach\n(N=500 paired eps)",
        "highpower_rl_adaptive": "RL-Adaptive (3-Seed)\n(N=500 paired eps)",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.85), dpi=300)
    x = np.arange(len(conds))
    w = 0.78 / max(1, len(pols))

    for idx, pol in enumerate(pols):
        wrs, elo, ehi, ttcs = [], [], [], []
        for c in conds:
            sub = df[(df["condition"] == c) & (df["policy"] == pol)]
            v = float(sub["win_rate_pct"].iloc[0])
            wrs.append(v)
            elo.append(max(0.0, v - float(sub["ci_95_low"].iloc[0])))
            ehi.append(max(0.0, float(sub["ci_95_high"].iloc[0]) - v))
            ttcs.append(float(sub["captured_ttc"].iloc[0]))
        off = (idx - (len(pols) - 1) / 2.0) * w
        is_ours = pol == "GeoCut-BS (Ours)"
        col = COLORS.get(pol, "#4D4D4D")
        ax1.bar(x + off, wrs, yerr=[elo, ehi], width=w * 0.88, capsize=2.0, label=pol, color=col,
                edgecolor="#111111", linewidth=0.85 if is_ours else 0.45, error_kw={"elinewidth": 0.75})
        ax2.bar(x + off, ttcs, width=w * 0.88, label=pol, color=col,
                edgecolor="#111111", linewidth=0.85 if is_ours else 0.45)

        for ci_idx, (v, hi_e, t) in enumerate(zip(wrs, ehi, ttcs)):
            ax1.text(x[ci_idx] + off, v + hi_e + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold" if is_ours else "normal")
            ax2.text(x[ci_idx] + off, t + 6.0, f"{t:.0f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold" if is_ours else "normal")

    ax1.set_xticks(x)
    ax1.set_xticklabels([cond_lbl.get(c, c) for c in conds])
    ax1.set_ylabel("Capture Win Rate (%)  [95% CI]")
    ax1.set_title("(a) High-Power Capture Win Rate")
    ax1.set_ylim(0, 114)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2.set_xticks(x)
    ax2.set_xticklabels([cond_lbl.get(c, c) for c in conds])
    ax2.set_ylabel("Mean Captured TTC (Steps, Lower = Faster)")
    ax2.set_title("(b) High-Power Interception Speed")
    ax2.set_ylim(0, max(df["captured_ttc"].max() * 1.18, 420))
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.07), frameon=False)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fig_dir, f"fig_o2_highpower.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("[Saved] fig_o2_highpower.pdf/.png")


def plot_scaling(res_dir: str, fig_dir: str):
    path = os.path.join(res_dir, "option2_scaling_summary.csv")
    if not os.path.exists(path):
        print(f"[Skip] {path}")
        return
    df = pd.read_csv(path)
    pols = list(dict.fromkeys(df["policy"].tolist()))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.8), dpi=300)
    for ax, conds, title, lbls in [
        (ax1, ["n3_geodesic", "n3_goal_seeking"], r"(a) Multi-Sector Team Scaling ($N=3$ Pursuers)",
         {"n3_geodesic": "$N=3$ vs Geodesic\nFleeing", "n3_goal_seeking": "$N=3$ vs Goal-Seeking\nBreach"}),
        (ax2, ["fast1.20_geodesic", "fast1.20_goal_seeking"], r"(b) Agile Speed Stress ($\alpha=1.20$)",
         {"fast1.20_geodesic": r"Fast $1.2\times$ Geodesic" + "\nFleeing", "fast1.20_goal_seeking": r"Fast $1.2\times$ Goal-Seeking" + "\nBreach"}),
    ]:
        x = np.arange(len(conds))
        w = 0.78 / max(1, len(pols))
        for idx, pol in enumerate(pols):
            vals, elo, ehi = [], [], []
            for c in conds:
                sub = df[(df["condition"] == c) & (df["policy"] == pol)]
                v = float(sub["win_rate_pct"].iloc[0]) if len(sub) > 0 else 0.0
                vals.append(v)
                elo.append(max(0.0, v - float(sub["ci_95_low"].iloc[0])) if len(sub) > 0 else 0.0)
                ehi.append(max(0.0, float(sub["ci_95_high"].iloc[0]) - v) if len(sub) > 0 else 0.0)
            off = (idx - (len(pols) - 1) / 2.0) * w
            is_ours = pol == "GeoCut-BS (Ours)"
            ax.bar(x + off, vals, yerr=[elo, ehi], width=w * 0.88, capsize=2.0, label=pol,
                   color=COLORS.get(pol, "#4D4D4D"), edgecolor="#111111", linewidth=0.85 if is_ours else 0.45,
                   error_kw={"elinewidth": 0.75})
            for ci_idx, (v, hi_e) in enumerate(zip(vals, ehi)):
                ax.text(x[ci_idx] + off, v + hi_e + 1.5, f"{v:.0f}%", ha="center", va="bottom",
                        fontsize=6.4, fontweight="bold" if is_ours else "normal")
        ax.set_xticks(x)
        ax.set_xticklabels([lbls.get(c, c) for c in conds])
        ax.set_ylabel("Capture Win Rate (%)")
        ax.set_title(title)
        ax.set_ylim(0, 114)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.07), frameon=False)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fig_dir, f"fig_o2_scaling.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("[Saved] fig_o2_scaling.pdf/.png")


def plot_isolated_latency(res_dir: str, fig_dir: str):
    path = os.path.join(res_dir, "option2_isolated_latency.csv")
    if not os.path.exists(path):
        print(f"[Skip] {path}")
        return
    df = pd.read_csv(path).sort_values("mean_ms").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.8, 3.0), dpi=300)
    y = np.arange(len(df))
    cols = [COLORS.get(p, "#7F8C8D") for p in df["policy"]]
    means = df["mean_ms"].values
    p95s = df["p95_ms"].values
    hzs = df["effective_hz"].values

    ax.set_xscale("log")
    left_base = 0.3
    ax.barh(
        y, np.maximum(means - left_base, 0.05), left=left_base,
        color=cols, edgecolor="#222222", linewidth=0.6, height=0.58, label="Mean latency"
    )
    for i in range(len(df)):
        ax.plot([means[i], p95s[i]], [i, i], color="#222222", linewidth=1.1, zorder=4)
    ax.scatter(p95s, y, color="#111111", marker="D", s=24, zorder=5, label="p95 tail latency")
    ax.axvline(10.0, color="#0072B2", linestyle="--", linewidth=1.0, label="100 Hz (10 ms)")
    ax.axvline(50.0, color="#CC0000", linestyle=":", linewidth=1.2, label="20 Hz (50 ms)")

    ax.set_yticks(y)
    ax.set_yticklabels(df["policy"].tolist(), fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlabel("Isolated Single-Core Latency (ms / step, log scale)")
    ax.set_title("Uncontended Single-Core Planning Latency (CPU Core 0, 1 Thread)", pad=22)
    ax.set_xlim(left_base, 1800.0)
    ticks = [0.5, 1, 2, 5, 10, 20, 50, 100, 500]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.grid(axis="x", which="major", linestyle="--", alpha=0.35)
    for i, (m, p95, hz) in enumerate(zip(means, p95s, hzs)):
        is_ours = df["policy"].iloc[i] == "GeoCut-BS (Ours)"
        ax.text(
            p95 * 1.14, i,
            f"mean {m:.2f} ms | p95 {p95:.1f} ms ({hz:.0f} Hz)",
            va="center", fontsize=6.9, fontweight="bold" if is_ours else "normal"
        )
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.14), frameon=False, fontsize=7.2)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fig_dir, f"fig_o2_isolated_latency.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("[Saved] fig_o2_isolated_latency.pdf/.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--res-dir", type=str, default=os.path.join(PARENT_DIR, "results_option_2"))
    args = p.parse_args()
    fig_dir = os.path.join(args.res_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    plot_regimes(args.res_dir, fig_dir)
    plot_highpower(args.res_dir, fig_dir)
    plot_scaling(args.res_dir, fig_dir)
    plot_isolated_latency(args.res_dir, fig_dir)


if __name__ == "__main__":
    main()
