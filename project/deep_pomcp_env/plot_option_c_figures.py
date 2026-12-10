"""
Camera-Ready IEEE Double-Column Figure Generator for Option C Paper (GS-DAG-POMCP).

Reads CSV summaries from `project/results_option_c/final_conference/` and outputs
publication-grade 300-DPI PDF & PNG plots (Okabe-Ito colorblind-safe palette,
IEEE 8.5pt serif typography, Type-42 embedded fonts):
  - fig2_ablation_ladder.pdf/.png          (Suite 1: Component Ablation + Bandwidth, N=250/policy)
  - fig3_main_mujoco.pdf/.png              (Suite 2: Per-map + Held-Out Procedural vs Baselines + MAPPO)
  - fig4_pareto_latency.pdf/.png           (Suite 4: Wall-Clock ms/step vs Capture Rate Pareto)
  - fig5_robustness_generalization.pdf/.png(Suites 3 & 5: Wireless Stress + Sim2Real/Fast/N=3 Scaling)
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

PALETTE = [
    "#0072B2",  # Blue (Reactive A*)
    "#D55E00",  # Vermilion (Voronoi)
    "#CC79A7",  # Purple (POMCPOW)
    "#E69F00",  # Orange (MAPPO)
    "#56B4E9",  # Sky blue (Deep-POMCP)
    "#7F8C8D",  # Slate gray (ET-DAG)
    "#4D4D4D",  # Charcoal
]
OURS_COLOR = "#009E73"  # Exclusive Emerald Green for GS-DAG-POMCP (Ours)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def plot_ablation_ladder(res_dir: str, fig_dir: str):
    path = os.path.join(res_dir, "option_c_gs_ablation_summary.csv")
    if not os.path.exists(path):
        print(f"[Skip] Missing {path}")
        return
    df = pd.read_csv(path)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.8), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.16})

    y = np.arange(len(df))
    wrs = df["win_rate_pct"].values
    err_lo = np.maximum(0.0, wrs - df["ci_95_low"].values)
    err_hi = np.maximum(0.0, df["ci_95_high"].values - wrs)
    colors = [
        OURS_COLOR if "Full, Ours" in p else ("#56B4E9" if "Zero-Comm" in p else "#7F8C8D")
        for p in df["policy"]
    ]

    ax1.barh(y, wrs, xerr=[err_lo, err_hi], color=colors, edgecolor="#222222", linewidth=0.6, capsize=2.5, height=0.62)
    ax1.set_yticks(y)
    ax1.set_yticklabels(df["policy"].tolist())
    ax1.invert_yaxis()
    ax1.set_xlabel("Capture Win Rate (%)  [95% CI]")
    ax1.set_title("(a) Controlled Component Ablation")
    ax1.set_xlim(0, 102)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    for i, (val, pval) in enumerate(zip(wrs, df["mcnemar_p_vs_ref"].values)):
        is_ref = "Full, Ours" in df["policy"].iloc[i]
        star = "" if is_ref else ("***" if pval < 0.001 else ("**" if pval < 0.01 else ("*" if pval < 0.05 else "")))
        ax1.text(val + err_hi[i] + 1.4, i, f"{val:.1f}%{(' ' + star) if star else ''}", va="center", fontsize=7.0, fontweight="bold" if is_ref else "normal")

    ovs = df["mean_overlap_steps"].values
    ax2.barh(y, ovs, color=colors, edgecolor="#222222", linewidth=0.6, height=0.62)
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(y))
    ax2.invert_yaxis()
    ax2.set_xlabel("Overlap Steps (<50 px) & Radio Load")
    ax2.set_title("(b) Corridor Separation & Bandwidth")
    ax2.set_xlim(0, max(ovs) * 1.48)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    for i, (ov, bw) in enumerate(zip(ovs, df["mean_bandwidth_Bps"].values)):
        ax2.text(ov + 2.5, i, f"{ov:.1f} ({bw:.0f} B/s)", va="center", fontsize=6.7)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fig_dir, f"fig2_ablation_ladder.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("[Saved] fig2_ablation_ladder.pdf/.png")


def plot_main_benchmark(res_dir: str, fig_dir: str):
    raw_path = os.path.join(res_dir, "option_c_main_raw.csv")
    if not os.path.exists(raw_path):
        print(f"[Skip] Missing {raw_path}")
        return
    df = pd.read_csv(raw_path)
    maps = list(dict.fromkeys(df["preset"].tolist()))
    policies = list(dict.fromkeys(df["policy"].tolist()))

    fig, ax = plt.subplots(figsize=(7.16, 3.0), dpi=300)
    x = np.arange(len(maps))
    width = 0.80 / max(1, len(policies))

    for idx, pol in enumerate(policies):
        vals = []
        for m in maps:
            sub = df[(df["policy"] == pol) & (df["preset"] == m)]
            vals.append(sub["captured"].mean() * 100.0 if len(sub) > 0 else 0.0)
        offset = (idx - (len(policies) - 1) / 2.0) * width
        is_ours = "GS-DAG-POMCP" in pol
        col = OURS_COLOR if is_ours else PALETTE[idx % len(PALETTE)]
        ax.bar(
            x + offset, vals, width=width * 0.92, label=pol, color=col,
            edgecolor="#111111", linewidth=0.8 if is_ours else 0.45
        )

    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", " ").title() + ("*" if "procedural" in m else "") for m in maps])
    ax.set_ylabel("MuJoCo Capture Win Rate (%)")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncol=4 if len(policies) > 6 else 3, loc="upper center", bbox_to_anchor=(0.5, 1.24), frameon=False)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fig_dir, f"fig3_main_mujoco.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("[Saved] fig3_main_mujoco.pdf/.png")


def plot_pareto(res_dir: str, fig_dir: str):
    path = os.path.join(res_dir, "option_c_pareto_summary.csv")
    if not os.path.exists(path):
        print(f"[Skip] Missing {path}")
        return
    df = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(3.5, 2.7), dpi=300)

    families = [
        ("POMCPOW", "POMCPOW (Sunberg 2018)", PALETTE[2], "s"),
        ("GS-Tree-POMCP", "GS-Tree-POMCP (No DAG/PETC)", PALETTE[3], "^"),
        ("GS-DAG-POMCP", "GS-DAG-POMCP (Bellman DAG+PETC, Ours)", OURS_COLOR, "o"),
    ]
    for prefix, label, color, marker in families:
        sub = df[df["policy"].str.startswith(prefix)].sort_values("mean_plan_ms_per_step")
        if len(sub) == 0:
            continue
        ax.plot(sub["mean_plan_ms_per_step"], sub["win_rate_pct"], marker=marker, color=color, linewidth=1.7, markersize=5.2, label=label)

    ax.axvline(50.0, color="#CC0000", linestyle=":", linewidth=1.1, label="20 Hz Real-Time Limit (50 ms)")
    ax.set_xlabel("Mean Planning Latency (ms / step)")
    ax.set_ylabel("MuJoCo Capture Win Rate (%)")
    ax.set_title("Compute-Performance Pareto Frontier")
    ax.set_ylim(44, 71)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", loc="lower right", fontsize=6.3)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fig_dir, f"fig4_pareto_latency.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("[Saved] fig4_pareto_latency.pdf/.png")


def plot_robustness_and_generalization(res_dir: str, fig_dir: str):
    wire_p = os.path.join(res_dir, "option_c_wireless_summary.csv")
    gen_p = os.path.join(res_dir, "option_c_generalization_summary.csv")
    if not os.path.exists(wire_p) and not os.path.exists(gen_p):
        print("[Skip] Missing wireless and generalization summaries")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.75), dpi=300)

    if os.path.exists(wire_p):
        wdf = pd.read_csv(wire_p)
        x = np.arange(len(wdf))
        wrs = wdf["win_rate_pct"].values
        err_lo = np.maximum(0.0, wrs - wdf["ci_95_low"].values)
        err_hi = np.maximum(0.0, wdf["ci_95_high"].values - wrs)
        short_lbl = {
            "p_drop=0%, lat=0ms": "0% drop\n0 ms",
            "p_drop=20%, lat=0ms": "20% drop\n0 ms",
            "p_drop=50%, lat=0ms": "50% drop\n0 ms",
            "p_drop=0%, lat=80ms": "0% drop\n80 ms",
            "p_drop=0%, lat=160ms": "0% drop\n160 ms",
            "Zero-Comm (0 B/s)": "Blackout\n(0 B/s)",
        }
        ax1.bar(x, wrs, yerr=[err_lo, err_hi], capsize=2.5, color="#0072B2", edgecolor="#222222", linewidth=0.5, width=0.56)
        ax1.set_xticks(x)
        ax1.set_xticklabels([short_lbl.get(s, s) for s in wdf["policy"]], fontsize=6.8)
        ax1.set_ylabel("MuJoCo Capture Win Rate (%)")
        ax1.set_title("(a) Wireless Dropout & Latency Robustness")
        ax1.set_ylim(0, 108)
        ax1.grid(axis="y", linestyle="--", alpha=0.35)

    if os.path.exists(gen_p):
        gdf = pd.read_csv(gen_p)
        conds = list(dict.fromkeys(gdf["condition"].tolist()))
        pols = list(dict.fromkeys(gdf["policy"].tolist()))
        x = np.arange(len(conds))
        w = 0.78 / max(1, len(pols))
        cond_labels = {
            "minimax_noisy_sim2real": "Held-Out Evader\n+ Sim2Real Noise",
            "fast_evader_alpha1.20": "Fast Evader\n(alpha=1.20)",
            "n3_pursuers_scaling": "Team Scaling\n(N=3 Pursuers)",
        }
        for idx, pol in enumerate(pols):
            vals = []
            for c in conds:
                sub = gdf[(gdf["condition"] == c) & (gdf["policy"] == pol)]
                vals.append(float(sub["win_rate_pct"].iloc[0]) if len(sub) > 0 else 0.0)
            off = (idx - (len(pols) - 1) / 2.0) * w
            col = OURS_COLOR if "GS-DAG" in pol else PALETTE[idx % len(PALETTE)]
            ax2.bar(x + off, vals, width=w * 0.90, label=pol, color=col, edgecolor="#222222", linewidth=0.5)
        ax2.set_xticks(x)
        ax2.set_xticklabels([cond_labels.get(c, c) for c in conds], fontsize=7.0)
        ax2.set_ylabel("MuJoCo Capture Win Rate (%)")
        ax2.set_title("(b) Generalization, Speed Stress & N=3 Scaling")
        ax2.set_ylim(0, 118)
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        ax2.legend(ncol=2, frameon=False, loc="upper center", fontsize=6.5)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fig_dir, f"fig5_robustness_generalization.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("[Saved] fig5_robustness_generalization.pdf/.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--res-dir", type=str, default=os.path.join(PARENT_DIR, "results_option_c", "final_conference"))
    args = parser.parse_args()
    fig_dir = os.path.join(args.res_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    plot_ablation_ladder(args.res_dir, fig_dir)
    plot_main_benchmark(args.res_dir, fig_dir)
    plot_pareto(args.res_dir, fig_dir)
    plot_robustness_and_generalization(args.res_dir, fig_dir)


if __name__ == "__main__":
    main()
