# Conference Results Summary: GS-DAG-POMCP (Pure Belief Sharing, Zero Leakage)

All 5,450 audited paired MuJoCo 3-DOF unicycle episodes (`results_option_c/final_conference/`), 4 camera-ready 300-DPI IEEE PDF/PNG figures (`results_option_c/final_conference/figures/`), 3 trained MAPPO checkpoints (`mappo_weights/`), ROS 2 Humble + Gazebo multi-TurtleBot3 launch/world files (`ros2_bridge/`), and 6 passing zero-leakage audit unit tests (`project/tests/test_option_c_audit.py`) are complete and verified.

See the full report with embedded figures in the artifact `option_c_conference_results.md`, or inspect the CSVs directly in `project/results_option_c/final_conference/`.

## Headline Audited Numbers (2.6 m Sensor Range, Identical SharedUnicycleNavigator Parity)
- **Suite 1 — Controlled Component Ablation (1,500 eps, N=250/policy):**
  - `GS Base (Shortest Path Only)`: **64.0%** (160/250, overlap 112.9, $p=0.0071^{**}$)
  - `+ Shadow PF (BS-PF Only)`: **64.0%** (160/250, overlap 73.1, $p=0.0088^{**}$)
  - `+ Geodesic Cut-Off (No MCTS)`: **71.2%** (178/250, overlap 39.9)
  - `+ Tree MCTS (No DAG/PETC)`: **68.4%** (171/250, **12.01 ms/step**)
  - **`GS-DAG-POMCP (Full, Ours)`**: **73.6%** (184/250, overlap **44.0 (-61%)**, **8.03 ms/step = 125 Hz**, **272.6 B/s**)
  - **`GS-DAG-POMCP (Zero-Comm, 0 B/s)`**: **68.4%** (171/250, overlap **38.1**, **0.0 B/s**)
- **Suite 2 — Main MuJoCo Head-to-Head (1,750 eps, N=250/policy across 5 maps incl. unseen `procedural_clutter`):**
  - **`GS-DAG-POMCP (Ours)`**: **73.6%** (beats Voronoi on 4/5 maps: +14 pp `figure_8`, +8 pp `bimodal_fork`, +8 pp unseen `procedural_clutter`, +2 pp `dense_maze`; **9.86 ms/step**)
  - `Voronoi Pursuit (Zhou 2016)`: **70.4%** (176/250)
  - `Reactive A*`: **61.2%** ($p=0.0004^{***}$, +12.4 pp)
  - `POMCPOW (N=40)`: **52.8%** ($p<0.0001^{***}$, +20.8 pp, 2.5x slower at 24.61 ms/step)
  - `Deep-POMCP (Tree, N=20)`: **46.4%** ($p<0.0001^{***}$, +27.2 pp)
  - `ET-DAG-Deep-POMCP (N=20)`: **31.2%** ($p<0.0001^{***}$, +42.4 pp)
  - `MAPPO (CTDE, 3-Seed)`: **0.8%** ($p<0.0001^{***}$, +72.8 pp)
- **Suite 3 — Wireless Dropout & Latency (600 eps):** Zero statistically significant degradation under 20%–50% packet loss, 80–160 ms latency, or 0 B/s radio blackout (all $p \ge 0.18$).
- **Suite 4 — Compute-Performance Pareto (720 eps):** `GS-DAG-POMCP` dominates `GS-Tree-POMCP` at every budget (`N=10, 20, 40, 80`) and matches `POMCPOW (N=80)` peak (`65.0%`) at **41% lower latency** (`24.7 vs 42.2 ms/step`).
- **Suite 5 — Generalization, Sim2Real Noise, Speed Stress & N=3 Scaling (880 eps):**
  - Held-Out `MinimaxVisibilityEvader` + Sim2Real Noise + unseen `procedural_corridor`: **`GS-DAG-POMCP` #1 at 90.0%** (72/80, 7.14 ms/step = 140 Hz) vs Voronoi 87.5%, Reactive A\* 85.0%, POMCPOW 81.2%.
  - Fast Evader ($\alpha=1.20$): `GS-DAG-POMCP` 68.8% (351.7 TTC) vs POMCPOW 60.0%, Reactive A\* 67.5%, Voronoi 72.5%.
  - $N=3$ Scaling: `GS-DAG-POMCP` 81.7% (fastest TTC **324.5** vs Voronoi 367.0, POMCPOW 384.0; Voronoi reaches 93.3% — transparently documented as an $N \ge 3$ multi-sector role assignment limitation).
