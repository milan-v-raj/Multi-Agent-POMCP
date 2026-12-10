# Conference Results Package — Option 2 (`GeoCut-BS`)

This is the workspace mirror of the audited Option 2 experimental and publication package (`9,100` paired MuJoCo 3-DOF unicycle episodes + `490`-episode Week-1 Gate + `22,318`-tick Core-0 isolated single-thread timing benchmark + `7/7` passing zero-leakage audit tests).

## Key Audited Files

- **Raw & Summary CSVs:**
  - `project/results_option_2/option2_highpower_summary.csv` (`4,000` eps, $N=500$/evader)
  - `project/results_option_2/option2_regimes_summary.csv` (`3,500` eps, 4 evaders $\times$ 7 contenders)
  - `project/results_option_2/option2_scaling_summary.csv` (`1,600` eps, $N=3$ & $\alpha=1.20$)
  - `project/results_option_2/option2_isolated_latency.csv` (Core-0 pinned single-thread timing)
  - `project/results_option_2/gate/option2_gate_summary.csv` (`490`-episode Week-1 Gate)
- **Camera-Ready 300-DPI IEEE Figures (`PDF` & `PNG`):**
  - `project/results_option_2/figures/fig_o2_highpower.pdf` (`.png`)
  - `project/results_option_2/figures/fig_o2_regimes.pdf` (`.png`)
  - `project/results_option_2/figures/fig_o2_scaling.pdf` (`.png`)
  - `project/results_option_2/figures/fig_o2_isolated_latency.pdf` (`.png`)
- **Trained Checkpoints:**
  - Independent 3-seed RL-Adaptive Evader: `project/rl_evader_weights/rl_evader_seed{0,1,2}.pth`
  - Fair 3-seed Hierarchical Subgoal MAPPO: `project/hier_mappo_weights/hier_mappo_seed{0,1,2}.pth`
- **Audit Suite (7/7 PASS):** `project/tests/test_option_c_audit.py`

## Headline Summary (Honest Empirical Findings)

1. **High-Power (`N=500` paired eps/evader, Holm-Bonferroni corrected):**
   - **Goal-Seeking Breach:** `GeoCut-BS (Ours)` achieves **90.4%** win rate (`TTC 265.3`) vs `Euclidean Voronoi + BS-PF` (`88.0%`, `TTC 329.0`, $p_{\text{ttc}}<0.0001^{***}$), `Geodesic Voronoi + BS-PF` (`87.4%`, `TTC 303.6`, $p_{\text{ttc}}<0.0001^{***}$), and `Hierarchical MAPPO (3-Seed)` (`62.6%`, `TTC 309.9`, $p_{\text{win}}<0.0001^{***}$).
   - **Independent 3-Seed RL-Adaptive Evader:** `GeoCut-BS (Ours)` achieves **99.8%** (`TTC 287.2`, lowest overlap `7.9`) vs `Euclidean Voronoi + BS-PF` (`98.4%`, $p_{\text{win}}=0.0391^*$, $p_{\text{ttc}}<0.0001^{***}$), `Geodesic Voronoi + BS-PF` (`96.2%`, $p_{\text{win}}=0.0001^{***}$, $p_{\text{ttc}}<0.0001^{***}$), and `Hierarchical MAPPO` (`70.2%`, $p_{\text{win}}<0.0001^{***}$).
2. **4-Regime Split (`3,500` eps, `7` contenders):**
   - `Geodesic Voronoi + BS-PF` leads containment win rate on pure fleeing (`75.2%` vs `65.6%`) and stealth (`89.6%` vs `87.2%`), macro-avg `87.4%` (`TTC 348.0`).
   - `GeoCut-BS (Ours)` leads Goal-Seeking (`93.6%`), RL-Adaptive (`100.0%`), and fastest planning/coordination TTC (`317.4` macro-avg, `86.6%` win rate), beating `GS-DAG-POMCP` (`85.4%`), `Euclidean Voronoi + BS-PF` (`84.6%`), `Reactive A*` (`79.6%`), `POMCPOW (N=40)` (`73.2%`), and `Hierarchical MAPPO` (`60.6%`).
3. **Scaling (`1,600` eps, $N=3$ & $\alpha=1.20$):**
   - `GeoCut-BS` achieves fastest TTC across $N=3$ (`272.2` fleeing, `207.6` Goal-Seeking) and #1 win rate on `Fast 1.2x Goal-Seeking` (`90.0%`, `TTC 257.9` vs `322.1/326.4`, $p_{\text{ttc}} \le 0.0399^*$), while `Geodesic Voronoi + BS-PF` leads win rate on $N=3$ (`92.0%`/`97.0%`) and `Fast 1.2x` fleeing (`81.0%`).
4. **Isolated Single-Core Latency (CPU Core 0, 1 Thread):**
   - `GeoCut-BS`: **`1.906 ms` mean | `0.702 ms` median | `8.182 ms` p95 (`524.6 Hz`)** — `6.93x` faster mean and `16.86x` lower p95 than `POMCPOW (N=40)` (`13.200 ms` mean, `137.976 ms` p95), and `2.00x` faster than `GS-DAG-POMCP` (`3.821 ms` mean, `24.201 ms` p95).
