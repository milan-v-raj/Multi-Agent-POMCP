# Georgia Tech Robotarium Hardware Submission Guide (Option 2: `GeoCut-BS` vs. `Geodesic Voronoi + BS-PF`)

All three self-contained experiment scripts in this folder have been validated end-to-end on the official **Robotarium Python Simulator (`rps` v2.1.0, 2026 API)** and passed `r.debug()` with:
- **0 inter-robot collision errors** (minimum center-to-center distance `0.279 m`, well above `0.135 m` collision diameter)
- **0 arena boundary violations** (`[-1.52, 1.52] × [-0.92, 0.92] m` CBF boundary envelope)
- **0 actuator limit warnings** (arc-preserving wheel-velocity clamping strictly `<= 12.0 rad/s < 12.5 rad/s`)
- **0 virtual-obstacle interior penetrations** across all 8 trials
- **100% native Robotarium dependencies** (`numpy`, `matplotlib`, `rps`, `cvxopt` — zero PyTorch required)

---

## Pre-Submission Local RPS Verification Summary

| Submission File | Robots (`N`) | Policy | Arenas (Paired) | Captures | Mean TTC | Min Robot Dist | Plan Latency (Mean / p95) | Sim Time | `r.debug()` Verdict |
|---|:---:|---|---|:---:|---:|---:|---:|---:|:---:|
| `robotarium_exp1_geocut_bs.py` | **3** (`2P + 1E`) | **`GeoCut-BS (Ours)`** | `figure_8`, `u_trap`, `bimodal_fork` | **3 / 3** | `17.15 s` | `0.279 m` | `0.62 / 2.51 ms` | `110.6 s` | **0 errors, 0 warnings** |
| `robotarium_exp2_geodesic_voronoi.py` | **3** (`2P + 1E`) | **`Geodesic Voronoi + BS-PF`** | `figure_8`, `u_trap`, `bimodal_fork` | **3 / 3** | `16.39 s` | `0.279 m` | `0.55 / 0.83 ms` | `120.8 s` | **0 errors, 0 warnings** |
| `robotarium_exp3_n3_geocut_bs.py` | **4** (`3P + 1E`) | **`GeoCut-BS N=3 (Ours)`** | `figure_8`, `u_trap` | **2 / 2** | **`13.40 s`** | `0.279 m` | `0.91 / 5.40 ms` | `62.2 s` | **0 errors, 0 warnings** |

---

## Exact Portal Upload Settings (https://www.robotarium.gatech.edu/)

Once your Robotarium account is approved, log in to your **Dashboard → Create Experiment** and submit each file below as its own experiment (upload **only** that single `.py` file and tick the **Main File** checkbox):

### Submission 1 — `GeoCut-BS` (`N = 2` Pursuers vs `1` Evader)
- **File to upload:** `project/robotarium_experiments/robotarium_exp1_geocut_bs.py` *(check Main File)*
- **Title:** `GeoCut-BS Occluded Multi-Robot Pursuit (N=2 Pursuers)`
- **Number of Robots:** `3`
- **Estimated Duration (seconds):** `240` *(sim takes ~111s; extra margin covers real-robot charging exit & Vicon staging)*
- **Description:** `Decentralized multi-robot pursuit-evasion under 1.05 m partial observability and virtual obstacles using GeoCut-BS and a 200-particle Bayesian Shadow Particle Filter (BS-PF), wrapped in unicycle CBF barrier certificates.`

### Submission 2 — `Geodesic Voronoi + BS-PF` (`N = 2` Paired Hardware Baseline)
- **File to upload:** `project/robotarium_experiments/robotarium_exp2_geodesic_voronoi.py` *(check Main File)*
- **Title:** `Geodesic Voronoi + BS-PF Occluded Pursuit Baseline (N=2 Pursuers)`
- **Number of Robots:** `3`
- **Estimated Duration (seconds):** `240`
- **Description:** `Paired hardware baseline for Submission 1 using Geodesic Voronoi area-minimization pursuit with the identical 200-particle BS-PF filter, arenas, initial poses, and unicycle CBF safety filter.`

### Submission 3 — `GeoCut-BS` Multi-Sector Scaling (`N = 3` Pursuers vs `1` Evader)
- **File to upload:** `project/robotarium_experiments/robotarium_exp3_n3_geocut_bs.py` *(check Main File)*
- **Title:** `GeoCut-BS Multi-Sector Pursuit Scaling (N=3 Pursuers)`
- **Number of Robots:** `4`
- **Estimated Duration (seconds):** `180` *(sim takes ~62s)*
- **Description:** `4-robot hardware scaling test of Multi-Sector GeoCut-BS + BS-PF (3 pursuers vs 1 evader) across dual-pillar and central-baffle virtual obstacle arenas.`

---

## After Real Hardware Execution: Generating Your ICRA/IROS Hardware Figure

When Robotarium finishes running all three experiments on the physical GTernal robots (typically within 10 minutes to 24 hours during Mon–Fri 9 AM–5 PM EST), open each Completed Experiment page and download:
1. **Experiment Video** (`.mp4` overhead HD video with live projected obstacle walls, sensor rings, and 200-particle `BS-PF` belief cloud — ready for your ICRA/IROS supplementary video!).
2. **Data Files** into one folder (e.g. `project/robotarium_experiments/hardware_outputs/`):
   - `exp1_geocut_bs_summary.txt` & `exp1_geocut_bs_trajectories.npy`
   - `exp2_geodesic_voronoi_summary.txt` & `exp2_geodesic_voronoi_trajectories.npy`
   - `exp3_n3_geocut_bs_summary.txt` & `exp3_n3_geocut_bs_trajectories.npy`

Then run one command to audit and generate the camera-ready 300-DPI IEEE hardware trajectory figure:

```powershell
python "d:\Btech Project\project\robotarium_experiments\plot_robotarium_results.py" --data-dir "d:\Btech Project\project\robotarium_experiments\hardware_outputs" --tag hardware
```

---

## Required Robotarium Citation (Include in Paper)

```bibtex
@article{wilson2020robotarium,
  title={The Robotarium: Globally Impactful Opportunities, Challenges, and Lessons Learned in Remote-Access, Distributed Control of Multirobot Systems},
  author={Wilson, Sean and Glotfelter, Paul and Wang, Li and Mayya, Siddharth and Notomista, Gennaro and Mote, Mark and Egerstedt, Magnus},
  journal={IEEE Control Systems Magazine},
  volume={40},
  number={1},
  pages={26--44},
  year={2020},
  doi={10.1109/MCS.2019.2949973}
}
```
