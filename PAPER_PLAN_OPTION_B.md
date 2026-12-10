# Plan for Option B: Publishable Paper Roadmap (Minimal-Bandwidth Intention Sharing Under Non-Holonomic Dynamics)

## The Paper in One Sentence

> "Under non-holonomic dynamics, decentralized pursuers that share compact intentions (not just beliefs) coordinate better, closing X% of the gap to a centralized planner at a fraction of the bandwidth of learned communication."

Cut DAG-MCTS, PETC internals, counter-deception, and causal switches from the main story. Treat your planner as a fixed substrate and keep the claim about *what to communicate*.

---

## Honest Caveat First

Option B is easier to build but harder to differentiate. Intention sharing is well studied: Kim et al. (ICLR 2021) on intention sharing in MARL, Dec-MCTS (Best et al. 2019), MA-POMCP, and Voronoi cooperative pursuit (Zhou et al. 2016). Your novelty has to be a sharper question, such as *"what is the minimal sufficient message for coordination when turning radius makes crowding costly?"*, plus the non-holonomic evidence. Also, your current support is one result, 28/40 vs 16/40 in MuJoCo. If that's 10 episodes per map, it's roughly $p \approx 0.01$ in aggregate, which is encouraging, but the 2D result is 42.5% vs 42.5% and the effect reverses at evader speed 1.15. You need to understand *why* before claiming it's general.

---

## What to Do, in Priority Order

### 1. Remove the Reward-Shaping Confound
Belief Only lacks $R_{\text{pincer}}$ and $R_{\text{repel}}$. Add a no-communication control that uses the same shaping terms computed from a *predicted* partner plan (each agent runs the partner's planner on the shared belief). If intention sharing still wins, communication is the cause. If not, the gain is reward shaping.

### 2. Add Cheap No-Communication Baselines
- ID-based role assignment or tie-breaking ("Symmetric greed" is partly an artifact of identical agents, and a fixed role split may fix much of it for free).
- Randomized tie-breaking.
- Voronoi-partition pursuit.
- Auction or Hungarian target allocation.
- A sequential planner where agent 2 conditions on agent 1's committed plan (Dec-MCTS style).

### 3. Add a Centralized Upper Bound
A joint-action planner (25 joint actions for 2 agents is tractable). Then report *"intention sharing closes X% of the gap between Belief Only and centralized."* That's a clean, interpretable headline.

### 4. Make "Decentralized" Honest
If all agents share one belief filter, that is centralized perception. Give each agent its own local particle filter with local observations, and define exactly what is exchanged (raw observations, belief summary, intentions). Then the comparison *"belief vs. intention vs. both"* is meaningful.

### 5. Learned-Communication Baselines
MAPPO with a GRU (no comm), MAPPO + CommNet or TarMAC, and IC3Net or MAGIC if you have time. Without these, the paper is a hand-designed system compared against nothing from the MARL literature. Train them on the *same* MuJoCo dynamics and observations, with enough budget and tuning that nobody can say they were starved.

### 6. Turn the Paper Into a "What to Communicate" Study
Compare message contents: nothing, belief only, waypoint only, waypoint + heading, waypoint + heading + commit time (yours), full plan, raw observations. Report capture vs. bytes per second. This gives the paper a scientific question instead of a system description. Also justify or tune the hand-set constants ($\sigma_{\text{repel}} = 35\text{ px}$, the $75\text{ px}$ terminal gate, the $3.5$ pincer weight) with a sensitivity sweep.

### 7. Communication Constraints
Delay, dropout, range limits, and noise on the intention bus. Show graceful degradation and what happens with stale intentions. Add a "partner failure" test. A learned-comm baseline will likely be fragile here, which would make a good result.

### 8. Scale the Agents
Go from 2 to 3–5 pursuers (and possibly 2 evaders). With attention over teammates, the intention bus scales as $O(n)$ messages. A two-agent-only result looks toy-like to MARL reviewers.

### 9. Fix the Evader Problem
Your $\alpha = 1.15$ reversal is a gift if you handle it well. Implement velocity-adaptive repulsion and show it fixes the failure. Also evaluate against held-out evader types and at least one learned adaptive evader (even a simple RL-trained one). Right now the evaders were written by the same people who wrote the counter, which is circular.

### 10. Real Robots
This is the biggest credibility upgrade for the robotics angle.
- 2–3 differential-drive robots (TurtleBot 3/4 or similar) in a small arena with mocap or overhead AprilTag localization, running your ROS 2 node. Measure actual latency on the Jetson/Pi.
- If you can't buy hardware, look at the **Robotarium** (Georgia Tech's remote multi-robot testbed). Check current availability and what sensing it supports.
- Add domain randomization (friction, mass, delay, sensor noise) in sim so the sim-to-real gap is part of the story.

### 11. Optional Small Theory
A proposition that two identical deterministic planners with a shared belief choose the same target (symmetric greed), and that one committed waypoint breaks symmetry. Add a simple bound relating corridor width and turning radius to the crowding cost. It doesn't need to be deep, but it makes the "why non-holonomic" argument formal.

### 12. Evaluation Protocol
- 200 episodes per condition on held-out maps (procedural plus real floorplans), with paired initial conditions across methods.
- 5 training seeds for every learned baseline.
- Bootstrap CIs, McNemar or paired tests, and Holm correction across comparisons.
- Report capture rate, time to capture, corridor overlap, flank angle, collisions, bytes/s, and end-to-end latency.
- Sweep evader speed ($1.0\text{--}1.3\times$), not one setting.

**Related work to read carefully:** Kim et al. 2021, Dec-MCTS, MA-POMCP, CommNet, TarMAC, IC3Net, MAGIC, MAPPO, Voronoi pursuit-evasion, and the multi-robot target-tracking literature.

---

## Compute Estimates

The planner is cheap. **The MARL baselines are the dominant cost**, mostly because of the physics simulator.

| Part | Rough Cost |
| :--- | :--- |
| Planner evaluation (~8 methods $\times$ 6 maps $\times$ 200 episodes $\times$ ~10 conditions) | ~100–300 CPU-core-hours (a few seconds per Python MuJoCo episode) |
| MARL baselines, GPU-parallel simulator (MJX) | ~2–10 GPU-hours per run |
| MARL baselines, CPU MuJoCo only | ~100–300 core-hours per run |
| Number of runs (3–4 algorithms $\times$ 5 seeds $\times$ a few scenarios, plus tuning) | ~40–80 runs |
| **MARL total** | **~150–500 GPU-hours (MJX) or several thousand core-hours (CPU)** |
| Adaptive-evader training (optional) | +100–300 GPU-hours |
| Real-robot work | Little compute, but ~\$2–6k hardware (or Robotarium) and weeks of integration |

Overall, plan for **~300–500 CPU-core-hours plus ~200–500 GPU-hours** for the core plan. That's roughly 1–3 weeks wall-clock on a 32-core workstation with a 24 GB GPU, and about \$300–1,000 on cloud. The real-robot portion is time and hardware cost, not compute.

To control cost, train baselines in a fast JAX/MJX environment and verify in full MuJoCo. Make sure your planner is evaluated in exactly the same environment, or the comparison is not fair. Pure-Python MuJoCo loops will turn a few-week job into months, so vectorize or move the hot path to MJX or C++.

---

## Timeline (~5 Months)

- **Weeks 1–3:** Reframe, literature review, decentralize the filters, build the confound controls and cheap baselines.
- **Weeks 4–8:** MJX port, MARL baselines training, centralized upper bound.
- **Weeks 9–12:** Communication-content study, comm constraints, $n$-agent scaling, adaptive evaders.
- **Weeks 13–17:** Real-robot experiments (start hardware procurement and ROS 2 integration early, in parallel with the above).
- **Weeks 18–20:** Full statistics, theory proposition, writing, arXiv.

Realistic targets are **AAMAS, IROS, or ICRA** first, with **AAAI or IJCAI** as stretch goals. NeurIPS or ICML is unlikely for this option unless the MARL comparison and theory come out very strong.

---

## Option A vs. Option B Summary

- **Option A** gives a cleaner, broader novelty claim (*latent belief-space DAG merging + bounded error*) suited for ML/planning venues (**AAAI, IJCAI, AAMAS**), requiring a rewrite into `POMDPs.jl` / `BetaZero.jl`.
- **Option B** keeps more of your MuJoCo + ROS 2 robotics identity and gives a stronger visual/hardware demo suited for **IROS, ICRA, RA-L, or AAMAS**, at the cost of a harder novelty bar and heavier MARL/hardware engineering.
