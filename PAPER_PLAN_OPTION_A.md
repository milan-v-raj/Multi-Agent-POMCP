# Plan for Option A: Publishable Paper Roadmap (Latent Belief-Graph MCTS)

## The Paper in One Sentence

> "Merging belief nodes in the learned latent space of the policy/value encoder makes particle-belief MCTS more sample-efficient, with a bounded error."

Everything else is optional, so choose a short method name and cut the multi-agent, counter-deception and causal-switch material (keep pursuit-evasion as one application section).

---

## What to Do, in Priority Order

### 1. Make the Latent Space Meaningful (The Biggest Technical Upgrade)
Right now the PointNet latent is trained for policy/value prediction, so two beliefs being close in latent space doesn't guarantee their futures are similar. Add an auxiliary loss so latent distance tracks value and future-observation similarity (a bisimulation-style or contrastive value-consistency loss). Then show with a plot that $|V(b_1) - V(b_2)|$ grows smoothly with latent distance for the pairs you merge. That plot is the empirical backbone of the theory.

### 2. Theory
Aim for a modest, correct result rather than a grand one. Assume $V^*$ is $L$-Lipschitz in a belief metric and the encoder is approximately metric-preserving (distortion $\delta$). Then merging within latent radius $\varepsilon$ adds value error on the order of $L\varepsilon(1+\delta)/(1-\gamma)$, and the tree is recovered as $\varepsilon \to 0$. Be explicit about where the assumptions are strong. Also relate it to existing particle-belief approximation guarantees (Lim et al.) and check that your horizon-normalized backup is unbiased on the merged graph.

### 3. Standard Benchmarks
Use LightDark (discrete and continuous), RockSample at several sizes, and LaserTag. Add one continuous-observation domain such as VDP-Tag if you can, and one larger domain to show scaling. Check the BetaZero paper's benchmark list and match it where possible so numbers are comparable.

### 4. Real Baselines
Run POMCPOW, PFT-DPW, DESPOT/AdaOPS, and BetaZero. Add graph-search baselines (Monte Carlo Graph Search, Czech et al., and your own tree and exact-hash variants), plus a plain tree with the same network. Use the original implementations where they exist; `POMDPs.jl` has most of them in Julia.

### 5. Ablations
- **Encoder:** PointNet vs. DeepSets vs. Set Transformer vs. raster CNN vs. Gaussian mean+covariance.
- **Merge criterion:** none, exact hash, state-space distance, latent cosine, MMD or Sinkhorn.
- **Threshold sweep:** Sweep $\varepsilon$ against merge rate and return.
- **Training:** One-shot distillation vs. expert iteration (BetaZero-style), so the student isn't capped by its teacher.

### 6. Evaluation Protocol
- 5 training seeds, 200+ evaluation episodes per configuration, and bootstrap confidence intervals.
- Report discounted return as well as success rate.
- Plot return vs. planning time and return vs. simulations as Pareto curves. Single-budget tables are easy to cherry-pick.
- Count the network forward pass and merge-lookup cost in all wall-clock numbers.

### 7. Pursuit-Evasion as the Application
One section showing the method on your arena and MuJoCo setup, compared against the same baselines. Keep PETC as a small add-on result, or drop it if it muddies the story.

### 8. Related Work
Cover Childs et al. and Saffidine (transpositions), Czech et al. (MCGS), BetaZero, DESPOT/AdaOPS, POMCPOW, PFT-DPW, DualSMC and differentiable particle filters, and set-based belief encoders. Read each properly so your novelty claim is precise: **latent-similarity merging with a shared policy/value encoder**.

> **Risk:** On standard benchmarks you may not beat BetaZero or AdaOPS everywhere. The paper can still work if the claim is *"equal return at X% less compute"* and you show where it fails honestly. Decide that win condition now.

---

## Compute Estimates

Your networks are tiny, so the GPU is not the bottleneck. CPU-bound tree search and data generation are. These are rough estimates; they depend heavily on implementation language.

| Part | Rough Cost |
| :--- | :--- |
| Development and debugging | Laptop is fine |
| Expert-iteration training, per benchmark per seed | ~5–20 CPU-core-hours plus ~1–3 GPU-hours |
| Training total (4 benchmarks $\times$ 5 seeds) | ~100–400 core-hours, ~30–80 GPU-hours |
| Evaluation (~5 benchmarks $\times$ 7 methods $\times$ 4 budgets $\times$ 200 episodes) | ~30 core-hours for fast budgets, up to several hundred if baselines get ~1 s/step |
| Ablations and reruns | Budget about $2\times$ the above |

In total, plan for **~500–1,500 CPU-core-hours and ~100 GPU-hours**. That's a few days on a 32-core workstation with one 12–24 GB GPU (RTX 3090/4090 class), and it should cost under about \$300–500 on cloud if you don't have lab machines. Ask Dr. Aprem about department or institute cluster access.

The main practical risk is language. Pure-Python MCTS is 10–100$\times$ slower than Julia or C++, which can turn these numbers into weeks. Write the hot loop in Numba or C++, or build on `POMDPs.jl` and `BetaZero.jl`.

---

## Rough Timeline (~4 Months)

- **Weeks 1–2:** Reframe, literature review, refactor the planner into a clean standalone library.
- **Weeks 3–6:** Benchmarks and baselines running.
- **Weeks 7–10:** Latent metric loss, ablations, theory draft.
- **Weeks 11–13:** Full runs with seeds, statistics, pursuit-evasion section.
- **Weeks 14–16:** Writing, internal review, arXiv.

Check official sites for current deadlines and work backwards from them. Treat **AAMAS, AAAI, and IJCAI** as realistic targets, and **NeurIPS/ICML** only if the theory and benchmark results come out strong.
