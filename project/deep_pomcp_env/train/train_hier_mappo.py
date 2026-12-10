"""
Fair Hierarchical Subgoal CTDE MAPPO Trainer (Option 2).

Trains parameter-shared decentralized actors picking among 8 geodesic tactical
macro-subgoals every 10 MuJoCo steps on top of `SharedUnicycleNavigator` + `BS-PF`,
using a centralized privileged critic during training (zero leakage at test time).
"""

import os
import sys
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_DIR = os.path.dirname(CURRENT_DIR)
PROJ_DIR = os.path.dirname(ENV_DIR)
for p in (PROJ_DIR, ENV_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from deep_pomcp_env import make_mujoco_env, GeodesicAdversarialEvader, GoalSeekingEvader
from deep_pomcp_env.baselines.shared_navigator import SharedUnicycleNavigator
from deep_pomcp_env.baselines.geodesic_belief_graph_pomcp import BayesianShadowBeliefFilter
from deep_pomcp_env.baselines.hier_mappo_policy import (
    HierMAPPOActorCritic, extract_hier_obs, subgoal_id_to_waypoint
)


def train_hier_mappo(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    presets = ["u_trap", "dense_maze", "bimodal_fork", "figure_8"]
    model = HierMAPPOActorCritic(obs_dim=24, global_dim=52, num_subgoals=8, hidden=128)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_path = os.path.join(args.save_dir, f"hier_mappo_seed{args.seed}.pth")

    def spawn_episode(ep_idx: int):
        preset = presets[ep_idx % len(presets)]
        evader = GeodesicAdversarialEvader(max_force=0.55) if (ep_idx % 2 == 0) else GoalSeekingEvader(max_force=0.55)
        env = make_mujoco_env(
            density_preset=preset, num_hunters=2, evader_policy=evader,
            max_steps=args.max_ep_steps, comm_mode="belief_only", sensor_range_px=260.0
        )
        ep_seed = args.seed * 60000 + ep_idx * 23
        obs, info = env.reset(seed=ep_seed)
        nav = SharedUnicycleNavigator()
        gmap = nav.ensure_map(env.obstacles, env.width, env.height)
        spfs = [BayesianShadowBeliefFilter(200), BayesianShadowBeliefFilter(200)]
        rngs = [np.random.default_rng(ep_seed + 1), np.random.default_rng(ep_seed + 2)]
        return env, nav, gmap, spfs, rngs, obs, info

    ep_idx = 0
    env, nav, gmap, spfs, rngs, obs, info = spawn_episode(ep_idx)

    def get_agent_feats_and_gstate():
        feats = []
        active_flags = []
        can_see_g = bool(info.get("can_see_global", False))
        bm_raw = info.get("belief_mean", None)
        for i in range(2):
            if spfs[i].is_initialized:
                bm, bs = spfs[i].get_mean_and_spread()
                feats.append(extract_hier_obs(i, info["hunter_positions"], info["hunter_velocities"], bm, spfs[i].vel_ema, bs, can_see_g, spfs[i].occluded_steps, gmap))
                active_flags.append(True)
            else:
                feats.append(np.zeros(24, dtype=np.float32))
                active_flags.append(False)
        e_norm = np.array([
            env.evader_pos[0] / env.width, env.evader_pos[1] / env.height,
            env.evader_vel[0] / 7.0, env.evader_vel[1] / 7.0
        ], dtype=np.float32)
        gstate = np.concatenate([feats[0], feats[1], e_norm], axis=0).astype(np.float32)
        return np.stack(feats, axis=0), gstate, active_flags

    rollout = args.rollout_decisions
    num_updates = max(1, args.total_decisions // rollout)
    recent_wins = []
    t0 = time.perf_counter()

    print(f"[Hier-MAPPO] Training seed={args.seed} | {args.total_decisions} macro-decisions ({num_updates} updates)", flush=True)

    for upd in range(1, num_updates + 1):
        optimizer.param_groups[0]["lr"] = args.lr * (1.0 - (upd - 1.0) / num_updates)

        b_obs = np.zeros((rollout, 2, 24), dtype=np.float32)
        b_gs = np.zeros((rollout, 52), dtype=np.float32)
        b_act = np.zeros((rollout, 2), dtype=np.int64)
        b_logp = np.zeros((rollout, 2), dtype=np.float32)
        b_rew = np.zeros((rollout,), dtype=np.float32)
        b_done = np.zeros((rollout,), dtype=np.float32)
        b_val = np.zeros((rollout,), dtype=np.float32)

        for t in range(rollout):
            feats, gstate, active_flags = get_agent_feats_and_gstate()
            b_obs[t] = feats
            b_gs[t] = gstate

            with torch.no_grad():
                acts_t, lp_t, _ = model.act(torch.from_numpy(feats))
                val_t = model.value(torch.from_numpy(gstate).unsqueeze(0))
            acts_np = acts_t.numpy()
            b_act[t] = acts_np
            b_logp[t] = lp_t.numpy()
            b_val[t] = float(val_t.item())

            for i in range(2):
                if active_flags[i]:
                    bm, _ = spfs[i].get_mean_and_spread()
                    tgt = subgoal_id_to_waypoint(int(acts_np[i]), i, info["hunter_positions"], bm, spfs[i].vel_ema, gmap)
                    nav.set_goal(i, info["hunter_positions"][i], tgt)

            prev_d = min(float(np.linalg.norm(info["hunter_positions"][i] - env.evader_pos)) for i in range(2))
            macro_r = 0.0
            done = False
            for _sub in range(args.macro_steps):
                step_num = int(info.get("current_step", 0))
                can_see_g = bool(info.get("can_see_global", False))
                bm_raw = info.get("belief_mean", None)
                h_acts = {}
                for i in range(2):
                    spfs[i].update(can_see_g, bm_raw, info["hunter_positions"], gmap, step_num, rngs[i], sensor_range_px=260.0)
                    if not spfs[i].is_initialized:
                        nav.step_patrol(i, info["hunter_positions"][i], step_num, env.width, env.height)
                    h_acts[f"agent_{i}"] = nav.compute_action(
                        i, info["hunter_positions"][i], info["hunter_velocities"][i],
                        info["hunter_positions"], rngs[i], smooth=True
                    )
                obs, _, term, trunc, info = env.step(h_acts)
                cur_d = float(info.get("min_dist_to_evader", prev_d))
                macro_r += (prev_d - cur_d) * 0.015 - 0.01
                prev_d = cur_d
                if term["__all__"]:
                    macro_r += 8.0
                    done = True
                    recent_wins.append(1)
                    break
                if trunc["__all__"]:
                    macro_r -= 2.0
                    done = True
                    recent_wins.append(0)
                    break

            b_rew[t] = macro_r
            b_done[t] = 1.0 if done else 0.0
            if done:
                if len(recent_wins) > 60:
                    recent_wins.pop(0)
                ep_idx += 1
                env, nav, gmap, spfs, rngs, obs, info = spawn_episode(ep_idx)

        _, next_gs, _ = get_agent_feats_and_gstate()
        with torch.no_grad():
            next_v = float(model.value(torch.from_numpy(next_gs).unsqueeze(0)).item())

        adv = np.zeros((rollout,), dtype=np.float32)
        gae = 0.0
        for t in reversed(range(rollout)):
            nonterm = 1.0 - b_done[t]
            nv = next_v if t == rollout - 1 else b_val[t + 1]
            delta = b_rew[t] + 0.98 * nv * nonterm - b_val[t]
            gae = delta + 0.98 * 0.95 * nonterm * gae
            adv[t] = gae
        ret = adv + b_val

        t_obs = torch.from_numpy(b_obs.reshape(-1, 24))
        t_act = torch.from_numpy(b_act.reshape(-1))
        t_logp = torch.from_numpy(b_logp.reshape(-1))
        t_adv = torch.from_numpy(np.repeat((adv - adv.mean()) / (adv.std() + 1e-8), 2))
        t_gs = torch.from_numpy(b_gs)
        t_ret = torch.from_numpy(ret)

        mb_a = max(64, (rollout * 2) // 4)
        mb_c = max(32, rollout // 4)
        for _ in range(6):
            pa = torch.randperm(rollout * 2)
            pc = torch.randperm(rollout)
            for k in range(4):
                ia = pa[k * mb_a:(k + 1) * mb_a]
                ic = pc[k * mb_c:(k + 1) * mb_c]
                if len(ia) == 0 or len(ic) == 0:
                    continue
                _, nlp, ent = model.act(t_obs[ia], t_act[ia])
                ratio = torch.exp(nlp - t_logp[ia])
                pg = torch.max(-t_adv[ia] * ratio, -t_adv[ia] * torch.clamp(ratio, 0.8, 1.2)).mean()
                vf = 0.5 * ((model.value(t_gs[ic]) - t_ret[ic]) ** 2).mean()
                loss = pg + 0.5 * vf - 0.015 * ent.mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        if upd % 4 == 0 or upd == num_updates:
            wr = (sum(recent_wins) / max(1, len(recent_wins))) * 100.0
            print(f"  [Seed {args.seed} | Upd {upd:>2}/{num_updates}] eps={ep_idx:>3} | win_rate={wr:5.1f}% | {time.perf_counter()-t0:.1f}s", flush=True)
            torch.save({"model_state_dict": model.state_dict(), "args": vars(args)}, ckpt_path)

    print(f"[Hier-MAPPO] Saved checkpoint -> {ckpt_path}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--total-decisions", type=int, default=6144)
    p.add_argument("--rollout-decisions", type=int, default=256)
    p.add_argument("--macro-steps", type=int, default=10)
    p.add_argument("--max-ep-steps", type=int, default=800)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--save-dir", type=str, default=os.path.join(PROJ_DIR, "hier_mappo_weights"))
    train_hier_mappo(p.parse_args())
