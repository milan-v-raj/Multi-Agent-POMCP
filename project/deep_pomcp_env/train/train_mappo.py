"""
Pure-PyTorch CTDE MAPPO Trainer (Yu et al., NeurIPS 2022) for Option C.

Trains parameter-shared decentralized actors with a centralized privileged critic
across the 4 structured pursuit-evasion topologies (`u_trap`, `dense_maze`,
`bimodal_fork`, `figure_8`). Supports GPU (Google Colab / Kaggle / Lab GPU) or CPU.

Usage (3-seed training):
    python project/deep_pomcp_env/train/train_mappo.py --seed 0 --total-steps 2000000 --platform mujoco
    python project/deep_pomcp_env/train/train_mappo.py --seed 1 --total-steps 2000000 --platform mujoco
    python project/deep_pomcp_env/train/train_mappo.py --seed 2 --total-steps 2000000 --platform mujoco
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

from deep_pomcp_env import make_env, make_mujoco_env, DeceptiveFeintingEvader, GeodesicAdversarialEvader
from deep_pomcp_env.baselines.mappo_policy import MAPPOActorCritic


def build_global_state(obs_dict: dict, env) -> np.ndarray:
    """Privileged centralized state (TRAINING CRITIC ONLY): obs_0 + obs_1 + true evader pos/vel."""
    e_pos = env.evader_pos / np.array([env.width, env.height], dtype=np.float32)
    e_vel = env.evader_vel / max(1.0, env.max_speed_evader)
    return np.concatenate([obs_dict["agent_0"], obs_dict["agent_1"], e_pos, e_vel], axis=0).astype(np.float32)


def train_mappo(args):
    if args.cpu:
        torch.set_num_threads(1)
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    print(f"[MAPPO] Training seed={args.seed} | platform={args.platform} | device={device} | total_steps={args.total_steps}")

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    presets = ["u_trap", "dense_maze", "bimodal_fork", "figure_8"]
    num_agents = 2
    obs_dim = 136
    global_dim = obs_dim * num_agents + 4  # 276

    model = MAPPOActorCritic(obs_dim=obs_dim, global_state_dim=global_dim, num_actions=5, hidden_dim=256).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    def make_training_env(ep_idx: int):
        preset = presets[ep_idx % len(presets)]
        if args.evader == "geodesic":
            evader = GeodesicAdversarialEvader(max_force=0.55)
        else:
            evader = DeceptiveFeintingEvader(max_force=0.50, feint_duration=26)
        if args.platform == "mujoco":
            return make_mujoco_env(
                density_preset=preset, num_hunters=2, evader_policy=evader,
                max_steps=args.max_ep_steps, comm_mode="belief_only",
                sensor_range_px=args.sensor_range
            )
        return make_env(
            density_preset=preset, num_hunters=2, evader_policy=evader,
            max_steps=args.max_ep_steps, comm_mode="belief_only",
            sensor_range_px=args.sensor_range
        )

    rollout_len = args.rollout_steps
    ep_counter = 0
    env = make_training_env(ep_counter)
    obs, info = env.reset(seed=args.seed * 100000 + ep_counter)
    g_state = build_global_state(obs, env)
    prev_min_d = min(float(np.linalg.norm(info["hunter_positions"][i] - env.evader_pos)) for i in range(2))

    total_env_steps = 0
    recent_wins = []
    t_start = time.perf_counter()

    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_path = os.path.join(args.save_dir, f"mappo_{args.platform}_seed{args.seed}.pth")

    num_updates = max(1, args.total_steps // rollout_len)
    for update in range(1, num_updates + 1):
        # Linear LR annealing
        frac = 1.0 - (update - 1.0) / num_updates
        optimizer.param_groups[0]["lr"] = frac * args.lr

        buf_obs = np.zeros((rollout_len, num_agents, obs_dim), dtype=np.float32)
        buf_gstate = np.zeros((rollout_len, global_dim), dtype=np.float32)
        buf_act = np.zeros((rollout_len, num_agents), dtype=np.int64)
        buf_logp = np.zeros((rollout_len, num_agents), dtype=np.float32)
        buf_rew = np.zeros((rollout_len, num_agents), dtype=np.float32)
        buf_done = np.zeros((rollout_len,), dtype=np.float32)
        buf_val = np.zeros((rollout_len,), dtype=np.float32)

        for t in range(rollout_len):
            obs_arr = np.stack([obs["agent_0"], obs["agent_1"]], axis=0)
            buf_obs[t] = obs_arr
            buf_gstate[t] = g_state

            with torch.no_grad():
                obs_t = torch.from_numpy(obs_arr).to(device)
                gs_t = torch.from_numpy(g_state).unsqueeze(0).to(device)
                acts_t, logp_t, _ = model.get_action_and_logprob(obs_t)
                val_t = model.get_value(gs_t)

            acts_np = acts_t.cpu().numpy()
            buf_act[t] = acts_np
            buf_logp[t] = logp_t.cpu().numpy()
            buf_val[t] = float(val_t.item())

            next_obs, rewards, term, trunc, next_info = env.step({
                "agent_0": int(acts_np[0]),
                "agent_1": int(acts_np[1]),
            })
            done = bool(term["__all__"] or trunc["__all__"])
            cur_min_d = min(float(np.linalg.norm(next_info["hunter_positions"][i] - env.evader_pos)) for i in range(2))
            # Dense training-only progress shaping + team capture reward (zero leakage at test time!)
            progress_r = (prev_min_d - cur_min_d) * 0.04
            sight_r = 0.05 if next_info.get("can_see_global", False) else 0.0
            prev_min_d = cur_min_d
            team_r = (float(rewards["__all__"]) / 50.0) + progress_r + sight_r
            buf_rew[t, 0] = team_r
            buf_rew[t, 1] = team_r
            buf_done[t] = 1.0 if done else 0.0
            total_env_steps += 1

            if done:
                recent_wins.append(1 if term["__all__"] else 0)
                if len(recent_wins) > 100:
                    recent_wins.pop(0)
                ep_counter += 1
                env = make_training_env(ep_counter)
                obs, info = env.reset(seed=args.seed * 100000 + ep_counter)
                g_state = build_global_state(obs, env)
                prev_min_d = min(float(np.linalg.norm(info["hunter_positions"][i] - env.evader_pos)) for i in range(2))
            else:
                obs = next_obs
                g_state = build_global_state(obs, env)

        # Compute GAE advantages using centralized critic
        with torch.no_grad():
            next_val = float(model.get_value(torch.from_numpy(g_state).unsqueeze(0).to(device)).item())

        advantages = np.zeros((rollout_len,), dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(rollout_len)):
            next_nonterm = 1.0 - buf_done[t]
            next_v = next_val if t == rollout_len - 1 else buf_val[t + 1]
            delta = buf_rew[t, 0] + args.gamma * next_v * next_nonterm - buf_val[t]
            last_gae = delta + args.gamma * args.gae_lambda * next_nonterm * last_gae
            advantages[t] = last_gae
        returns = advantages + buf_val

        # Flatten across (T, num_agents) for parameter-shared actor update
        b_obs = torch.from_numpy(buf_obs.reshape(-1, obs_dim)).to(device)
        b_act = torch.from_numpy(buf_act.reshape(-1)).to(device)
        b_logp = torch.from_numpy(buf_logp.reshape(-1)).to(device)
        b_adv = torch.from_numpy(np.repeat(advantages, num_agents)).to(device)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        b_gstate = torch.from_numpy(buf_gstate).to(device)
        b_ret = torch.from_numpy(returns).to(device)

        n_actor = b_obs.shape[0]
        n_critic = b_gstate.shape[0]
        mb_actor = max(64, n_actor // args.num_minibatches)
        mb_critic = max(32, n_critic // args.num_minibatches)

        for _ in range(args.ppo_epochs):
            perm_a = torch.randperm(n_actor, device=device)
            perm_c = torch.randperm(n_critic, device=device)
            for mb in range(args.num_minibatches):
                idx_a = perm_a[mb * mb_actor:(mb + 1) * mb_actor]
                idx_c = perm_c[mb * mb_critic:(mb + 1) * mb_critic]
                if len(idx_a) == 0 or len(idx_c) == 0:
                    continue

                _, new_logp, entropy = model.get_action_and_logprob(b_obs[idx_a], b_act[idx_a])
                ratio = torch.exp(new_logp - b_logp[idx_a])
                pg_loss1 = -b_adv[idx_a] * ratio
                pg_loss2 = -b_adv[idx_a] * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                new_val = model.get_value(b_gstate[idx_c])
                v_loss = 0.5 * ((new_val - b_ret[idx_c]) ** 2).mean()

                loss = pg_loss + args.vf_coef * v_loss - args.ent_coef * entropy.mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        if update % args.log_interval == 0 or update == num_updates:
            wr = (sum(recent_wins) / max(1, len(recent_wins))) * 100.0
            fps = total_env_steps / max(1e-3, time.perf_counter() - t_start)
            print(
                f"  [Upd {update:>4}/{num_updates}] steps={total_env_steps:>7} | "
                f"win_rate(100)={wr:5.1f}% | fps={fps:6.1f}",
                flush=True,
            )
            torch.save({"model_state_dict": model.state_dict(), "args": vars(args)}, ckpt_path)

    print(f"[MAPPO] Saved trained checkpoint -> {ckpt_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--platform", type=str, default="mujoco", choices=["mujoco", "2d"])
    p.add_argument("--evader", type=str, default="geodesic", choices=["geodesic", "deceptive"])
    p.add_argument("--sensor-range", type=float, default=260.0)
    p.add_argument("--total-steps", type=int, default=250000)
    p.add_argument("--rollout-steps", type=int, default=2048)
    p.add_argument("--max-ep-steps", type=int, default=800)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.015)
    p.add_argument("--ppo-epochs", type=int, default=6)
    p.add_argument("--num-minibatches", type=int, default=8)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--save-dir", type=str, default=os.path.join(PROJ_DIR, "mappo_weights"))
    train_mappo(p.parse_args())
