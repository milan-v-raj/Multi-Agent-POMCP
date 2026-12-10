"""
Independent RL-Trained Adaptive Evader Trainer (Option 2 — Eliminates Self-Authored Bias).

Trains a PyTorch PPO Hierarchical Evader picking among 12 geodesic escape/checkpoint
macro-directions every 10 MuJoCo steps strictly against `Voronoi + BS-PF` and `Reactive A*`
(ZERO exposure to `GeoCut-BS` or `GS-DAG-POMCP` during training!).

Usage:
    python project/deep_pomcp_env/train/train_rl_evader.py --seed 0 --total-decisions 6000
"""

import os
import sys
import math
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_DIR = os.path.dirname(CURRENT_DIR)
PROJ_DIR = os.path.dirname(ENV_DIR)
for p in (PROJ_DIR, ENV_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from deep_pomcp_env import make_mujoco_env
from deep_pomcp_env.evaders import BaseEvader
from deep_pomcp_env.baselines.voronoi_pursuit import VoronoiPursuitPolicy
from deep_pomcp_env.baselines.reactive_tracker import ReactiveAStarPolicy
from deep_pomcp_env.baselines.geodesic_belief_graph_pomcp import GeodesicMapCache


def _ortho(layer: nn.Linear, std: float = np.sqrt(2.0)):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class RLEvaderNet(nn.Module):
    def __init__(self, obs_dim: int = 20, num_actions: int = 12, hidden: int = 128):
        super().__init__()
        self.actor = nn.Sequential(
            _ortho(nn.Linear(obs_dim, hidden)),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, hidden)),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, num_actions), std=0.01),
        )
        self.critic = nn.Sequential(
            _ortho(nn.Linear(obs_dim, hidden)),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, hidden)),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            _ortho(nn.Linear(hidden, 1), std=1.0),
        )

    def act(self, obs: torch.Tensor, action=None, deterministic: bool = False):
        logits = self.actor(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), dist.entropy()

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)


def extract_evader_obs(
    e_pos: np.ndarray,
    e_vel: np.ndarray,
    hunter_positions: list,
    gmap: GeodesicMapCache,
    sensor_range_px: float = 260.0
) -> np.ndarray:
    w_f, h_f = float(gmap.width), float(gmap.height)
    # Sort hunters by Euclidean distance to evader so obs is permutation-invariant
    hs = sorted(hunter_positions, key=lambda hp: float(np.linalg.norm(hp - e_pos)))
    h0 = hs[0] if len(hs) > 0 else np.array([0.0, 0.0], dtype=np.float32)
    h1 = hs[1] if len(hs) > 1 else h0

    d_self = gmap.distance_field(e_pos)
    d0_geo = min(1.5, gmap.query_geo_dist(h0, d_self) / 600.0)
    d1_geo = min(1.5, gmap.query_geo_dist(h1, d_self) / 600.0)
    vis0 = 1.0 if (float(np.linalg.norm(h0 - e_pos)) <= sensor_range_px and gmap.has_los(h0, e_pos)) else 0.0
    vis1 = 1.0 if (float(np.linalg.norm(h1 - e_pos)) <= sensor_range_px and gmap.has_los(h1, e_pos)) else 0.0

    # 8-ray local clearance
    clr8 = []
    for k in range(8):
        ang = k * (math.pi / 4.0)
        tx = float(e_pos[0]) + math.cos(ang) * 55.0
        ty = float(e_pos[1]) + math.sin(ang) * 55.0
        clr8.append(1.0 if gmap.is_pos_free(tx, ty, buffer=14.0) else 0.0)

    return np.array([
        e_pos[0] / w_f, e_pos[1] / h_f,
        e_vel[0] / 7.0, e_vel[1] / 7.0,
        (h0[0] - e_pos[0]) / w_f, (h0[1] - e_pos[1]) / h_f, d0_geo,
        (h1[0] - e_pos[0]) / w_f, (h1[1] - e_pos[1]) / h_f, d1_geo,
        vis0, vis1,
        *clr8,
    ], dtype=np.float32)


def evader_macro_target(
    action_idx: int,
    e_pos: np.ndarray,
    gmap: GeodesicMapCache,
    hunter_positions: list = None
) -> np.ndarray:
    w, h = float(gmap.width), float(gmap.height)
    if action_idx < 8:
        # Hunter-relative escape/breakout bearings (0=away, +/-45/90=flank dodge, +/-135/180=slip-past)
        base_ang = 0.0
        if hunter_positions:
            nearest_h = min(hunter_positions, key=lambda hp: float(np.linalg.norm(hp - e_pos)))
            dv = e_pos - nearest_h
            if float(np.linalg.norm(dv)) > 1e-3:
                base_ang = math.atan2(float(dv[1]), float(dv[0]))
        offsets_deg = [0.0, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0]
        ang = base_ang + math.radians(offsets_deg[action_idx])
        raw = np.array([
            np.clip(float(e_pos[0]) + math.cos(ang) * 240.0, 26.0, w - 26.0),
            np.clip(float(e_pos[1]) + math.sin(ang) * 240.0, 26.0, h - 26.0),
        ], dtype=np.float32)
    else:
        corners = [
            np.array([75.0, 75.0], dtype=np.float32),
            np.array([w - 75.0, 75.0], dtype=np.float32),
            np.array([w - 75.0, h - 75.0], dtype=np.float32),
            np.array([75.0, h - 75.0], dtype=np.float32),
        ]
        raw = corners[action_idx - 8]
    return gmap.rc_to_xy(*gmap.nearest_walkable_rc(raw))


class _MacroStepEvaderProxy(BaseEvader):
    """Drives the evader toward a PPO-selected macro target using GeodesicMapCache + string pulling."""

    def __init__(self, max_force: float = 0.55):
        self.max_force = max_force
        self.gmap: GeodesicMapCache = None
        self.path = []

    def set_macro_action(self, action_idx: int, e_pos: np.ndarray, obstacles, width: int, height: int, hunter_positions=None):
        if self.gmap is None or self.gmap.obstacles != obstacles:
            self.gmap = GeodesicMapCache(obstacles, width, height, grid_size=20)
        tgt = evader_macro_target(action_idx, e_pos, self.gmap, hunter_positions=hunter_positions)
        self.path = self.gmap.extract_path(e_pos, tgt)

    def get_action(self, evader_pos, evader_vel, hunter_positions, obstacles, width, height):
        if self.gmap is None or self.gmap.obstacles != obstacles:
            self.gmap = GeodesicMapCache(obstacles, width, height, grid_size=20)
        while self.path and float(np.linalg.norm(evader_pos - self.path[0])) < 24.0:
            self.path.pop(0)
        if self.path:
            aim = self.gmap.string_pull_waypoint(evader_pos, self.path, max_lookahead_px=150.0)
            dv = aim - evader_pos
            dn = float(np.linalg.norm(dv))
            if dn > 1e-3:
                return (dv / dn).astype(np.float32) * self.max_force
        return np.array([0.0, 0.0], dtype=np.float32)


def train_rl_evader(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    presets = ["u_trap", "dense_maze", "bimodal_fork", "figure_8"]
    model = RLEvaderNet(obs_dim=20, num_actions=12, hidden=128)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_path = os.path.join(args.save_dir, f"rl_evader_seed{args.seed}.pth")

    def spawn_episode(ep_idx: int):
        preset = presets[ep_idx % len(presets)]
        proxy = _MacroStepEvaderProxy(max_force=0.55)
        env = make_mujoco_env(
            density_preset=preset, num_hunters=2, evader_policy=proxy,
            max_steps=args.max_ep_steps, comm_mode="belief_only", sensor_range_px=260.0
        )
        obs, info = env.reset(seed=args.seed * 50000 + ep_idx * 17)
        # Train ONLY against Voronoi + BS-PF and Reactive A* (never GeoCut-BS!)
        if ep_idx % 2 == 0:
            hunter = VoronoiPursuitPolicy(enable_shadow_pf=True)
        else:
            hunter = ReactiveAStarPolicy()
        hunter.reset(seed=args.seed * 50000 + ep_idx * 17)
        gmap = GeodesicMapCache(env.obstacles, env.width, env.height, grid_size=20)
        proxy.gmap = gmap
        return env, proxy, hunter, gmap, obs, info

    ep_idx = 0
    env, proxy, hunter, gmap, obs, info = spawn_episode(ep_idx)
    ev_obs = extract_evader_obs(env.evader_pos, env.evader_vel, list(info["hunter_positions"]), gmap)

    rollout = args.rollout_decisions
    num_updates = max(1, args.total_decisions // rollout)
    recent_survivals = []
    t0 = time.perf_counter()

    print(f"[RL-Evader] Training seed={args.seed} | {args.total_decisions} macro-decisions ({num_updates} updates) vs Voronoi+BS-PF & Reactive A*", flush=True)

    for upd in range(1, num_updates + 1):
        optimizer.param_groups[0]["lr"] = args.lr * (1.0 - (upd - 1.0) / num_updates)

        b_obs = np.zeros((rollout, 20), dtype=np.float32)
        b_act = np.zeros((rollout,), dtype=np.int64)
        b_logp = np.zeros((rollout,), dtype=np.float32)
        b_rew = np.zeros((rollout,), dtype=np.float32)
        b_done = np.zeros((rollout,), dtype=np.float32)
        b_val = np.zeros((rollout,), dtype=np.float32)

        for t in range(rollout):
            b_obs[t] = ev_obs
            with torch.no_grad():
                o_t = torch.from_numpy(ev_obs).unsqueeze(0)
                a_t, lp_t, _ = model.act(o_t)
                v_t = model.value(o_t)
            act = int(a_t.item())
            b_act[t] = act
            b_logp[t] = float(lp_t.item())
            b_val[t] = float(v_t.item())

            proxy.set_macro_action(act, env.evader_pos, env.obstacles, env.width, env.height, hunter_positions=list(info["hunter_positions"]))

            macro_r = 0.0
            done = False
            for _sub in range(args.macro_steps):
                safe_info = {k: v for k, v in info.items() if k not in ("evader_ground_truth", "evader_heading")}
                h_acts = {
                    f"agent_{i}": hunter.get_action(obs[f"agent_{i}"], safe_info, i, env.obstacles, env.width, env.height)
                    for i in range(2)
                }
                obs, _, term, trunc, info = env.step(h_acts)
                min_d = float(info.get("min_dist_to_evader", 200.0))
                hidden = not bool(info.get("can_see_global", False))
                macro_r += 0.03 + (0.04 if hidden else -0.02) + 0.008 * min(3.5, min_d / 100.0)
                if term["__all__"]:
                    macro_r -= 6.0
                    done = True
                    recent_survivals.append(0)
                    break
                if trunc["__all__"]:
                    macro_r += 4.0
                    done = True
                    recent_survivals.append(1)
                    break

            b_rew[t] = macro_r
            b_done[t] = 1.0 if done else 0.0

            if done:
                if len(recent_survivals) > 60:
                    recent_survivals.pop(0)
                ep_idx += 1
                env, proxy, hunter, gmap, obs, info = spawn_episode(ep_idx)
            ev_obs = extract_evader_obs(env.evader_pos, env.evader_vel, list(info["hunter_positions"]), gmap)

        with torch.no_grad():
            next_v = float(model.value(torch.from_numpy(ev_obs).unsqueeze(0)).item())

        adv = np.zeros((rollout,), dtype=np.float32)
        gae = 0.0
        for t in reversed(range(rollout)):
            nonterm = 1.0 - b_done[t]
            nv = next_v if t == rollout - 1 else b_val[t + 1]
            delta = b_rew[t] + 0.98 * nv * nonterm - b_val[t]
            gae = delta + 0.98 * 0.95 * nonterm * gae
            adv[t] = gae
        ret = adv + b_val

        t_obs = torch.from_numpy(b_obs)
        t_act = torch.from_numpy(b_act)
        t_logp = torch.from_numpy(b_logp)
        t_adv = torch.from_numpy((adv - adv.mean()) / (adv.std() + 1e-8))
        t_ret = torch.from_numpy(ret)

        mb = max(32, rollout // 4)
        for _ in range(6):
            perm = torch.randperm(rollout)
            for s in range(0, rollout, mb):
                idx = perm[s:s + mb]
                _, nlp, ent = model.act(t_obs[idx], t_act[idx])
                ratio = torch.exp(nlp - t_logp[idx])
                pg = torch.max(-t_adv[idx] * ratio, -t_adv[idx] * torch.clamp(ratio, 0.8, 1.2)).mean()
                vf = 0.5 * ((model.value(t_obs[idx]) - t_ret[idx]) ** 2).mean()
                loss = pg + 0.5 * vf - 0.015 * ent.mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        if upd % 4 == 0 or upd == num_updates:
            surv = (sum(recent_survivals) / max(1, len(recent_survivals))) * 100.0
            print(f"  [Seed {args.seed} | Upd {upd:>2}/{num_updates}] eps={ep_idx:>3} | survival_rate={surv:5.1f}% | {time.perf_counter()-t0:.1f}s", flush=True)
            torch.save({"model_state_dict": model.state_dict(), "args": vars(args)}, ckpt_path)

    print(f"[RL-Evader] Saved checkpoint -> {ckpt_path}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--total-decisions", type=int, default=6144)
    p.add_argument("--rollout-decisions", type=int, default=256)
    p.add_argument("--macro-steps", type=int, default=10)
    p.add_argument("--max-ep-steps", type=int, default=800)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--save-dir", type=str, default=os.path.join(PROJ_DIR, "rl_evader_weights"))
    train_rl_evader(p.parse_args())
