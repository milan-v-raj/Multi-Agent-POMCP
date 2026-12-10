"""
CTDE MAPPO Policy Wrapper (Yu et al., NeurIPS 2022) for Option C MuJoCo Benchmarking.

Architecture:
  - Decentralized Actor (Execution Time): Maps each agent's 136-D local observation
    vector (self kinematics, relative peer state, local/shared belief stats, 11x11 local
    occupancy subgrid) -> categorical distribution over 5 discrete velocity commands.
    Strictly zero ground-truth leakage at execution time!
  - Centralized Critic (Training Time Only): Maps global state (all agents' local obs +
    privileged evader pose/velocity during training) -> scalar V(s) for low-variance GAE.
"""

import os
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from .base_policy import BasePursuerPolicy
from ..scenarios import Obstacle


def _ortho_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias_const: float = 0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class MAPPOActorCritic(nn.Module):
    """Decentralized Actor + Centralized Critic for Multi-Agent Pursuit-Evasion."""

    def __init__(self, obs_dim: int = 136, global_state_dim: int = 276, num_actions: int = 5, hidden_dim: int = 256):
        super().__init__()
        self.obs_dim = obs_dim
        self.global_state_dim = global_state_dim
        self.num_actions = num_actions

        self.actor = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, num_actions), std=0.01),
        )

        self.critic = nn.Sequential(
            _ortho_init(nn.Linear(global_state_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, 1), std=1.0),
        )

    def get_action_and_logprob(
        self, obs: torch.Tensor, action: Optional[torch.Tensor] = None, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor(obs)
        dist = Categorical(logits=logits)
        if action is None:
            action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), dist.entropy()

    def get_value(self, global_state: torch.Tensor) -> torch.Tensor:
        return self.critic(global_state).squeeze(-1)


class MAPPOPolicy(BasePursuerPolicy):
    """
    Execution-time decentralized MAPPO policy adhering to `BasePursuerPolicy`.
    Uses ONLY the local `obs` vector (136-D); never reads privileged `info` fields.
    """

    def __init__(
        self,
        weights_path: Optional[str] = None,
        obs_dim: int = 136,
        global_state_dim: int = 276,
        deterministic: bool = True,
        name: str = "MAPPO (CTDE, Yu et al. 2022)"
    ):
        super().__init__(name)
        self.deterministic = deterministic
        self.obs_dim = obs_dim
        self.net = MAPPOActorCritic(obs_dim=obs_dim, global_state_dim=global_state_dim)
        self._base_seed = 42
        self._rng = np.random.default_rng(42)

        if weights_path and os.path.exists(weights_path):
            ckpt = torch.load(weights_path, map_location="cpu")
            state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            self.net.load_state_dict(state)
        self.net.eval()

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self._base_seed = int(seed)
            self._rng = np.random.default_rng(self._base_seed)

    def _canonicalize_obs(self, obs: np.ndarray) -> np.ndarray:
        """Handles both N=2 (136-D) and N>2 observations by projecting to fixed actor `obs_dim`."""
        arr = np.asarray(obs, dtype=np.float32)
        if arr.shape[0] == self.obs_dim:
            return arr
        # Extract self(4) + nearest_peer(4) + belief(7) + local_grid(121)
        self_feat = arr[:4]
        belief_and_grid = arr[-128:]
        peer_block = arr[4:-128]
        if len(peer_block) >= 4:
            peer_feat = peer_block[:4]
        else:
            peer_feat = np.zeros(4, dtype=np.float32)
        return np.concatenate([self_feat, peer_feat, belief_and_grid], axis=0)

    def get_action(
        self,
        obs: np.ndarray,
        info: Dict[str, Any],
        agent_id: int,
        obstacles: List[Obstacle],
        width: int,
        height: int
    ) -> int:
        vec = self._canonicalize_obs(obs)
        with torch.no_grad():
            logits = self.net.actor(torch.from_numpy(vec).unsqueeze(0)).squeeze(0).numpy()
        if self.deterministic:
            return int(np.argmax(logits))
        probs = np.exp(logits - np.max(logits))
        probs = probs / np.sum(probs)
        return int(self._rng.choice(len(probs), p=probs))
