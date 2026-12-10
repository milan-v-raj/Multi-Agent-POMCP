from typing import Dict, Any, List, Optional
import numpy as np
from .base_policy import BasePursuerPolicy
from .shared_navigator import SharedUnicycleNavigator
from ..scenarios import Obstacle


class ReactiveAStarPolicy(BasePursuerPolicy):
    """
    Shortest-Path Reactive Belief-Mean Pursuit Baseline.
    Uses the identical `SharedUnicycleNavigator` low-level controller & patrol
    for 100% fair navigation parity against planning methods.
    """

    def __init__(self, name: str = "Reactive A*", replan_interval: int = 10):
        super().__init__(name)
        self.replan_interval = replan_interval
        self.nav = SharedUnicycleNavigator()
        self._base_seed = 42
        self._rngs: Dict[int, np.random.Generator] = {}

    def _get_rng(self, agent_id: int) -> np.random.Generator:
        if agent_id not in self._rngs:
            self._rngs[agent_id] = np.random.default_rng(self._base_seed + 911 * (agent_id + 1))
        return self._rngs[agent_id]

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self._base_seed = int(seed)
        self._rngs.clear()
        self.nav.reset()

    def get_action(
        self,
        obs: np.ndarray,
        info: Dict[str, Any],
        agent_id: int,
        obstacles: List[Obstacle],
        width: int,
        height: int
    ) -> int:
        gmap = self.nav.ensure_map(obstacles, width, height)
        h_positions = info["hunter_positions"]
        h_velocities = info["hunter_velocities"]
        h_pos = h_positions[agent_id]
        h_vel = h_velocities[agent_id]
        step = int(info.get("current_step", 0))
        rng = self._get_rng(agent_id)

        agent_beliefs = info.get("agent_beliefs", None)
        if agent_beliefs is not None and agent_id < len(agent_beliefs):
            ab = agent_beliefs[agent_id]
            b_mean = ab.get("belief_mean", None)
            is_active = bool(ab.get("is_belief_active", False)) and (b_mean is not None)
        else:
            b_mean = info.get("belief_mean", None)
            is_active = bool(info.get("is_belief_active", False)) and (b_mean is not None)

        if is_active and b_mean is not None:
            plan_offset = (agent_id * 5) % self.replan_interval
            if (step + plan_offset) % self.replan_interval == 0 or not self.nav.current_paths.get(agent_id):
                tr, tc = gmap.nearest_walkable_rc(b_mean)
                target = gmap.rc_to_xy(tr, tc)
                self.nav.set_goal(agent_id, h_pos, target)
        else:
            self.nav.step_patrol(agent_id, h_pos, step, width, height)

        return self.nav.compute_action(agent_id, h_pos, h_vel, h_positions, rng, smooth=True)
