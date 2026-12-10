import os
import math
import random
from abc import ABC, abstractmethod
from typing import List
import numpy as np
import pygame
from .scenarios import Obstacle

class BaseEvader(ABC):
    @abstractmethod
    def get_action(self, evader_pos: np.ndarray, evader_vel: np.ndarray,
                   hunter_positions: List[np.ndarray], obstacles: List[Obstacle],
                   width: int, height: int) -> np.ndarray:
        """Returns a 2D acceleration force vector."""
        pass


class SmartRaycastEvader(BaseEvader):
    """
    8-Directional Raycasting Evader.
    Maximizes distance to the nearest active pursuer while avoiding obstacle collisions and dead ends.
    """
    def __init__(self, max_force: float = 0.45, ray_dist: float = 40.0, wall_penalty_cost: float = 1000.0):
        self.max_force = max_force
        self.ray_dist = ray_dist
        self.wall_penalty_cost = wall_penalty_cost

    def get_action(self, evader_pos: np.ndarray, evader_vel: np.ndarray,
                   hunter_positions: List[np.ndarray], obstacles: List[Obstacle],
                   width: int, height: int) -> np.ndarray:
        best_score = -float('inf')
        best_dir = np.array([0.0, 0.0])

        for angle_deg in range(0, 360, 45):
            rad = math.radians(angle_deg)
            dir_vec = np.array([math.cos(rad), math.sin(rad)])
            test_pos = evader_pos + (dir_vec * self.ray_dist)
            wall_penalty = 0.0

            # 1. Check workspace boundaries
            if not (20 < test_pos[0] < width - 20 and 20 < test_pos[1] < height - 20):
                wall_penalty = self.wall_penalty_cost
            else:
                # 2. Check obstacle proximity with safety buffer
                test_rect = pygame.Rect(test_pos[0] - 12, test_pos[1] - 12, 24, 24)
                for obs in obstacles:
                    if test_rect.colliderect(obs.rect.inflate(30, 30)):
                        wall_penalty = self.wall_penalty_cost
                        break

            # 3. Calculate distance to closest hunter
            if len(hunter_positions) > 0:
                nearest_hunter_dist = min(np.linalg.norm(test_pos - h_pos) for h_pos in hunter_positions)
            else:
                nearest_hunter_dist = 0.0

            # Score = Distance to hunters - penalty for walls
            score = nearest_hunter_dist - wall_penalty

            if score > best_score:
                best_score = score
                best_dir = dir_vec

        if best_score > -500.0 and np.linalg.norm(best_dir) > 0:
            return (best_dir / np.linalg.norm(best_dir)) * self.max_force

        # Fallback random exploration
        random_dir = np.array([random.uniform(-1, 1), random.uniform(-1, 1)])
        norm = np.linalg.norm(random_dir)
        return (random_dir / norm) * self.max_force if norm > 0 else np.array([0.0, 0.0])


class StrategicAdversarialEvader(BaseEvader):
    """
    High-Intelligence Strategic Adversarial Evader.
    Key Capabilities:
    1. 16-Ray High-Resolution Clearance Probing
    2. Active Line-of-Sight (LOS) Occlusion Seeking (Breaks hunter belief tracking)
    3. Cul-de-Sac / Concave Dead-End Lookahead Pruning (Never enters U-traps or blind corners)
    4. Anti-Pincer Angular Gap Maximization (Slips through hunter flanking gaps)
    5. Continuous Tangential Wall Sliding & Momentum Conservation
    """
    def __init__(self, max_force: float = 0.50, num_rays: int = 16, ray_dist: float = 50.0):
        self.max_force = max_force
        self.num_rays = num_rays
        self.ray_dist = ray_dist

    def _check_los_blocked(self, pos: np.ndarray, hunter_pos: np.ndarray, obstacles: List[Obstacle]) -> bool:
        x1, y1 = float(pos[0]), float(pos[1])
        x2, y2 = float(hunter_pos[0]), float(hunter_pos[1])
        for obs in obstacles:
            if obs.collides_line(x1, y1, x2, y2):
                return True
        return False

    def _is_dead_end(self, pos: np.ndarray, obstacles: List[Obstacle], width: int, height: int, radius: float = 35.0) -> bool:
        blocked_count = 0
        for angle_deg in range(0, 360, 45):
            rad = math.radians(angle_deg)
            tp = pos + np.array([math.cos(rad), math.sin(rad)]) * radius
            if not (20 < tp[0] < width - 20 and 20 < tp[1] < height - 20):
                blocked_count += 1
            else:
                for obs in obstacles:
                    if obs.collides_point(tp[0], tp[1], buffer=8.0):
                        blocked_count += 1
                        break
        return blocked_count >= 6

    def get_action(self, evader_pos: np.ndarray, evader_vel: np.ndarray,
                   hunter_positions: List[np.ndarray], obstacles: List[Obstacle],
                   width: int, height: int) -> np.ndarray:
        best_score = -float('inf')
        best_force = np.array([0.0, 0.0], dtype=np.float32)

        dists_to_hunters = [np.linalg.norm(evader_pos - h_pos) for h_pos in hunter_positions] if hunter_positions else [999.0]

        # 16-ray directional sweep
        for i in range(self.num_rays):
            angle_deg = (360.0 / self.num_rays) * i
            rad = math.radians(angle_deg)
            dir_vec = np.array([math.cos(rad), math.sin(rad)], dtype=np.float32)

            test_pos_1 = evader_pos + dir_vec * self.ray_dist
            test_pos_2 = evader_pos + dir_vec * (self.ray_dist * 1.8)

            # 1. Boundary Clearance Check
            if not (20 < test_pos_1[0] < width - 20 and 20 < test_pos_1[1] < height - 20):
                continue
            boundary_penalty = 800.0 if not (15 < test_pos_2[0] < width - 15 and 15 < test_pos_2[1] < height - 15) else 0.0

            # 2. Obstacle Proximity Check
            obs_penalty = 0.0
            for obs in obstacles:
                if obs.collides_point(test_pos_1[0], test_pos_1[1], buffer=12.0):
                    obs_penalty += 1500.0
                if obs.collides_point(test_pos_2[0], test_pos_2[1], buffer=8.0):
                    obs_penalty += 500.0

            if obs_penalty > 1000.0:
                continue

            # 3. Dead-End / Cul-de-Sac Pruning
            dead_end_penalty = 2000.0 if (self._is_dead_end(test_pos_1, obstacles, width, height) or self._is_dead_end(test_pos_2, obstacles, width, height)) else 0.0

            # 4. Multi-Hunter Distance & Anti-Pincer Repulsion
            hunter_dist_score = 0.0
            los_broken_bonus = 0.0

            for h_idx, h_pos in enumerate(hunter_positions):
                d1 = np.linalg.norm(test_pos_1 - h_pos)
                d_curr = dists_to_hunters[h_idx]
                hunter_dist_score += (d1 - d_curr) * 2.5 + d1 * 0.5

                # 5. Occlusion Seeking Bonus (Breaking LOS)
                if self._check_los_blocked(test_pos_1, h_pos, obstacles):
                    los_broken_bonus += 250.0

            # 6. Tangential Momentum Alignment
            vel_norm = np.linalg.norm(evader_vel)
            momentum_bonus = (np.dot(evader_vel / vel_norm, dir_vec) * 30.0) if vel_norm > 1.0 else 0.0

            score = (hunter_dist_score + los_broken_bonus + momentum_bonus 
                     - boundary_penalty - obs_penalty - dead_end_penalty)

            if score > best_score:
                best_score = score
                best_force = dir_vec * self.max_force

        if np.linalg.norm(best_force) > 0.01:
            return best_force

        if np.linalg.norm(evader_vel) > 0.1:
            return (evader_vel / np.linalg.norm(evader_vel)) * self.max_force
        return np.array([self.max_force, 0.0], dtype=np.float32)


class RandomEvader(BaseEvader):
    """Random walking evader with momentum smoothing."""
    def __init__(self, max_force: float = 0.2):
        self.max_force = max_force
        self.current_acc = np.array([0.0, 0.0])

    def get_action(self, evader_pos: np.ndarray, evader_vel: np.ndarray,
                   hunter_positions: List[np.ndarray], obstacles: List[Obstacle],
                   width: int, height: int) -> np.ndarray:
        perturbation = np.array([random.uniform(-0.05, 0.05), random.uniform(-0.05, 0.05)])
        self.current_acc = (self.current_acc * 0.8) + perturbation
        norm = np.linalg.norm(self.current_acc)
        if norm > self.max_force:
            self.current_acc = (self.current_acc / norm) * self.max_force
        return self.current_acc


class KeyboardEvader(BaseEvader):
    """Interactive human player controlling evader via WASD keys."""
    def __init__(self, max_force: float = 0.45):
        self.max_force = max_force

    def get_action(self, evader_pos: np.ndarray, evader_vel: np.ndarray,
                   hunter_positions: List[np.ndarray], obstacles: List[Obstacle],
                   width: int, height: int) -> np.ndarray:
        keys = pygame.key.get_pressed()
        input_vec = np.array([0.0, 0.0])
        if keys[pygame.K_w] or keys[pygame.K_UP]: input_vec[1] = -1.0
        if keys[pygame.K_s] or keys[pygame.K_DOWN]: input_vec[1] = 1.0
        if keys[pygame.K_a] or keys[pygame.K_LEFT]: input_vec[0] = -1.0
        if keys[pygame.K_d] or keys[pygame.K_RIGHT]: input_vec[0] = 1.0

        norm = np.linalg.norm(input_vec)
        if norm > 0:
            return (input_vec / norm) * self.max_force
        return np.array([0.0, 0.0])


class DeceptiveFeintingEvader(StrategicAdversarialEvader):
    """
    Level-2 Theory-of-Mind Deceptive & Voronoi-Minimax Adversarial Evader.
    Upgrades over `StrategicAdversarialEvader`:
      1. Occlusion-Edge J-Hook Feinting (Particle Filter Baiting):
         Tracks when it crosses from visible (`was_visible=True`) into an obstacle's
         occlusion shadow (`currently_visible=False`). Knowing the hunters' SMC particle
         filter propagates belief along the last observed velocity vector `v_entry`,
         it immediately executes a sharp J-hook / velocity reversal (-v_entry or
         perpendicular shadow tangent) while hidden behind the obstacle.
      2. Voronoi Pincer-Bisector Breakout:
         Computes the hunter baseline vector (h_1 - h_0) and boosts escape trajectories
         along the perpendicular Voronoi bisector to slip out of pincer traps before
         being pinned against arena boundaries.
      3. Multi-Horizon Shadow Surfing (24-Ray 3-Stage Probing):
         Evaluates occlusion persistence across both short (45 px) and long (95 px)
         lookahead horizons to orbit obstacles and keep walls between itself and hunters.
    """
    def __init__(
        self,
        max_force: float = 0.50,
        num_rays: int = 24,
        ray_dist: float = 48.0,
        feint_duration: int = 26
    ):
        super().__init__(max_force=max_force, num_rays=num_rays, ray_dist=ray_dist)
        self.feint_duration = feint_duration
        self.was_visible: bool = False
        self.feint_timer: int = 0
        self.last_seen_vel_dir: np.ndarray = np.array([1.0, 0.0], dtype=np.float32)
        self.feint_preferred_dir: Optional[np.ndarray] = None
        self.total_feints_triggered: int = 0

    def reset_state(self):
        self.was_visible = False
        self.feint_timer = 0
        self.last_seen_vel_dir = np.array([1.0, 0.0], dtype=np.float32)
        self.feint_preferred_dir = None
        self.total_feints_triggered = 0

    def get_action(
        self,
        evader_pos: np.ndarray,
        evader_vel: np.ndarray,
        hunter_positions: List[np.ndarray],
        obstacles: List[Obstacle],
        width: int,
        height: int
    ) -> np.ndarray:
        currently_visible = any(
            not self._check_los_blocked(evader_pos, h_pos, obstacles)
            for h_pos in hunter_positions
        )

        vel_norm = float(np.linalg.norm(evader_vel))
        if currently_visible:
            if vel_norm > 1.0:
                self.last_seen_vel_dir = (evader_vel / vel_norm).astype(np.float32)
            self.feint_timer = 0
            self.feint_preferred_dir = None
        else:
            # Transitioned from Visible -> Occluded: Trigger J-Hook Deceptive Feint!
            if self.was_visible and vel_norm > 1.0:
                self.feint_timer = self.feint_duration
                self.total_feints_triggered += 1
                # Choose the J-hook tangent/reversal (-v_entry rotated +/- 135 deg)
                # that maximizes distance from the nearest hunter while staying occluded
                v_x, v_y = float(self.last_seen_vel_dir[0]), float(self.last_seen_vel_dir[1])
                cand_dirs = [
                    np.array([-v_x, -v_y], dtype=np.float32),
                    np.array([-v_y,  v_x], dtype=np.float32),
                    np.array([ v_y, -v_x], dtype=np.float32),
                ]
                best_cand = cand_dirs[0]
                best_cand_score = -1e9
                for c_dir in cand_dirs:
                    tp = evader_pos + c_dir * 55.0
                    if not (25 < tp[0] < width - 25 and 25 < tp[1] < height - 25):
                        continue
                    if any(obs.collides_point(tp[0], tp[1], buffer=12.0) for obs in obstacles):
                        continue
                    occluded_all = all(
                        self._check_los_blocked(tp, hp, obstacles) for hp in hunter_positions
                    )
                    min_hd = min(float(np.linalg.norm(tp - hp)) for hp in hunter_positions) if hunter_positions else 0.0
                    c_score = min_hd + (350.0 if occluded_all else 0.0)
                    if c_score > best_cand_score:
                        best_cand_score = c_score
                        best_cand = c_dir
                self.feint_preferred_dir = best_cand
            elif self.feint_timer > 0:
                self.feint_timer -= 1

        self.was_visible = currently_visible

        # Compute Voronoi Pincer-Bisector when 2+ hunters are active
        voronoi_bisector = None
        if len(hunter_positions) >= 2:
            h0, h1 = hunter_positions[0], hunter_positions[1]
            baseline = h1 - h0
            base_len = float(np.linalg.norm(baseline))
            if base_len > 15.0:
                perp1 = np.array([-baseline[1], baseline[0]], dtype=np.float32) / base_len
                perp2 = -perp1
                # Pick the bisector pointing away from arena walls / hunter centroid
                mid_h = 0.5 * (h0 + h1)
                from_mid = evader_pos - mid_h
                voronoi_bisector = perp1 if float(np.dot(perp1, from_mid)) >= 0.0 else perp2

        best_score = -float("inf")
        best_force = np.array([0.0, 0.0], dtype=np.float32)
        dists_to_hunters = [
            float(np.linalg.norm(evader_pos - h_pos)) for h_pos in hunter_positions
        ] if hunter_positions else [999.0]
        min_hunter_dist = min(dists_to_hunters)

        for i in range(self.num_rays):
            angle_deg = (360.0 / self.num_rays) * i
            rad = math.radians(angle_deg)
            dir_vec = np.array([math.cos(rad), math.sin(rad)], dtype=np.float32)

            test_pos_1 = evader_pos + dir_vec * self.ray_dist
            test_pos_2 = evader_pos + dir_vec * (self.ray_dist * 1.95)

            if not (20 < test_pos_1[0] < width - 20 and 20 < test_pos_1[1] < height - 20):
                continue
            boundary_penalty = 850.0 if not (20 < test_pos_2[0] < width - 20 and 20 < test_pos_2[1] < height - 20) else 0.0

            obs_penalty = 0.0
            for obs in obstacles:
                if obs.collides_point(test_pos_1[0], test_pos_1[1], buffer=12.0):
                    obs_penalty += 1600.0
                if obs.collides_point(test_pos_2[0], test_pos_2[1], buffer=9.0):
                    obs_penalty += 550.0
            if obs_penalty > 1000.0:
                continue

            dead_end_penalty = 2200.0 if (
                self._is_dead_end(test_pos_1, obstacles, width, height)
                or self._is_dead_end(test_pos_2, obstacles, width, height)
            ) else 0.0

            hunter_dist_score = 0.0
            los_broken_bonus = 0.0
            for h_idx, h_pos in enumerate(hunter_positions):
                d1 = float(np.linalg.norm(test_pos_1 - h_pos))
                d2 = float(np.linalg.norm(test_pos_2 - h_pos))
                d_curr = dists_to_hunters[h_idx]
                hunter_dist_score += (d1 - d_curr) * 2.4 + (d2 - d_curr) * 0.8 + d1 * 0.45

                if self._check_los_blocked(test_pos_1, h_pos, obstacles):
                    los_broken_bonus += 240.0
                if self._check_los_blocked(test_pos_2, h_pos, obstacles):
                    los_broken_bonus += 140.0

            # Voronoi Pincer-Breakout Bonus when hunters are closing in (< 260 px)
            voronoi_bonus = 0.0
            if voronoi_bisector is not None and min_hunter_dist < 260.0:
                voronoi_bonus = max(0.0, float(np.dot(dir_vec, voronoi_bisector))) * 140.0

            # Deceptive J-Hook Feint Bonus vs. Momentum Alignment
            feint_bonus = 0.0
            if self.feint_timer > 0 and not currently_visible:
                # Penalize continuing along the baited particle filter velocity vector `last_seen_vel_dir`
                align_with_bait = float(np.dot(dir_vec, self.last_seen_vel_dir))
                feint_bonus -= align_with_bait * 420.0
                if self.feint_preferred_dir is not None:
                    feint_bonus += float(np.dot(dir_vec, self.feint_preferred_dir)) * 380.0
                momentum_bonus = 0.0
            else:
                momentum_bonus = (float(np.dot(evader_vel / vel_norm, dir_vec)) * 28.0) if vel_norm > 1.0 else 0.0

            score = (
                hunter_dist_score
                + los_broken_bonus
                + voronoi_bonus
                + feint_bonus
                + momentum_bonus
                - boundary_penalty
                - obs_penalty
                - dead_end_penalty
            )

            if score > best_score:
                best_score = score
                best_force = dir_vec * self.max_force

        if np.linalg.norm(best_force) > 0.01:
            return best_force

        if vel_norm > 0.1:
            return (evader_vel / vel_norm) * self.max_force
        return np.array([self.max_force, 0.0], dtype=np.float32)


class MinimaxVisibilityEvader(BaseEvader):
    """
    Held-Out Non-Feinting Rational Evader (Suite F Generalization Test).

    Unlike `DeceptiveFeintingEvader`, this adversary does NOT execute scripted J-hook
    reversals. Instead, it maximizes a 2-step minimax safety margin against the closest
    pursuer while seeking obstacle occlusion and maximizing exit degrees-of-freedom.
    Used to verify that Counter-Deception + Intention Sharing generalize cleanly to
    unseen rational evader policies.
    """

    def __init__(self, max_force: float = 0.50, num_rays: int = 16, step_dist: float = 45.0):
        self.max_force = max_force
        self.num_rays = num_rays
        self.step_dist = step_dist

    @staticmethod
    def _los_blocked(p1: np.ndarray, p2: np.ndarray, obstacles: List[Obstacle]) -> bool:
        x1, y1 = float(p1[0]), float(p1[1])
        x2, y2 = float(p2[0]), float(p2[1])
        for obs in obstacles:
            if obs.collides_line(x1, y1, x2, y2):
                return True
        return False

    def _exit_clearance(self, pos: np.ndarray, obstacles: List[Obstacle], width: int, height: int) -> int:
        open_dirs = 0
        for ang in range(0, 360, 45):
            r = math.radians(ang)
            tp = pos + np.array([math.cos(r), math.sin(r)], dtype=np.float32) * 35.0
            if not (25.0 < tp[0] < width - 25.0 and 25.0 < tp[1] < height - 25.0):
                continue
            blocked = any(obs.collides_point(float(tp[0]), float(tp[1]), buffer=8.0) for obs in obstacles)
            if not blocked:
                open_dirs += 1
        return open_dirs

    def get_action(
        self,
        evader_pos: np.ndarray,
        evader_vel: np.ndarray,
        hunter_positions: List[np.ndarray],
        obstacles: List[Obstacle],
        width: int,
        height: int
    ) -> np.ndarray:
        best_score = -float("inf")
        best_force = np.array([0.0, 0.0], dtype=np.float32)
        vel_norm = float(np.linalg.norm(evader_vel))

        for i in range(self.num_rays):
            ang = math.radians((360.0 / self.num_rays) * i)
            d_vec = np.array([math.cos(ang), math.sin(ang)], dtype=np.float32)
            p1 = evader_pos + d_vec * self.step_dist
            p2 = evader_pos + d_vec * (self.step_dist * 1.9)

            if not (22.0 < p1[0] < width - 22.0 and 22.0 < p1[1] < height - 22.0):
                continue
            if any(obs.collides_point(float(p1[0]), float(p1[1]), buffer=12.0) for obs in obstacles):
                continue

            # Minimax: maximize distance to the CLOSEST pursuer after 1-step and 2-step lookahead
            min_d1 = min((float(np.linalg.norm(p1 - hp)) for hp in hunter_positions), default=500.0)
            min_d2 = min((float(np.linalg.norm(p2 - hp)) for hp in hunter_positions), default=500.0)
            mean_d1 = float(np.mean([float(np.linalg.norm(p1 - hp)) for hp in hunter_positions])) if hunter_positions else 500.0

            # Occlusion & escape mobility bonuses
            occluded_all = all(self._los_blocked(p1, hp, obstacles) for hp in hunter_positions) if hunter_positions else False
            vis_bonus = 120.0 if occluded_all else 0.0
            mobility_bonus = 22.0 * self._exit_clearance(p1, obstacles, width, height)

            # Soft boundary margin penalty
            margin_x = min(p1[0], width - p1[0])
            margin_y = min(p1[1], height - p1[1])
            wall_pen = max(0.0, 65.0 - min(margin_x, margin_y)) * 3.5

            mom_bonus = (float(np.dot(evader_vel / vel_norm, d_vec)) * 20.0) if vel_norm > 0.8 else 0.0

            score = (1.8 * min_d1 + 0.7 * min_d2 + 0.4 * mean_d1 + vis_bonus + mobility_bonus + mom_bonus - wall_pen)
            if score > best_score:
                best_score = score
                best_force = d_vec * self.max_force

        if float(np.linalg.norm(best_force)) > 0.01:
            return best_force
        if vel_norm > 0.1:
            return (evader_vel / vel_norm) * self.max_force
        return np.array([self.max_force, 0.0], dtype=np.float32)


class GeodesicAdversarialEvader(BaseEvader):
    """
    Competent Non-Corner-Trapped Geodesic Adversarial Evader (Pursuit-Evasion Game Standard).

    Uses the arena's static obstacle geometry to compute geodesic shortest-path distances
    from all pursuers, routing smoothly along high-clearance escape loops toward walkable
    cells maximizing:
        min_j d_geo(cell, hunter_j) + occlusion_bonus + corridor_clearance - travel_cost
    with LOS string-pulling and proprioceptive stall recovery. Never gets trivially wedged
    in corners, forcing genuine multi-agent topological encirclement and belief tracking!
    """

    def __init__(self, max_force: float = 0.55, replan_interval: int = 8):
        self.max_force = max_force
        self.replan_interval = replan_interval
        self._gmap = None
        self._step = 0
        self._path: List[np.ndarray] = []
        self._target: Optional[np.ndarray] = None
        self._prev_pos: Optional[np.ndarray] = None
        self._stuck_count: int = 0

    def reset_state(self):
        self._step = 0
        self._path = []
        self._target = None
        self._prev_pos = None
        self._stuck_count = 0

    def get_action(
        self,
        evader_pos: np.ndarray,
        evader_vel: np.ndarray,
        hunter_positions: List[np.ndarray],
        obstacles: List[Obstacle],
        width: int,
        height: int
    ) -> np.ndarray:
        from .baselines.geodesic_belief_graph_pomcp import GeodesicMapCache

        if self._gmap is None or self._gmap.obstacles != obstacles:
            self._gmap = GeodesicMapCache(obstacles, width, height, grid_size=20)
        gmap = self._gmap
        self._step += 1

        if self._prev_pos is not None and float(np.linalg.norm(evader_pos - self._prev_pos)) < 0.7:
            self._stuck_count += 1
        else:
            self._stuck_count = 0
        self._prev_pos = evader_pos.copy()

        # Replan escape goal along geodesic escape graph
        need_replan = (
            (self._step % self.replan_interval == 1)
            or (not self._path)
            or (self._stuck_count >= 5)
        )

        if need_replan and hunter_positions:
            d_self = gmap.distance_field(evader_pos)
            d_hunters = [gmap.distance_field(hp) for hp in hunter_positions]

            rr = gmap.walkable_rc[:, 0]
            cc = gmap.walkable_rc[:, 1]
            ds = d_self[rr, cc]
            clr = gmap.clearance[rr, cc]
            pts = gmap.walkable_xy

            d_min_h = np.min(np.stack([dh[rr, cc] for dh in d_hunters], axis=0), axis=0)
            d_sum_h = np.sum(np.stack([dh[rr, cc] for dh in d_hunters], axis=0), axis=0)

            # Evader ONLY picks cells it can safely reach BEFORE any hunter arrives (strict dominance!)
            safe_margin = d_min_h - 0.85 * ds
            valid = (ds >= 40.0) & (ds <= 420.0) & (safe_margin > 15.0)
            if not np.any(valid):
                valid = (ds >= 25.0) & (ds <= 420.0)

            v_pts = pts[valid]
            v_ds = ds[valid]
            v_dmin = d_min_h[valid]
            v_dsum = d_sum_h[valid]
            v_clr = clr[valid]
            v_margin = safe_margin[valid]

            # Penalize arena corners/walls (keep evader cycling on interior obstacle loops!)
            wall_dist = np.minimum(
                np.minimum(v_pts[:, 0], width - v_pts[:, 0]),
                np.minimum(v_pts[:, 1], height - v_pts[:, 1]),
            )
            corner_pen = np.where(wall_dist < 65.0, (65.0 - wall_dist) * 2.5, 0.0)

            # Bonus for cells occluded from the closest hunter (breaks hunter LOS!)
            occ_bonus = np.zeros(len(v_pts), dtype=np.float32)
            # Evaluate LOS occlusion on top-30 candidates for speed (< 0.15 ms)
            pre_score = (
                1.35 * v_dmin
                + 0.25 * v_dsum
                + 0.60 * np.minimum(v_margin, 200.0)
                + 95.0 * v_clr
                - 0.35 * v_ds
                - corner_pen
            )
            top_k = np.argsort(pre_score)[-min(30, len(pre_score)):]
            best_idx = int(top_k[-1])
            best_tot = -1e9
            for idx in top_k:
                pt = v_pts[idx]
                occluded_all = all(not gmap.has_los(hp, pt) for hp in hunter_positions)
                tot = float(pre_score[idx]) + (110.0 if occluded_all else 0.0)
                if tot > best_tot:
                    best_tot = tot
                    best_idx = int(idx)

            self._target = v_pts[best_idx].copy()
            d_tgt = gmap.distance_field(self._target)
            new_path = gmap.extract_path(evader_pos, self._target, d_goal=d_tgt)
            if new_path:
                self._path = new_path

        while self._path and float(np.linalg.norm(evader_pos - self._path[0])) < 24.0:
            self._path.pop(0)

        if self._path:
            aim = gmap.string_pull_waypoint(evader_pos, self._path, max_lookahead_px=150.0)
            dvec = aim - evader_pos
            dn = float(np.linalg.norm(dvec))
            if dn > 1e-3:
                return (dvec / dn).astype(np.float32) * self.max_force

        # Fallback: move away from nearest hunter along highest-clearance neighbor
        r0, c0 = gmap.nearest_walkable_rc(evader_pos)
        best_pt = gmap.rc_to_xy(r0, c0)
        best_sc = -1e9
        for nr, nc, _ in gmap.neighbors[r0 * gmap.cols + c0]:
            pt = gmap.rc_to_xy(nr, nc)
            sc = min((float(np.linalg.norm(pt - hp)) for hp in hunter_positions), default=0.0) + 40.0 * float(gmap.clearance[nr, nc])
            if sc > best_sc:
                best_sc = sc
                best_pt = pt
        dvec = best_pt - evader_pos
        dn = float(np.linalg.norm(dvec))
        return ((dvec / dn) * self.max_force).astype(np.float32) if dn > 1e-3 else np.array([self.max_force, 0.0], dtype=np.float32)


class StealthHidingEvader(BaseEvader):
    """
    Hide-and-Seek / Visibility-Minimizing Evader (Option 2 Regime B).

    Instead of continuously fleeing in the open, this evader actively seeks deep
    occlusion shadows outside hunter line-of-sight and holds position quietly until
    a pursuer approaches within `trigger_dist` (215 px), then slips silently behind
    a different obstacle to break tracking and induce multi-modal shadow beliefs.
    """

    def __init__(self, max_force: float = 0.55, trigger_dist: float = 215.0, replan_interval: int = 12):
        self.max_force = max_force
        self.trigger_dist = trigger_dist
        self.replan_interval = replan_interval
        self._gmap = None
        self._step = 0
        self._path: List[np.ndarray] = []
        self._hide_spot: Optional[np.ndarray] = None

    def reset_state(self):
        self._step = 0
        self._path = []
        self._hide_spot = None

    def get_action(
        self,
        evader_pos: np.ndarray,
        evader_vel: np.ndarray,
        hunter_positions: List[np.ndarray],
        obstacles: List[Obstacle],
        width: int,
        height: int
    ) -> np.ndarray:
        from .baselines.geodesic_belief_graph_pomcp import GeodesicMapCache

        if self._gmap is None or self._gmap.obstacles != obstacles:
            self._gmap = GeodesicMapCache(obstacles, width, height, grid_size=20)
        gmap = self._gmap
        self._step += 1

        if not hunter_positions:
            return np.array([0.0, 0.0], dtype=np.float32)

        min_h_dist = min(float(np.linalg.norm(evader_pos - hp)) for hp in hunter_positions)
        is_hidden_now = all((float(np.linalg.norm(evader_pos - hp)) > 250.0 or not gmap.has_los(hp, evader_pos)) for hp in hunter_positions)

        # Hold silently in deep shadow when safely undetected and no hunter is close
        if is_hidden_now and min_h_dist > self.trigger_dist and self._hide_spot is not None:
            if float(np.linalg.norm(evader_pos - self._hide_spot)) < 35.0:
                return np.array([0.0, 0.0], dtype=np.float32)

        need_replan = (
            (self._hide_spot is None)
            or (not is_hidden_now)
            or (min_h_dist <= self.trigger_dist and self._step % self.replan_interval == 0)
            or (not self._path)
        )

        if need_replan:
            d_self = gmap.distance_field(evader_pos)
            d_hunters = [gmap.distance_field(hp) for hp in hunter_positions]
            rr, cc = gmap.walkable_rc[:, 0], gmap.walkable_rc[:, 1]
            ds = d_self[rr, cc]
            dmin = np.min(np.stack([dh[rr, cc] for dh in d_hunters], axis=0), axis=0)
            pts = gmap.walkable_xy

            # Prefer cells safely reachable before hunters that are far from hunters and occluded
            valid = (ds >= 40.0) & (ds <= 480.0) & ((dmin - 0.80 * ds) > 20.0)
            if not np.any(valid):
                valid = (ds >= 30.0) & (ds <= 480.0)
            v_pts, v_ds, v_dmin = pts[valid], ds[valid], dmin[valid]

            pre = 1.15 * v_dmin - 0.45 * v_ds
            top_k = np.argsort(pre)[-min(45, len(pre)):]
            best_idx = int(top_k[-1])
            best_sc = -1e9
            for idx in top_k:
                pt = v_pts[idx]
                occluded = all(not gmap.has_los(hp, pt) for hp in hunter_positions)
                sc = float(pre[idx]) + (260.0 if occluded else -150.0)
                if sc > best_sc:
                    best_sc = sc
                    best_idx = int(idx)
            self._hide_spot = v_pts[best_idx].copy()
            self._path = gmap.extract_path(evader_pos, self._hide_spot)

        while self._path and float(np.linalg.norm(evader_pos - self._path[0])) < 24.0:
            self._path.pop(0)
        if self._path:
            aim = gmap.string_pull_waypoint(evader_pos, self._path, max_lookahead_px=150.0)
            dv = aim - evader_pos
            dn = float(np.linalg.norm(dv))
            if dn > 1e-3:
                return (dv / dn).astype(np.float32) * self.max_force
        return np.array([0.0, 0.0], dtype=np.float32)


class GoalSeekingEvader(BaseEvader):
    """
    Perimeter-Breach / Checkpoint-Seeking Evader (Option 2 Regime C).

    Unlike a pure fleeing evader, this adversary races between opposing arena
    checkpoints/exits while taking obstacle-aware detours around nearby hunters
    (willing to slip PAST a pursuer rather than only retreating from it).
    """

    def __init__(self, max_force: float = 0.55, replan_interval: int = 10):
        self.max_force = max_force
        self.replan_interval = replan_interval
        self._gmap = None
        self._step = 0
        self._goals: List[np.ndarray] = []
        self._goal_idx = 0
        self._path: List[np.ndarray] = []

    def reset_state(self):
        self._step = 0
        self._goals = []
        self._goal_idx = 0
        self._path = []

    def get_action(
        self,
        evader_pos: np.ndarray,
        evader_vel: np.ndarray,
        hunter_positions: List[np.ndarray],
        obstacles: List[Obstacle],
        width: int,
        height: int
    ) -> np.ndarray:
        from .baselines.geodesic_belief_graph_pomcp import GeodesicMapCache

        if self._gmap is None or self._gmap.obstacles != obstacles:
            self._gmap = GeodesicMapCache(obstacles, width, height, grid_size=20)
        gmap = self._gmap
        self._step += 1

        if not self._goals:
            raw_pts = [
                np.array([70.0, 70.0], dtype=np.float32),
                np.array([width - 70.0, height - 70.0], dtype=np.float32),
                np.array([70.0, height - 70.0], dtype=np.float32),
                np.array([width - 70.0, 70.0], dtype=np.float32),
            ]
            self._goals = [gmap.rc_to_xy(*gmap.nearest_walkable_rc(p)) for p in raw_pts]
            # Pick the checkpoint farthest from the evader initially
            self._goal_idx = int(np.argmax([float(np.linalg.norm(g - evader_pos)) for g in self._goals]))

        cur_goal = self._goals[self._goal_idx]
        if float(np.linalg.norm(evader_pos - cur_goal)) < 45.0:
            # Advance to the checkpoint maximizing distance from hunters
            best_g = (self._goal_idx + 1) % len(self._goals)
            best_sc = -1e9
            for gi, gpt in enumerate(self._goals):
                if gi == self._goal_idx:
                    continue
                d_h = min((float(np.linalg.norm(gpt - hp)) for hp in hunter_positions), default=500.0)
                if d_h > best_sc:
                    best_sc = d_h
                    best_g = gi
            self._goal_idx = best_g
            cur_goal = self._goals[self._goal_idx]
            self._path = []

        if self._step % self.replan_interval == 1 or not self._path:
            # If a hunter sits directly on the current goal, switch to the safest alternative checkpoint
            if hunter_positions and min(float(np.linalg.norm(cur_goal - hp)) for hp in hunter_positions) < 110.0:
                self._goal_idx = int(np.argmax([
                    min(float(np.linalg.norm(g - hp)) for hp in hunter_positions) for g in self._goals
                ]))
                cur_goal = self._goals[self._goal_idx]

            # Build hunter-avoiding path toward checkpoint using weighted geodesic descent
            d_goal = gmap.distance_field(cur_goal).copy()
            if hunter_positions:
                rr, cc = gmap.walkable_rc[:, 0], gmap.walkable_rc[:, 1]
                pts = gmap.walkable_xy
                d_h_min = np.min(np.stack([np.linalg.norm(pts - hp[None, :], axis=1) for hp in hunter_positions], axis=0), axis=0)
                # Soft danger field around hunters so evader slips around them toward its goal
                danger = np.where(d_h_min < 160.0, (160.0 - d_h_min) * 3.0, 0.0)
                d_goal[rr, cc] += danger
            self._path = gmap.extract_path(evader_pos, cur_goal, d_goal=d_goal)

        while self._path and float(np.linalg.norm(evader_pos - self._path[0])) < 24.0:
            self._path.pop(0)
        if self._path:
            aim = gmap.string_pull_waypoint(evader_pos, self._path, max_lookahead_px=150.0)
            dv = aim - evader_pos
            dn = float(np.linalg.norm(dv))
            if dn > 1e-3:
                return (dv / dn).astype(np.float32) * self.max_force
        return np.array([self.max_force, 0.0], dtype=np.float32)


class RLAdaptiveEvader(BaseEvader):
    """
    Independent PPO-Trained Adaptive Evader (Option 2 — Zero Self-Authorship Bias).

    Loads a frozen PPO hierarchical evader checkpoint trained exclusively against
    `Voronoi + BS-PF` and `Reactive A*` (never exposed to `GeoCut-BS`).
    """

    def __init__(self, weights_path: str, max_force: float = 0.55, replan_interval: int = 10, deterministic: bool = True):
        import torch
        from .train.train_rl_evader import RLEvaderNet
        self.max_force = max_force
        self.replan_interval = replan_interval
        self.deterministic = deterministic
        self.net = RLEvaderNet(obs_dim=20, num_actions=12, hidden=128)
        if weights_path and os.path.exists(weights_path):
            ckpt = torch.load(weights_path, map_location="cpu")
            state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            self.net.load_state_dict(state)
        self.net.eval()
        self._gmap = None
        self._step = 0
        self._path: List[np.ndarray] = []

    def reset_state(self):
        self._step = 0
        self._path = []

    def get_action(
        self,
        evader_pos: np.ndarray,
        evader_vel: np.ndarray,
        hunter_positions: List[np.ndarray],
        obstacles: List[Obstacle],
        width: int,
        height: int
    ) -> np.ndarray:
        import torch
        from .baselines.geodesic_belief_graph_pomcp import GeodesicMapCache
        from .train.train_rl_evader import extract_evader_obs, evader_macro_target

        if self._gmap is None or self._gmap.obstacles != obstacles:
            self._gmap = GeodesicMapCache(obstacles, width, height, grid_size=20)
        gmap = self._gmap
        self._step += 1

        if self._step % self.replan_interval == 1 or not self._path:
            ev_obs = extract_evader_obs(evader_pos, evader_vel, hunter_positions, gmap)
            with torch.no_grad():
                logits = self.net.actor(torch.from_numpy(ev_obs).unsqueeze(0)).squeeze(0).numpy()
            act = int(np.argmax(logits)) if self.deterministic else int(np.random.choice(len(logits), p=np.exp(logits - np.max(logits)) / np.sum(np.exp(logits - np.max(logits)))))
            tgt = evader_macro_target(act, evader_pos, gmap, hunter_positions=hunter_positions)
            self._path = gmap.extract_path(evader_pos, tgt)

        while self._path and float(np.linalg.norm(evader_pos - self._path[0])) < 24.0:
            self._path.pop(0)
        if self._path:
            aim = gmap.string_pull_waypoint(evader_pos, self._path, max_lookahead_px=150.0)
            dv = aim - evader_pos
            dn = float(np.linalg.norm(dv))
            if dn > 1e-3:
                return (dv / dn).astype(np.float32) * self.max_force
        return np.array([self.max_force, 0.0], dtype=np.float32)
