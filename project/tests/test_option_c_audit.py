"""
Option C Verification & Scientific Audit Test Suite.

Validates:
  1. Zero ground-truth leakage across all policies (BeliefGraph modes, Voronoi, POMCPOW).
  2. Strict per-agent particle filter isolation & byte-accurate radio accounting.
  3. Exact Bellman DAG backup math & NumPy-vs-PyTorch leaf value head parity (< 1e-5).
  4. Deterministic cross-process paired seeding independent of PYTHONHASHSEED.
  5. ROS 2 PomcpRos2Node regression checks (Bug 1, Bug 2, 24-byte Intention Bus).
  6. N=3 pursuers & held-out procedural map compatibility in MuJoCo.
"""

import os
import sys
import subprocess
import numpy as np
import torch

PROJ_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJ_DIR not in sys.path:
    sys.path.insert(0, PROJ_DIR)

from deep_pomcp_env import (
    make_mujoco_env, make_env, DeceptiveFeintingEvader, MinimaxVisibilityEvader,
    GeodesicAdversarialEvader, RLAdaptiveEvader, Obstacle
)
from deep_pomcp_env.baselines.belief_graph_pomcp import (
    BeliefGraphDeepPOMCPPolicy, DAGBeliefNode, FastNumpyPointNet, FastNumpyValueHead
)
from deep_pomcp_env.baselines.geodesic_belief_graph_pomcp import GeodesicBeliefGraphPOMCPPolicy
from deep_pomcp_env.baselines.voronoi_pursuit import VoronoiPursuitPolicy
from deep_pomcp_env.baselines.pomcpow import POMCPOWPolicy
from deep_pomcp_env.baselines.mappo_policy import MAPPOPolicy
from deep_pomcp_env.baselines.hier_mappo_policy import HierMAPPOPolicy
from ros2_bridge.pomcp_ros2_node import PomcpRos2Node, Float32MultiArray


WEIGHTS_PATH = os.path.join(PROJ_DIR, "deep_pomcp_weights.pth")


def test_zero_ground_truth_leakage():
    """Verify every policy outputs identical actions when evader_ground_truth is stripped from info."""
    policies = [
        lambda: BeliefGraphDeepPOMCPPolicy(
            weights_path=WEIGHTS_PATH, num_simulations=10, max_depth=4,
            enable_dag_merging=True, enable_event_trigger=True,
            enable_counter_deception=True, coordination_mode="belief_plus_intention"
        ),
        lambda: BeliefGraphDeepPOMCPPolicy(
            weights_path=WEIGHTS_PATH, num_simulations=10, max_depth=4,
            enable_dag_merging=True, enable_event_trigger=True,
            enable_counter_deception=True, coordination_mode="predicted_partner_shaping"
        ),
        lambda: VoronoiPursuitPolicy(),
        lambda: VoronoiPursuitPolicy(enable_shadow_pf=True, geodesic_metric=False),
        lambda: VoronoiPursuitPolicy(enable_shadow_pf=True, geodesic_metric=True),
        lambda: POMCPOWPolicy(num_simulations=15, max_depth=4),
        lambda: GeodesicBeliefGraphPOMCPPolicy(
            weights_path=WEIGHTS_PATH, num_simulations=10, max_depth=4, enable_geodesic_mcts=False
        ),
        lambda: GeodesicBeliefGraphPOMCPPolicy(
            weights_path=WEIGHTS_PATH, num_simulations=10, max_depth=4, enable_geodesic_mcts=True
        ),
        lambda: MAPPOPolicy(
            weights_path=os.path.join(PROJ_DIR, "mappo_weights", "mappo_mujoco_seed0.pth"),
            deterministic=True
        ),
        lambda: HierMAPPOPolicy(
            weights_path=os.path.join(PROJ_DIR, "hier_mappo_weights", "hier_mappo_seed0.pth"),
            deterministic=True
        ),
    ]

    for make_pol in policies:
        env = make_mujoco_env(density_preset="u_trap", evader_policy=DeceptiveFeintingEvader(), max_steps=60)
        obs, info = env.reset(seed=12345)

        pol_full = make_pol()
        pol_redacted = make_pol()
        pol_full.reset(seed=777)
        pol_redacted.reset(seed=777)

        for step in range(25):
            info_redacted = {
                k: v for k, v in info.items()
                if k not in ("evader_ground_truth", "evader_heading")
            }
            actions_full = {}
            actions_red = {}
            for i in range(2):
                actions_full[f"agent_{i}"] = pol_full.get_action(
                    obs[f"agent_{i}"], info, i, env.obstacles, env.width, env.height
                )
                actions_red[f"agent_{i}"] = pol_redacted.get_action(
                    obs[f"agent_{i}"], info_redacted, i, env.obstacles, env.width, env.height
                )
            assert actions_full == actions_red, f"Ground-truth leak detected in {pol_full.name} at step {step}!"
            obs, _, term, trunc, info = env.step(actions_full)
            if term["__all__"] or trunc["__all__"]:
                break


def test_decentralized_particle_filter_isolation():
    """
    Place Agent 0 with clear LOS to the evader and Agent 1 occluded behind a wall.
    Assert:
      - comm_mode='none' and 'intention_only': pfs[0] initializes, pfs[1] stays uninitialized, 0 belief bytes.
      - comm_mode='belief_only': both pfs[0] and pfs[1] initialize, bytes_transmitted_belief == 16.
    """
    wall = [
        Obstacle(0, 0, 800, 10),
        Obstacle(0, 590, 800, 10),
        Obstacle(0, 0, 10, 600),
        Obstacle(790, 0, 10, 600),
        Obstacle(360, 260, 60, 320),  # Blocks lower-left (Agent 1) from lower-right (Evader), leaves upper clear
    ]

    for mode in ("none", "intention_only", "belief_only"):
        env = make_env(density_preset="open", num_hunters=2, comm_mode=mode)
        env.reset(seed=101)
        env.obstacles = wall
        env._build_occupancy_map()
        env.hunter_pos[0] = np.array([620.0, 120.0], dtype=np.float32)  # Clear LOS to evader (right of wall)
        env.hunter_pos[1] = np.array([150.0, 480.0], dtype=np.float32)  # Occluded behind wall (left of wall)
        env.evader_pos = np.array([620.0, 460.0], dtype=np.float32)
        for pf in env.pfs:
            pf.clear()
        env.bytes_transmitted_belief = 0
        env._sighting_queues = [[], []]
        env._update_sensing()

        assert env.can_see_agents[0] is True, "Test setup failed: Agent 0 should have LOS"
        assert env.can_see_agents[1] is False, "Test setup failed: Agent 1 should be occluded"

        if mode in ("none", "intention_only"):
            assert env.pfs[0].is_initialized is True
            assert env.pfs[1].is_initialized is False, f"Leakage! Agent 1 PF initialized in comm_mode={mode}"
            assert env.bytes_transmitted_belief == 0
        else:
            assert env.pfs[0].is_initialized is True
            assert env.pfs[1].is_initialized is True, "Belief sharing failed to update Agent 1 PF"
            assert env.bytes_transmitted_belief == 16


def test_bellman_dag_backup_and_numpy_value_parity():
    """Verify exact Bellman DAG backup Q(u,a) = r_hat + gamma * V_pooled(w) and NumPy==PyTorch value parity."""
    gamma = 0.95
    z = np.ones(128, dtype=np.float32) / np.sqrt(128.0)
    priors = np.full(5, 0.2, dtype=np.float32)

    u1 = DAGBeliefNode(0, 0, (0, 0), np.zeros(2), np.zeros(2), z, priors, discount_factor=gamma, backup_mode="bellman_dag")
    u2 = DAGBeliefNode(1, 0, (0, 0), np.zeros(2), np.zeros(2), z, priors, discount_factor=gamma, backup_mode="bellman_dag")
    w = DAGBeliefNode(2, 1, (1, 0), np.ones(2), np.zeros(2), z, priors, discount_factor=gamma, backup_mode="bellman_dag")

    # Two distinct parent edges (u1, a=0) and (u2, a=1) merge into shared node w
    u1.children[0] = w
    u2.children[1] = w

    # Path 1 enters w with r=2.0, future return at w = 10.0
    w.visits += 1
    w.future_total_value += 10.0
    u1.edge_visits[0] += 1
    u1.edge_imm_reward_sum[0] += 2.0

    # Path 2 enters w with r=-5.0, future return at w = 20.0
    w.visits += 1
    w.future_total_value += 20.0
    u2.edge_visits[1] += 1
    u2.edge_imm_reward_sum[1] += -5.0

    # Pooled V(w) must be (10 + 20) / 2 = 15.0; no prefix reward leakage between u1 and u2!
    assert abs(w.future_value - 15.0) < 1e-9
    assert abs(u1.edge_q_value(0) - (2.0 + gamma * 15.0)) < 1e-9
    assert abs(u2.edge_q_value(1) - (-5.0 + gamma * 15.0)) < 1e-9

    # Verify FastNumpyValueHead matches PyTorch DeepPOMCPNet to < 1e-5 float32 precision
    pol = BeliefGraphDeepPOMCPPolicy(weights_path=WEIGHTS_PATH, num_simulations=5)
    rng = np.random.default_rng(99)
    particles = rng.uniform(0.1, 0.9, size=(200, 4)).astype(np.float32)
    kin = rng.normal(0.0, 0.5, size=(8,)).astype(np.float32)
    grid = (rng.random(121) > 0.8).astype(np.float32)

    _, torch_val = pol.net.predict_priors_and_value(
        torch.FloatTensor(particles).unsqueeze(0),
        torch.FloatTensor(kin).unsqueeze(0),
        torch.FloatTensor(grid).unsqueeze(0),
    )
    p_raw = pol.fast_pointnet.encode_raw(particles)
    g_feat = pol.fast_value_head.encode_grid(grid)
    np_val = pol.fast_value_head.predict_value(p_raw, g_feat, kin)

    assert abs(torch_val - np_val) < 1e-5, f"NumPy vs PyTorch value mismatch: {torch_val} vs {np_val}"


def test_deterministic_cross_process_seeding():
    """Ensure identical (preset, seed) runs produce identical trajectories under different PYTHONHASHSEEDs."""
    snippet = (
        "import sys; sys.path.insert(0, r'" + PROJ_DIR + "');"
        "from deep_pomcp_env import make_mujoco_env, DeceptiveFeintingEvader;"
        "from deep_pomcp_env.baselines.belief_graph_pomcp import BeliefGraphDeepPOMCPPolicy;"
        "env = make_mujoco_env(density_preset='procedural_corridor', evader_policy=DeceptiveFeintingEvader(), max_steps=25);"
        "obs, info = env.reset(seed=4242);"
        "pol = BeliefGraphDeepPOMCPPolicy(weights_path=r'" + WEIGHTS_PATH + "', num_simulations=8, max_depth=4, coordination_mode='belief_plus_intention');"
        "pol.reset(seed=4242);"
        "acts = [];"
        "\nfor _ in range(15):\n"
        "  a = {f'agent_{i}': pol.get_action(obs[f'agent_{i}'], info, i, env.obstacles, env.width, env.height) for i in range(2)}\n"
        "  acts.append((a['agent_0'], a['agent_1']))\n"
        "  obs, _, term, trunc, info = env.step(a)\n"
        "  if term['__all__'] or trunc['__all__']: break\n"
        "print(acts, round(float(info['hunter_positions'][0][0]), 4))"
    )

    env1 = os.environ.copy()
    env1["PYTHONHASHSEED"] = "111"
    env2 = os.environ.copy()
    env2["PYTHONHASHSEED"] = "999999"

    out1 = subprocess.check_output([sys.executable, "-c", snippet], env=env1, text=True).strip()
    out2 = subprocess.check_output([sys.executable, "-c", snippet], env=env2, text=True).strip()
    assert out1 == out2, f"Non-deterministic run across PYTHONHASHSEED:\n{out1}\nvs\n{out2}"


def test_ros2_node_bugfixes_and_intention_bus():
    """Verify ROS 2 Bug 1 (can_see latch), Bug 2 (agent_id=1 indexing), and 24-byte Intention Bus."""
    node = PomcpRos2Node(agent_id=1, weights_path=WEIGHTS_PATH, enable_intention_sharing=True)
    node.pos_px = np.array([220.0, 310.0], dtype=np.float32)
    node.peer_pos_px = np.array([110.0, 140.0], dtype=np.float32)

    # Simulate an active evader detection arriving right before _control_loop
    node.pf.initialize(np.array([500.0, 300.0], dtype=np.float32), np.array([1.0, 0.0], dtype=np.float32), np.random.default_rng(7))
    node.can_see_target = True
    node.last_seen_step = 1

    twist = node._control_loop()
    assert twist is not None
    # Bug 1 check: can_see_now must have been 1.0 in obs_vec[13] and True in last_info, then reset afterward
    assert node.last_obs_vec[13] == 1.0, "ROS 2 Bug 1 regression: can_see cleared before obs_vec read!"
    assert node.last_info["can_see_global"] is True
    assert node.can_see_target is False, "can_see_target should reset at end of tick"

    # Bug 2 check: for agent_id=1, hunter_positions[1] must be self pos_px
    assert np.allclose(node.last_info["hunter_positions"][1], node.pos_px), "ROS 2 Bug 2 regression: agent_id=1 index swap!"
    assert np.allclose(node.last_info["hunter_positions"][0], node.peer_pos_px)

    # 24-byte Intention Bus check (run until agent 1 triggers an MCTS plan)
    for _ in range(15):
        node.can_see_target = True
        node._control_loop()
    assert node.last_intention_msg is not None
    assert len(node.last_intention_msg.data) == 6, "Intention payload must be 6 float32s (24 bytes)"
    assert node.intention_bytes_published >= 24

    # Peer intention deserialization round-trip
    peer_msg = Float32MultiArray(data=[1.5, -0.8, 0.707, 0.707, 12.0, 1.05])
    node._on_peer_intention(peer_msg)
    assert 0 in node.policy.shared_intentions
    rx_wp = node.policy.shared_intentions[0]["waypoint"]
    exp_x, exp_y = node._m_to_px(1.5, -0.8)
    assert abs(float(rx_wp[0]) - exp_x) < 1e-3 and abs(float(rx_wp[1]) - exp_y) < 1e-3


def test_n3_pursuers_and_heldout_evader_procedural():
    """Verify N=3 pursuers, procedural maps, and MinimaxVisibilityEvader run cleanly in MuJoCo."""
    env = make_mujoco_env(
        density_preset="procedural_clutter",
        num_hunters=3,
        evader_policy=MinimaxVisibilityEvader(),
        comm_mode="intention_only",
        max_steps=40
    )
    obs, info = env.reset(seed=555)
    pol = BeliefGraphDeepPOMCPPolicy(
        weights_path=WEIGHTS_PATH, num_simulations=8, max_depth=4,
        enable_dag_merging=True, enable_event_trigger=True,
        enable_counter_deception=True, coordination_mode="intention_only"
    )
    pol.reset(seed=555)

    for _ in range(20):
        actions = {
            f"agent_{i}": pol.get_action(obs[f"agent_{i}"], info, i, env.obstacles, env.width, env.height)
            for i in range(3)
        }
        obs, _, term, trunc, info = env.step(actions)
        if term["__all__"] or trunc["__all__"]:
            break
    assert info["bytes_transmitted_belief"] == 0


def test_option2_rl_evader_and_n3_geocut():
    """Verify RLAdaptiveEvader (seed0) and N=3 multi-sector GeoCut-BS run cleanly without leakage."""
    rl_ev = RLAdaptiveEvader(
        weights_path=os.path.join(PROJ_DIR, "rl_evader_weights", "rl_evader_seed0.pth"),
        deterministic=True
    )
    env = make_mujoco_env(
        density_preset="dense_maze",
        num_hunters=3,
        evader_policy=rl_ev,
        comm_mode="belief_only",
        max_steps=40
    )
    obs, info = env.reset(seed=888)
    pol = GeodesicBeliefGraphPOMCPPolicy(
        weights_path=WEIGHTS_PATH, enable_geodesic_mcts=False
    )
    pol.reset(seed=888)

    for _ in range(20):
        info_redacted = {
            k: v for k, v in info.items()
            if k not in ("evader_ground_truth", "evader_heading")
        }
        actions = {
            f"agent_{i}": pol.get_action(obs[f"agent_{i}"], info_redacted, i, env.obstacles, env.width, env.height)
            for i in range(3)
        }
        obs, _, term, trunc, info = env.step(actions)
        if term["__all__"] or trunc["__all__"]:
            break


if __name__ == "__main__":
    tests = [
        test_zero_ground_truth_leakage,
        test_decentralized_particle_filter_isolation,
        test_bellman_dag_backup_and_numpy_value_parity,
        test_deterministic_cross_process_seeding,
        test_ros2_node_bugfixes_and_intention_bus,
        test_n3_pursuers_and_heldout_evader_procedural,
        test_option2_rl_evader_and_n3_geocut,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\nAll {len(tests)} Option 2 & C audit tests PASSED!")
