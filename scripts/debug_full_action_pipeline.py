"""Full action pipeline trace: verify module2 changes reach final env action."""
import os, sys, numpy as np, torch, argparse, gymnasium as gym

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
os.chdir(project_root)

from ev2gym.models.ev2gym_env import EV2Gym
from agent.state import V2G_grid_state_ModelBasedRL
from agent.reward import Grid_V2G_profitmaxV2
from train_soh import (RayCBFSafetyLayer, _build_ray_cbf_layer, prepare_env_action,
                       battery_health_action_shield, apply_safety_residual_blend,
                       _safe_env_attr, configure_reward_satisfaction_scale)
import glob

def build_args(**overrides):
    a = argparse.Namespace()
    a.enable_ray_cbf = True
    a.enable_qp_guard = False
    a.ray_cbf_vmin = 0.95
    a.ray_cbf_vmax = 1.05
    a.ray_cbf_tau = 0.99
    a.ray_cbf_allow_discharge = False
    a.ray_cbf_battery_capacity = 50.0
    a.ray_cbf_min_battery_capacity = 10.0
    a.ray_cbf_margin = 0.0
    a.ray_cbf_topk_buses = 25
    a.ray_cbf_active_constraint_ratio = 0.8
    a.ray_cbf_repair_strength = 0.0
    a.ray_cbf_repair_clip = 0.5
    a.ray_cbf_repair_margin = 0.01
    a.enable_cluster_aggregation = False
    a.enable_battery_health = False
    a.bh_enable_shield = False
    a.bh_reward_lambda = 0.0
    a.enable_safety_residual_blend = False
    a.enable_physical_projection = False
    a.enable_baseline_voltage_gate = False
    for k, v in overrides.items():
        setattr(a, k, v)
    return a

replay_files = glob.glob("./replay/v2g_grid_150_300_1evals/*.pkl")
if not replay_files:
    print("No replay files!"); sys.exit(1)

config_file = "./config_files/v2g_grid_150_300.yaml"

print("=" * 80)
print("[FULL_ACTION_PIPELINE_TRACE]")
print("=" * 80)

test_configs = []

# Vary repair_strength
for rs in [0.0, 0.5, 1.0, 2.0, 5.0]:
    a = build_args(ray_cbf_repair_strength=rs)
    test_configs.append((f"repair_s={rs}", a))

# Vary repair_clip
for rc in [0.2, 0.5, 1.0]:
    a = build_args(ray_cbf_repair_strength=1.0, ray_cbf_repair_clip=rc)
    test_configs.append((f"repair_clip={rc}", a))

# Vary topk
for tk in [20, 25, 33]:
    a = build_args(ray_cbf_repair_strength=1.0, ray_cbf_topk_buses=tk)
    test_configs.append((f"topk={tk}", a))

# Vary margin
for margin in [0.005, 0.01, 0.02]:
    a = build_args(ray_cbf_repair_strength=1.0, ray_cbf_repair_margin=margin)
    test_configs.append((f"margin={margin}", a))

print(f"\n{'Name':<25} {'r_s':<8} {'r_clip':<8} {'topk':<6} {'margin':<8} "
      f"{'r_norm':<10} {'r_act%':<8} {'safe_n':<10} {'final_n':<10} "
      f"{'d_final':<10} {'lambda':<8} {'shield%':<8}")
print("-" * 130)

for name, aa in test_configs:
    # Create fresh env
    env = EV2Gym(config_file=config_file, load_from_replay_path=replay_files[0],
                 state_function=V2G_grid_state_ModelBasedRL, reward_function=Grid_V2G_profitmaxV2)
    setattr(env, 'reward_satisfaction_scale', 1.0)
    state, _ = env.reset()

    # Get policy action (random, to simulate TD3 exploration)
    np.random.seed(42)
    action = np.random.randn(150).astype(np.float32) * 0.5
    action = np.clip(action, -1, 1)

    # Pipeline
    env_action = prepare_env_action(env, action, aa)  # Step 0
    env_action_raw = env_action.copy()

    # Step 1: battery_health_action_shield (M1)
    env_action, _, _, _ = battery_health_action_shield(env, env_action, aa)

    # Step 2: apply_safety_residual_blend → apply_ray_cbf_projection (M2)
    # This calls _build_ray_cbf_layer and applies the safety projection
    env_action_final = apply_safety_residual_blend(env, state, env_action, aa)

    # Check Ray-CBF internals
    layer = _build_ray_cbf_layer(env, aa)
    if layer is not None:
        layer.eval()
        s_tensor = torch.FloatTensor(state).unsqueeze(0)
        a_tensor = torch.FloatTensor(action).unsqueeze(0)
        with torch.no_grad():
            _, cert = layer(s_tensor, a_tensor)
        r_norm = cert.get('repair_action_norm', torch.tensor([0.0])).item()
        r_act = cert.get('repair_active_rate', torch.tensor([0.0])).item()
        lam = cert['lambda'].item()
        shield = cert.get('ray_shield_activation_rate', torch.tensor([0.0])).item()
    else:
        r_norm = 0; r_act = 0; lam = 0; shield = 0

    raw_n = np.linalg.norm(action)
    safe_n = np.linalg.norm(env_action_final)
    d_final = np.linalg.norm(env_action_final - action)

    print(f"{name:<25} {aa.ray_cbf_repair_strength:<8.2f} {aa.ray_cbf_repair_clip:<8.2f} "
          f"{aa.ray_cbf_topk_buses:<6} {aa.ray_cbf_repair_margin:<8.3f} "
          f"{r_norm:<10.6f} {r_act:<8.4f} {safe_n:<10.4f} {safe_n:<10.4f} "
          f"{d_final:<10.6f} {lam:<8.4f} {shield:<8.4f}")

    if aa.ray_cbf_repair_strength > 0 and d_final < 1e-6:
        print(f"  [FAIL] repair active but final_action unchanged from raw!")
    elif aa.ray_cbf_repair_strength > 0 and r_norm > 1e-6:
        print(f"  [OK] repair={r_norm:.6f}, delta_final={d_final:.6f}")

print("\n[PIPELINE_TRACE_COMPLETE]")
