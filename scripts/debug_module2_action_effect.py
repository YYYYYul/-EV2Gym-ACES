"""Unit test: does repair actually change final action?"""
import os, sys, numpy as np
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
os.chdir(project_root)

import torch
import gymnasium as gym
import argparse

def run_test():
    # Build args to create Ray-CBF layer
    args = argparse.Namespace()
    args.enable_ray_cbf = True
    args.enable_qp_guard = False
    args.ray_cbf_vmin = 0.95
    args.ray_cbf_vmax = 1.05
    args.ray_cbf_tau = 0.99
    args.ray_cbf_allow_discharge = False
    args.ray_cbf_battery_capacity = 50.0
    args.ray_cbf_min_battery_capacity = 10.0
    args.ray_cbf_margin = 0.0
    args.ray_cbf_topk_buses = 10
    args.ray_cbf_active_constraint_ratio = 0.5
    args.ray_cbf_repair_clip = 0.2

    # Create env
    from ev2gym.models.ev2gym_env import EV2Gym
    from agent.state import V2G_grid_state_ModelBasedRL
    from agent.reward import Grid_V2G_profitmaxV2
    import glob

    replay_files = glob.glob("./replay/v2g_grid_150_300_1evals/*.pkl")
    if not replay_files:
        print("No replay files!"); return
    env = EV2Gym(config_file="./config_files/v2g_grid_150_300.yaml",
                 load_from_replay_path=replay_files[0],
                 state_function=V2G_grid_state_ModelBasedRL,
                 reward_function=Grid_V2G_profitmaxV2)
    setattr(env, 'reward_satisfaction_scale', 1.0)

    # Set env attributes needed by _build_ray_cbf_layer
    setattr(env, 'charging_stations', env.charging_stations)

    state, _ = env.reset()
    state_tensor = torch.FloatTensor(state).unsqueeze(0)
    a_raw = torch.randn(1, 150) * 0.5  # random actions

    # Import RayCBFSafetyLayer here (after sys.path fix)
    from train_soh import RayCBFSafetyLayer, _build_ray_cbf_layer

    print("=" * 70)
    print("[MODULE2_ACTION_EFFECT_TEST]")
    print("=" * 70)

    # Test different configs
    test_configs = []

    # A. Different repair strength
    for repair_str in [0.0, 0.05, 0.1, 0.25, 0.5]:
        a = argparse.Namespace()
        a.__dict__.update(args.__dict__)
        a.ray_cbf_repair_strength = repair_str
        test_configs.append(("repair_only", repair_str, 0.0, a))

    # B. With different topk
    for topk in [5, 10, 20, 33]:
        a = argparse.Namespace()
        a.__dict__.update(args.__dict__)
        a.ray_cbf_repair_strength = 0.25
        a.ray_cbf_topk_buses = topk
        test_configs.append(("topk_sweep", 0.25, 0.0, a))

    print(f"{'Name':<25} {'repair_s':<10} {'topk':<6} {'raw_norm':<10} {'repair_norm':<12} {'safe_norm':<10} {'delta':<10} {'lambda':<8} {'shield':<8} {'repair%':<8} {'active_bus':<10}")
    print("-" * 130)

    for name, repair_s, mixer_s, aa in test_configs:
        layer = _build_ray_cbf_layer(env, aa)
        if layer is None:
            print("[SKIP] layer None")
            continue
        layer.eval()
        with torch.no_grad():
            safe_a, cert = layer(state_tensor, a_raw)

        rn = cert['raw_action_norm'].item()
        rn_repr = cert.get('repair_action_norm', torch.tensor([0.0])).item()
        sn = cert['safe_action_norm'].item()
        lam = cert['lambda'].item()
        sr = cert.get('ray_shield_activation_rate', torch.tensor([0.0])).item() if 'ray_shield_activation_rate' in cert else 0
        rar = cert.get('repair_active_rate', torch.tensor([0.0])).item()
        abc = cert.get('active_bus_count', torch.tensor([0.0])).item()
        delta = np.linalg.norm(safe_a.numpy() - a_raw.numpy(), axis=1).mean()

        print(f"{name:<25} {repair_s:<10.3f} {aa.ray_cbf_topk_buses:<6} {rn:<10.4f} {rn_repr:<12.6f} {sn:<10.4f} {delta:<10.6f} {lam:<8.4f} {sr:<8.4f} {rar:<8.4f} {abc:<10.1f}")

        # Check: does repair actually change anything?
        if repair_s > 0 and rn_repr < 1e-6:
            print(f"  [FAIL] repair_strength={repair_s} but repair_action_norm=0")
        elif repair_s > 0 and rn_repr > 1e-6 and delta > 1e-6:
            print(f"  [OK] repair_active! delta={delta:.6f}")

    print()
    print("[TEST_COMPLETE]")

if __name__ == "__main__":
    run_test()
