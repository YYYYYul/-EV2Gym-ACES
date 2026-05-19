"""Sign audit: verify action direction vs voltage direction in env and linear model."""
import os, sys, numpy as np

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import gymnasium as gym
from agent.state import V2G_grid_state_ModelBasedRL
from agent.reward import Grid_V2G_profitmaxV2

# Create env
config_file = "./config_files/v2g_grid_150_300.yaml"
state_fn = V2G_grid_state_ModelBasedRL
reward_fn = Grid_V2G_profitmaxV2

from ev2gym.models.ev2gym_env import EV2Gym
import glob

replay_files = glob.glob("./replay/v2g_grid_150_300_1evals/*.pkl")
if not replay_files:
    print("No replay files found!")
    sys.exit(1)

env = EV2Gym(config_file=config_file, load_from_replay_path=replay_files[0],
             state_function=state_fn, reward_function=reward_fn)
setattr(env, 'reward_satisfaction_scale', 1.0)

state, _ = env.reset()
action_dim = int(np.prod(env.action_space.shape))
nodes = getattr(env, 'grid').net.nb if hasattr(env, 'grid') else 0
print(f"Action dim: {action_dim}, Nodes: {nodes}")

# Step 1: baseline (zero action)
env_baseline = EV2Gym(config_file=config_file, load_from_replay_path=replay_files[0],
                       state_function=state_fn, reward_function=reward_fn)
setattr(env_baseline, 'reward_satisfaction_scale', 1.0)
_, _ = env_baseline.reset()
zero_action = np.zeros(action_dim, dtype=np.float64)
obs_zero, r_zero, _, _, stats_zero = env_baseline.step(zero_action)

v_zero = env_baseline.node_voltage[:, env_baseline.current_step - 1].copy()
v_min_zero = v_zero.min()
v_max_zero = v_zero.max()
v_viol_zero = np.sum(v_zero < 0.95) + np.sum(v_zero > 1.05)

print(f"\n[SIGN_AUDIT] nodes={nodes}, action_dim={action_dim}")
print(f"  Zero action baseline:")
print(f"    v_min={v_min_zero:.6f}, v_max={v_max_zero:.6f}, violations={v_viol_zero}")

# Step 2: test small positive and negative perturbations
epsilon = 0.05
results = []

# Test on specific action dimensions that correspond to charging ports
for action_idx in [0, 10, 25, 50, 75, 100]:
    for sign, label in [(+epsilon, "+eps"), (-epsilon, " -eps")]:
        env_test = EV2Gym(config_file=config_file, load_from_replay_path=replay_files[0],
                           state_function=state_fn, reward_function=reward_fn)
        setattr(env_test, 'reward_satisfaction_scale', 1.0)
        env_test.reset()

        action = np.zeros(action_dim, dtype=np.float64)
        action[action_idx] = sign * epsilon
        _, _, _, _, _ = env_test.step(action)

        v_test = env_test.node_voltage[:, env_test.current_step - 1]
        v_min_test = v_test.min()
        v_max_test = v_test.max()
        v_viol_test = np.sum(v_test < 0.95) + np.sum(v_test > 1.05)

        delta_v_min = v_min_test - v_min_zero
        delta_v_max = v_max_test - v_max_zero
        delta_viol = v_viol_test - v_viol_zero

        # Check: which bus changed most?
        delta_v = v_test - v_zero
        max_abs_bus = np.argmax(np.abs(delta_v))
        max_delta = delta_v[max_abs_bus]

        results.append({
            "idx": action_idx, "sign": label, "epsilon": sign * epsilon,
            "v_min": v_min_test, "v_max": v_max_test, "viol": v_viol_test,
            "d_vmin": delta_v_min, "d_vmax": delta_v_max, "d_viol": delta_viol,
            "max_dv_bus": max_abs_bus, "max_dv": max_delta,
        })

        print(f"  idx={action_idx:3d} {label:5s}: d_vmin={delta_v_min:+.6f} d_vmax={delta_v_max:+.6f} d_viol={delta_viol:+d} max_dv_bus={max_abs_bus} max_dv={max_delta:+.6f}")

# Step 3: Check K matrix sign consistency
# The linear model: V = V0 + K * P_bus
# K[m,n] > 0 means bus_m voltage increases when bus_n injection increases
# Positive action = charging = load = positive P_bus injection
# So if K[m,n] > 0, positive action → higher voltage at bus_m

print(f"\n[SIGN_CONSISTENCY_CHECK]")
print(f"  Action sign convention: positive=charging, negative=discharging")
print(f"  Linear model: V = V0 + K * P_bus")
print(f"  K[m,n] > 0 → P_bus_n increases → V_m increases")
print(f"  Summary: positive action → voltage change depends on K matrix signs")

# Compute standard deviation of delta voltages to see if there's consistent pattern
delta_vmins = [r["d_vmin"] for r in results]
delta_vmaxs = [r["d_vmax"] for r in results]
delta_viols = [r["d_viol"] for r in results]
# Find which direction (positive or negative action) tends to help
pos_dviols = [r["d_viol"] for r in results if r["sign"] == "+eps"]
neg_dviols = [r["d_viol"] for r in results if r["sign"] == " -eps"]
if pos_dviols:
    print(f"\n  Pos action avg d_viol: {np.mean(pos_dviols):+.1f}")
if neg_dviols:
    print(f"  Neg action avg d_viol: {np.mean(neg_dviols):+.1f}")

# Determine which direction reduces voltage violations
avg_pos_dv = np.mean(pos_dviols) if pos_dviols else 0
avg_neg_dv = np.mean(neg_dviols) if neg_dviols else 0
print(f"\n  Best direction to reduce violations: {'DISCHARGE' if avg_neg_dv < avg_pos_dv else 'CHARGE' if avg_pos_dv < avg_neg_dv else 'NEUTRAL'}")

print(f"\n[SIGN_AUDIT_COMPLETE]")
print(f"  delta_action={epsilon}")
print(f"  delta_v_min range: [{min(delta_vmins):+.6f}, {max(delta_vmins):+.6f}]")
print(f"  delta_v_max range: [{min(delta_vmaxs):+.6f}, {max(delta_vmaxs):+.6f}]")
print(f"  delta_viol range: [{min(delta_viols):+d}, {max(delta_viols):+d}]")
