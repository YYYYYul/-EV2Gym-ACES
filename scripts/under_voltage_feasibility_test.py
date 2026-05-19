"""Under-Voltage Feasibility Test: can load shift / discharge help?"""
import os, sys, numpy as np, gymnasium as gym

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
os.chdir(project_root)

from ev2gym.models.ev2gym_env import EV2Gym
from agent.state import V2G_grid_state_ModelBasedRL
from agent.reward import Grid_V2G_profitmaxV2
import glob

replay_files = glob.glob("./replay/v2g_grid_150_300_1evals/*.pkl")
if not replay_files: sys.exit(1)

env_kwargs = dict(config_file="./config_files/v2g_grid_150_300.yaml",
                  load_from_replay_path=replay_files[0],
                  state_function=V2G_grid_state_ModelBasedRL,
                  reward_function=Grid_V2G_profitmaxV2)

results = []

# A. Zero action
env = EV2Gym(**env_kwargs); env.reset()
for _ in range(300):
    env.step(np.zeros(150))
v = np.asarray(env.node_voltage).reshape(-1)
results.append(("A. Zero action", np.sum(v<0.95), np.sum(v>1.05), v.min(), v.max()))

# B. Moderate charging (simulate current policy)
env = EV2Gym(**env_kwargs); env.reset()
for _ in range(300):
    a = np.clip(np.random.normal(0.5, 0.2, 150), 0, 1)
    env.step(a)
v = np.asarray(env.node_voltage).reshape(-1)
results.append(("B. Moderate charge", np.sum(v<0.95), np.sum(v>1.05), v.min(), v.max()))

# C. Aggressive charging (high sat)
env = EV2Gym(**env_kwargs); env.reset()
for _ in range(300):
    a = np.clip(np.random.normal(0.7, 0.15, 150), 0, 1)
    env.step(a)
v = np.asarray(env.node_voltage).reshape(-1)
results.append(("C. Aggressive charge", np.sum(v<0.95), np.sum(v>1.05), v.min(), v.max()))

# D. Allow discharge (mild)
env = EV2Gym(**env_kwargs); env.reset()
for _ in range(300):
    a = np.random.normal(0.3, 0.3, 150)  # can be negative
    a = np.clip(a, -0.3, 1.0)
    env.step(a)
v = np.asarray(env.node_voltage).reshape(-1)
results.append(("D. Mild discharge(-0.3)", np.sum(v<0.95), np.sum(v>1.05), v.min(), v.max()))

# E. Strong discharge
env = EV2Gym(**env_kwargs); env.reset()
for _ in range(300):
    a = np.random.normal(0.1, 0.35, 150)
    a = np.clip(a, -0.5, 1.0)
    env.step(a)
v = np.asarray(env.node_voltage).reshape(-1)
results.append(("E. Strong discharge(-0.5)", np.sum(v<0.95), np.sum(v>1.05), v.min(), v.max()))

# F. Charge shift: charge half, discharge half
env = EV2Gym(**env_kwargs); env.reset()
for _ in range(300):
    a = np.zeros(150)
    a[:75] = 0.5   # charge on first 75 ports
    a[75:] = -0.3  # discharge on remaining ports
    a = np.clip(a, -0.5, 1.0)
    env.step(a)
v = np.asarray(env.node_voltage).reshape(-1)
results.append(("F. Shift: 75chg/75dchg", np.sum(v<0.95), np.sum(v>1.05), v.min(), v.max()))

print("\n[UNDER_VOLTAGE_FEASIBILITY_TEST]")
print(f"{'Variant':<30} {'under':<8} {'over':<6} {'v_min':<10} {'v_max':<10}")
print("-" * 65)
for name, under, over, vmin, vmax in results:
    print(f"{name:<30} {under:<8} {over:<6} {vmin:<10.6f} {vmax:<10.6f}")

print("\n[CONCLUSION]")
zero_u = results[0][1]
print(f"Zero action under-voltage: {zero_u}")
print(f"Aggressive charge under-voltage: {results[2][1]}")
print(f"Mild discharge under-voltage: {results[3][1]} ({'IMPROVED' if results[3][1] < zero_u else 'WORSE'})")
print(f"Charge shift under-voltage: {results[5][1]} ({'IMPROVED' if results[5][1] < results[2][1] else 'WORSE'})")
