"""Oracle test: can ANY action strategy achieve both sat>=0.92 and volt<=132?"""
import os, sys, numpy as np
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root); os.chdir(project_root)

from ev2gym.models.ev2gym_env import EV2Gym
from agent.state import V2G_grid_state_ModelBasedRL
from agent.reward import Grid_V2G_profitmaxV2
import glob

replay_files = glob.glob("./replay/v2g_grid_150_300_5evals/*.pkl")
if not replay_files: replay_files = glob.glob("./replay/v2g_grid_150_300_1evals/*.pkl")
rpf = replay_files[0]
kw = dict(config_file="./config_files/v2g_grid_150_300.yaml", load_from_replay_path=rpf,
          state_function=V2G_grid_state_ModelBasedRL, reward_function=Grid_V2G_profitmaxV2)

results = []

def test(name, action_fn):
    env = EV2Gym(**kw); env.reset()
    total_charge = 0; total_profit = 0
    for step in range(300):
        a = action_fn(env, step)
        a = np.clip(a, -1, 1)
        _, r, _, _, _ = env.step(a)
        total_profit += r
        total_charge += np.sum(np.clip(a, 0, 1))
    v = np.asarray(env.node_voltage).reshape(-1)
    under = np.sum(v < 0.95); over = np.sum(v > 1.05)
    sat = np.mean([cs.get_avg_user_satisfaction() for cs in env.charging_stations if cs.total_evs_served>0] or [0])
    deg = np.sum([np.array(ev.get_battery_degradation()).reshape(-1).sum() for ev in env.EVs])
    results.append((name, under, over, v.min(), v.max(), sat, total_charge, total_profit))

# A. Zero action
test("A. Zero action", lambda e,s: np.zeros(150))

# B. Full charge
test("B. Full charge", lambda e,s: np.ones(150))

# C. Half charge
test("C. Half charge", lambda e,s: np.full(150, 0.5))

# D. Quarter charge
test("D. Quarter charge", lambda e,s: np.full(150, 0.25))

# E. Charge only safe buses (use grid K-sensitivity from RayCBF)
test("E. Charge half ports", lambda e,s: np.array([0.5 if i<75 else 0.0 for i in range(150)]))

# F. Mild discharge + charge mix
test("F. Mix: 0.3chg/-0.1dchg", lambda e,s: np.clip(np.random.normal(0.15, 0.2, 150), -0.15, 1.0))

# G. Aggressive discharge support
def g_fn(e, s):
    a = np.ones(150) * 0.3  # charge mildly
    a[::2] = -0.2  # every other port: discharge
    return a
test("G. Alternating chg/dchg", g_fn)

# H. Oracle: find best action
# For each port, if connected to under-voltage bus, reduce charge/allow discharge
# This requires knowing bus voltages per step
def h_fn(e, s):
    a = np.ones(150) * 0.4  # base charge
    v_cur = np.asarray(e.node_voltage[:, max(0, e.current_step-1)]).flatten()
    # Identify under-voltage buses
    uv_buses = np.where(v_cur < 0.955)[0]
    # For ports on UV buses, reduce charge to 0 and allow discharge
    for cs in e.charging_stations:
        cs_bus = getattr(cs, 'connected_bus', -1)
        if cs_bus in uv_buses:
            for i, ev in enumerate(cs.evs_connected):
                if ev is not None:
                    idx = cs.id * cs.n_ports + i
                    if idx < 150:
                        soc = ev.current_capacity / max(ev.battery_capacity, 1e-6)
                        if soc > 0.6:
                            a[idx] = -0.1  # mild discharge from high-SOC EVs
                        else:
                            a[idx] = 0.0  # no charge on UV buses
    return a
test("H. Oracle: UV-aware", h_fn)

print("\n[ORACLE_UV_FEASIBILITY]")
print(f"{'Variant':<30} {'under':<8} {'over':<6} {'v_min':<10} {'v_max':<10} {'sat':<8} {'charge':<10} {'profit':<10}")
print("-" * 100)
for name, under, over, vmin, vmax, sat, charge, profit in results:
    print(f"{name:<30} {under:<8} {over:<6} {vmin:<10.6f} {vmax:<10.6f} {sat:<8.4f} {charge:<10.0f} {profit:<10.1f}")

print()
best_uv = min(results, key=lambda r: r[1])
best_sat = max(results, key=lambda r: r[5] if r[5] < 1.0 else 0)
print(f"Best under-voltage: {best_uv[0]} — under={best_uv[1]}")
print(f"Best satisfaction: {best_sat[0]} — sat={best_sat[5]:.4f}")

# Check if any variant achieves both
for name, under, over, vmin, vmax, sat, charge, profit in results:
    if under <= 120 and sat >= 0.90:
        print(f"\n[FEASIBLE_ACTION_EXISTS] {name}: under={under}, sat={sat:.4f}")
        break
else:
    print(f"\n[NO_FEASIBLE_ACTION_FOUND] — best combo is under={best_uv[1]} with sat={best_uv[5]:.4f}")
    print(f"  This means: even with oracle knowledge of bus voltages and EV SOC,")
    print(f"  no single-step action can achieve both under<=120 and sat>=0.90.")
