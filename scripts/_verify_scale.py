"""Verify that reward_satisfaction_scale actually changes Grid_V2G_profitmaxV2 reward."""
import os
import sys

# Ensure project root in path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
from agent.reward import Grid_V2G_profitmaxV2

class MockEnv:
    def __init__(self, scale=1.0):
        self.reward_satisfaction_scale = scale
        self.current_step = 10
        self.timescale = 15
        self.node_voltage = np.ones((10, 300)) * 1.0  # no voltage violations
        self.charging_stations = []
        self.departing_evs = []

        # Create mock EVs
        from types import SimpleNamespace
        for i in range(5):
            ev = SimpleNamespace()
            ev.desired_capacity = 50.0  # kWh
            ev.current_capacity = 45.0  # kWh (undercharged)
            ev.max_ac_charge_power = 22.0  # kW
            ev.time_of_departure = 15
            self.departing_evs.append(ev)

# Test with different scales
for scale in [1.0, 2.0, 5.0]:
    env = MockEnv(scale=scale)
    total_costs = -100.0  # some base cost
    user_satisfaction_list = []

    reward = Grid_V2G_profitmaxV2(env, total_costs, user_satisfaction_list)
    print(f"scale={scale:4.1f} | reward={reward:.4f}")

print()
print("If rewards differ, scale_effective = yes")
print("If rewards are identical, scale_effective = no")
