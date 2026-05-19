#!/usr/bin/env bash
# ============================================================
# EV2Gym - Phase 0: Reward Scale Verification Script
# Run this FIRST on the remote server before any sweep.
#
# Purpose: Verify that --reward_satisfaction_scale is actually
# consumed by Grid_V2G_profitmaxV2 reward function.
#
# If NOT consumed, the entire sweep approach is invalid.
# ============================================================
set -euo pipefail

cd /home/dell/EV2Gym_SOH_Cluster_Version/EV2Gym_SOH_Final_Version_20260408_141856

echo "=== [PHASE 0] Reward Scale Verification ==="
echo ""

# Step 1: Check if the agent module exists and is importable
echo "--- Step 1: Check agent module importability ---"
/home/dell/miniconda3/envs/ev2gym/bin/python -c "
import agent.reward
print('[OK] agent.reward imported from:', agent.reward.__file__)
" 2>&1 || {
    echo "[FAIL] Cannot import agent.reward module"
    echo "Need to locate the agent module on this system."
    exit 1
}

echo ""
echo "--- Step 2: Search for reward_satisfaction_scale in agent.reward ---"

/home/dell/miniconda3/envs/ev2gym/bin/python -c "
import inspect
import agent.reward

# Find Grid_V2G_profitmaxV2
if hasattr(agent.reward, 'Grid_V2G_profitmaxV2'):
    cls = agent.reward.Grid_V2G_profitmaxV2
    src = inspect.getsource(cls)
    print('[OK] Grid_V2G_profitmaxV2 class found')

    # Check if it reads reward_satisfaction_scale
    if 'reward_satisfaction_scale' in src:
        print('[OK] Grid_V2G_profitmaxV2 reads reward_satisfaction_scale')
        print()
        print('--- Relevant code snippet ---')
        for i, line in enumerate(src.split('\n')):
            if 'satisfaction' in line.lower() or 'reward_satisfaction' in line.lower():
                print(f'  {i}: {line}')
    else:
        print('[WARN] Grid_V2G_profitmaxV2 does NOT reference reward_satisfaction_scale')
        print('Need to check what satisfaction-related code exists...')
        print()
        print('--- Satisfaction-related code ---')
        for i, line in enumerate(src.split('\n')):
            if 'satisfaction' in line.lower() or 'user_satisfaction' in line.lower():
                print(f'  {i}: {line}')

    print()
    print('--- Full class source (first 200 lines) ---')
    lines = src.split('\n')[:200]
    for i, line in enumerate(lines):
        print(f'{i:4d}: {line}')
else:
    print('[FAIL] Grid_V2G_profitmaxV2 not found in agent.reward')
    print('Available names:', dir(agent.reward))
" 2>&1

echo ""
echo "--- Step 3: Quick runtime test ---"

/home/dell/miniconda3/envs/ev2gym/bin/python -c "
import gymnasium as gym
import sys
sys.path.insert(0, '.')

# Create env with reward_satisfaction_scale = 5.0
env = gym.make('evs-v1')
setattr(env, 'reward_satisfaction_scale', 5.0)

# Create env with reward_satisfaction_scale = 1.0
env2 = gym.make('evs-v1')
setattr(env2, 'reward_satisfaction_scale', 1.0)

# Run one step with zero action and check if reward differs
env.reset()
env2.reset()
action = [0.0] * int(env.action_space.shape[0])
obs, r1, done, _, info = env.step(action)
obs2, r2, done2, _, info2 = env2.step(action)

print(f'Reward with scale=5.0: {r1:.4f}')
print(f'Reward with scale=1.0: {r2:.4f}')
if abs(r1 - r2) > 1e-6:
    print('[OK] reward_satisfaction_scale AFFECTS the reward (diff={:.4f})'.format(abs(r1-r2)))
else:
    print('[WARN] reward_satisfaction_scale does NOT change reward on first step')
    print('This could mean:')
    print('  1. The first step has no satisfaction impact (no EVs departed)')
    print('  2. The parameter is truly ignored')
    print('  3. Need to test after many steps with EV departures')
" 2>&1

echo ""
echo "=== [PHASE 0] Complete ==="
