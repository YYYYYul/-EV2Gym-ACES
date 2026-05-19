import numpy as np


def V2G_grid_full_reward(env, total_costs, user_satisfaction_list, *args):

    reward = total_costs
    
    verbose = False
    
    if verbose:
        print(f'!!! Costs: {total_costs}')
    
    user_costs = 0
    for ev in env.departing_evs:
        if verbose:
            print(f'!!! EV: {ev.current_capacity} | {ev.desired_capacity}')
        user_costs += -(ev.current_capacity - ev.desired_capacity)**2
    
    if verbose:
        print(f'!!! User Satisfaction Penalty: {user_costs}')

    current_step = env.current_step - 1
    v_m = env.node_voltage[:, current_step]

    loss_v = np.minimum(np.zeros_like(v_m), 0.05 - np.abs(1-v_m)).sum()
    return reward + 1000 * loss_v + user_costs


def V2G_grid_simple_reward(env, total_costs, user_satisfaction_list, *args):

    current_step = env.current_step - 1
    v_m = env.node_voltage[:, current_step]

    loss_v = np.minimum(np.zeros_like(v_m), 0.05 - np.abs(1-v_m)).sum()

    return 1000 * loss_v

def V2G_profitmax(env, total_costs, user_satisfaction_list, *args):

    reward = total_costs
    
    # verbose = False
    
    # if verbose:
    #     print(f'!!! Costs: {total_costs}')
    
    user_costs = 0
    for ev in env.departing_evs:
        # if verbose:
        #     print(f'!!! EV: {ev.current_capacity} | {ev.desired_capacity}')
        if ev.desired_capacity > ev.current_capacity:
            # user_costs += -(ev.current_capacity - ev.desired_capacity)**2
            user_costs += -100 * (ev.desired_capacity - ev.current_capacity)        
    
    # if verbose:
    #     print(f'!!! User Satisfaction Penalty: {user_costs}')

    # current_step = env.current_step - 1
    # v_m = env.node_voltage[:, current_step]

    # loss_v = np.minimum(np.zeros_like(v_m), 0.05 - np.abs(1-v_m)).sum()
    return (reward + user_costs)


def V2G_costs_simple(env, total_costs, user_satisfaction_list, *args):

    reward = total_costs
    return reward

def V2G_profitmaxV2(env, total_costs, user_satisfaction_list, *args):

    reward = total_costs
    
    verbose = False
    
    if verbose:
        print("\n=---- Reward Calculation V2G ProfitMax V2 ----=")
        print(f'!!! Costs: {total_costs}')
    
    user_costs = 0
    
    linear = False
    if linear:
        cost_multiplier = 0.1
    else:
        cost_multiplier = 0.05
    
    for cs in env.charging_stations:
        for ev in cs.evs_connected:
            if ev is not None:
                min_steps_to_full = (ev.desired_capacity - ev.current_capacity) / \
                    (ev.max_ac_charge_power/(60/env.timescale))
                
                
                departing_step = ev.time_of_departure - env.current_step
                
                cost = 0
                if min_steps_to_full > departing_step:                    
                    min_capacity_at_time = ev.desired_capacity - ((departing_step+1) * ev.max_ac_charge_power/(60/env.timescale))
                    
                    if linear:
                        cost = cost_multiplier*(min_capacity_at_time - ev.current_capacity)
                    else:
                        cost = cost_multiplier*(min_capacity_at_time - ev.current_capacity)**2
                        
                    user_costs += - cost
                
                if verbose:
                    if min_steps_to_full > departing_step:                    
                        print(f'-!EV: {min_capacity_at_time} | {ev.current_capacity} | {ev.desired_capacity} | {min_steps_to_full:.3f} | {departing_step} | cost {(cost):.3f}') 
                    else:
                        print(f'- EV: {ev.current_capacity} | {ev.desired_capacity} | {min_steps_to_full:.3f} | {departing_step} | cost {(cost):.3f}')
                
    for ev in env.departing_evs:
        if ev.desired_capacity > ev.current_capacity:            
            if verbose:
                print(f'!!! EV: {ev.current_capacity} | {ev.desired_capacity} | costs: {-cost_multiplier*(ev.desired_capacity - ev.current_capacity)**2}')
                
            if linear:
                user_costs += -cost_multiplier * (ev.desired_capacity - ev.current_capacity)
            else:
                user_costs += -cost_multiplier * (ev.desired_capacity - ev.current_capacity)**2
            
    if verbose:
        print(f'!!! User Satisfaction Penalty: {user_costs}')
        print("=-"*25)
    
    return (reward + user_costs)

def Grid_V2G_profitmaxV2(env, total_costs, user_satisfaction_list, *args):

    reward = total_costs

    verbose = False

    if verbose:
        print("\n=---- Reward Calculation V2G ProfitMax V2 ----=")
        print(f'!!! Costs: {total_costs}')

    user_costs = 0

    # Read satisfaction scale from env (set by configure_reward_satisfaction_scale in train_soh.py)
    satisfaction_scale = float(getattr(env, 'reward_satisfaction_scale', 1.0))

    linear = False
    if linear:
        cost_multiplier = 0.1
    else:
        cost_multiplier = 0.05 * satisfaction_scale
    
    for cs in env.charging_stations:
        for ev in cs.evs_connected:
            if ev is not None:
                min_steps_to_full = (ev.desired_capacity - ev.current_capacity) / \
                    (ev.max_ac_charge_power/(60/env.timescale))
                
                
                departing_step = ev.time_of_departure - env.current_step
                
                cost = 0
                if min_steps_to_full > departing_step:                    
                    min_capacity_at_time = ev.desired_capacity - ((departing_step+1) * ev.max_ac_charge_power/(60/env.timescale))
                    
                    if linear:
                        cost = cost_multiplier*(min_capacity_at_time - ev.current_capacity)
                    else:
                        cost = cost_multiplier*(min_capacity_at_time - ev.current_capacity)**2
                        
                    user_costs += - cost
                
                if verbose:
                    if min_steps_to_full > departing_step:                    
                        print(f'-!EV: {min_capacity_at_time} | {ev.current_capacity} | {ev.desired_capacity} | {min_steps_to_full:.3f} | {departing_step} | cost {(cost):.3f}') 
                    else:
                        print(f'- EV: {ev.current_capacity} | {ev.desired_capacity} | {min_steps_to_full:.3f} | {departing_step} | cost {(cost):.3f}')
                
    for ev in env.departing_evs:
        if ev.desired_capacity > ev.current_capacity:            
            if verbose:
                print(f'!!! EV: {ev.current_capacity} | {ev.desired_capacity} | costs: {-cost_multiplier*(ev.desired_capacity - ev.current_capacity)**2}')
                
            if linear:
                user_costs += -cost_multiplier * (ev.desired_capacity - ev.current_capacity)
            else:
                user_costs += -cost_multiplier * (ev.desired_capacity - ev.current_capacity)**2
    
    current_step = env.current_step - 1
    v_m = env.node_voltage[:, current_step]
    loss_v = np.minimum(np.zeros_like(v_m), 0.05 - np.abs(1-v_m)).sum()

    # Read configurable voltage penalty weight (was hardcoded 50,000; now defaults to 5,000)
    voltage_penalty_weight = float(getattr(env, 'voltage_penalty_weight', 5000.0))
    satisfaction_scale = float(getattr(env, 'reward_satisfaction_scale', 1.0))

    # Apply satisfaction scale to user_costs (scale already applied in cost_multiplier,
    # this is an additional amplification factor for stronger satisfaction signal)
    user_costs = user_costs * satisfaction_scale  # amplify by scale (default 1.0, user sets >1 to strengthen)

    # Profit floor: cap profit reward to avoid over-optimizing profit at expense of satisfaction
    profit_floor_enabled = bool(getattr(env, 'enable_profit_floor', False))
    if profit_floor_enabled:
        profit_floor = float(getattr(env, 'profit_floor_value', -2379.43))
        # Average profit per step (approx over 300 steps per episode)
        r_orig = reward + user_costs + voltage_penalty_weight * loss_v
        # If total_costs (profit) already exceeds floor, don't reward further profit
        if total_costs > profit_floor / 300.0:  # per-step profit floor
            # Cap the profit component
            capped_reward = profit_floor / 300.0 + user_costs + voltage_penalty_weight * loss_v
            return capped_reward

    if verbose:
        print(f'!!! User Satisfaction Penalty: {user_costs}')
        print(f'!!! loss_v: {loss_v}')
        print(f'!!! m*loss_v: {voltage_penalty_weight * loss_v}')
        print("=-"*25)

    return reward + user_costs + voltage_penalty_weight * loss_v

def pst_V2G_profitmaxV2(env, total_costs, user_satisfaction_list, *args):

    reward = total_costs
    
    verbose = False
    
    if verbose:
        print("\n=---- Reward Calculation V2G ProfitMax V2 ----=")
        print(f'!!! Costs: {total_costs}')
    
    user_costs = 0
    
    linear = False
    if linear:
        cost_multiplier = 0.1
    else:
        cost_multiplier = 0.05
    
    for cs in env.charging_stations:
        for ev in cs.evs_connected:
            if ev is not None:
                min_steps_to_full = (ev.desired_capacity - ev.current_capacity) / \
                    (ev.max_ac_charge_power/(60/env.timescale))
                
                
                departing_step = ev.time_of_departure - env.current_step
                
                cost = 0
                if min_steps_to_full > departing_step:                    
                    min_capacity_at_time = ev.desired_capacity - ((departing_step+1) * ev.max_ac_charge_power/(60/env.timescale))
                    
                    if linear:
                        cost = cost_multiplier*(min_capacity_at_time - ev.current_capacity)
                    else:
                        cost = cost_multiplier*(min_capacity_at_time - ev.current_capacity)**2
                        
                    user_costs += - cost
                
                if verbose:
                    if min_steps_to_full > departing_step:                    
                        print(f'-!EV: {min_capacity_at_time} | {ev.current_capacity} | {ev.desired_capacity} | {min_steps_to_full:.3f} | {departing_step} | cost {(cost):.3f}') 
                    else:
                        print(f'- EV: {ev.current_capacity} | {ev.desired_capacity} | {min_steps_to_full:.3f} | {departing_step} | cost {(cost):.3f}')
                
    for ev in env.departing_evs:
        if ev.desired_capacity > ev.current_capacity:            
            if verbose:
                print(f'!!! EV: {ev.current_capacity} | {ev.desired_capacity} | costs: {-cost_multiplier*(ev.desired_capacity - ev.current_capacity)**2}')
                
            if linear:
                user_costs += -cost_multiplier * (ev.desired_capacity - ev.current_capacity)
            else:
                user_costs += -cost_multiplier * (ev.desired_capacity - ev.current_capacity)**2
    
    pst_violation = 0
    if env.power_setpoints[env.current_step-1] < env.current_power_usage[env.current_step-1]:
        pst_violation += (env.power_setpoints[env.current_step-1] - env.current_power_usage[env.current_step-1])  
               
        
    return reward + user_costs + 1000 * pst_violation