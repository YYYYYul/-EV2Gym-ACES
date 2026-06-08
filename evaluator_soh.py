# This script reads the replay files and evaluates the performance.

import gymnasium as gym
# from state_action_eda import AnalysisReplayBuffer
from ev2gym.visuals.evaluator_plot import plot_comparable_EV_SoC_single, plot_prices
from ev2gym.visuals.evaluator_plot import plot_total_power_V2G, plot_actual_power_vs_setpoint
from ev2gym.visuals.evaluator_plot import plot_total_power, plot_comparable_EV_SoC, plot_grid_metrics
from ev2gym.baselines.gurobi_models.profit_max import V2GProfitMaxOracleGB
from ev2gym.baselines.gurobi_models.tracking_error import PowerTrackingErrorrMin

from algorithms.SAC.sac import SAC
from algorithms.SAC.pi_SAC import PI_SAC
# from algorithms.ppo import PPO
from algorithms.TD3 import TD3
from algorithms.pi_TD3 import PI_TD3
from algorithms.pi_DDPG import PI_DDPG
from algorithms.pi_ppo import PhysicsInformedPPO
from algorithms.shac import SHAC
from algorithms.shac_onpolicy import SHAC_OnPolicy
from algorithms.reinforce import Reinforce
from algorithms.sapo import SAPO
from algorithms.sapo_onpolicy import SAPO_OnPolicy

# from sb3_contrib import TQC, TRPO, ARS, RecurrentPPO
from stable_baselines3 import PPO
# from stable_baselines3 import TD3 as TD3_SB3
from ev2gym.baselines.mpc.V2GProfitMax import V2GProfitMaxOracle, V2GProfitMaxLoadsOracle
from ev2gym.baselines.mpc.eMPC_v2 import eMPC_V2G_v2
from ev2gym.baselines.mpc.eMPC import eMPC_V2G, eMPC_G2V
from ev2gym.baselines.mpc.ocmf_mpc import OCMF_V2G, OCMF_G2V
from ev2gym.baselines.heuristics import RandomAgent, DoNothing, ChargeAsFastAsPossible
from ev2gym.baselines.gurobi_models.v2g_grid_old import V2GProfitMax_Grid_OracleGB

from agent.state import V2G_grid_state_ModelBasedRL
from agent.reward import Grid_V2G_profitmaxV2

from ev2gym.models.ev2gym_env import EV2Gym
import yaml
import os
import pickle
import argparse
from copy import deepcopy
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import datetime
import time
import random
import gzip

import warnings

# Suppress all UserWarnings
warnings.filterwarnings("ignore", category=UserWarning)

# Configure pandas display options to avoid truncation
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None) 
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)
pd.set_option('display.expand_frame_repr', False)

# Configure numpy print options to show full arrays
np.set_printoptions(threshold=np.inf, linewidth=np.inf)

# set seeds
seed = 91
np.random.seed(seed)
torch.manual_seed(seed)
random.seed(seed)


class ClusterAggregationWrapper(gym.Wrapper):
    """
    Optional low-coupling wrapper:
    - policy sees cluster-level observations/actions
    - environment still executes port-level actions
    """

    def __init__(self, env, args):
        super().__init__(env)
        self.cluster_count = int(args.cluster_count)
        self.location_bins = int(args.cluster_location_bins)
        self.urgency_bins = int(args.cluster_urgency_bins)
        self.gap_weight = float(args.cluster_gap_weight)
        self.urgency_weight = float(args.cluster_urgency_weight)
        self.progress_weight = float(args.cluster_progress_weight)
        self.cluster_obs_dim = int(args.cluster_obs_dim)

        self._port_dim = int(np.prod(self.env.action_space.shape))
        self._last_cluster_action = np.zeros(self.cluster_count, dtype=np.float32)

        self.action_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.cluster_count,),
            dtype=np.float32,
        )
        self.observation_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.cluster_count * self.cluster_obs_dim + 3,),
            dtype=np.float32,
        )

    def _safe_env_attr(self, name, default=None):
        try:
            return self.get_wrapper_attr(name)
        except Exception:
            return getattr(self, name, default)

    def _iter_active_ports(self):
        """Yield per-port metadata for currently connected EVs."""
        charging_stations = self._safe_env_attr('charging_stations', [])
        current_step = int(self._safe_env_attr('current_step', 0))
        records = []
        port_idx = 0

        for cs in charging_stations:
            cs_id = int(getattr(cs, 'id', 0))
            evs_connected = getattr(cs, 'evs_connected', [])
            for ev in evs_connected:
                rec = {
                    'port_idx': port_idx,
                    'cs_id': cs_id,
                    'ev': ev,
                    'current_step': current_step,
                }
                records.append(rec)
                port_idx += 1

        return records

    def _location_bin(self, cs_id, n_cs):
        if n_cs <= 0:
            return 0
        frac = float(cs_id) / max(1.0, float(n_cs))
        return min(self.location_bins - 1, max(0, int(frac * self.location_bins)))

    def _urgency_gap_features(self, ev, current_step):
        if ev is None:
            return 0.0, 0.0, 0.0

        battery_capacity = max(float(ev.battery_capacity), 1e-6)
        energy_gap = max(0.0, float(ev.desired_capacity) - float(ev.current_capacity))
        gap_norm = min(1.0, energy_gap / battery_capacity)

        rem_steps = max(0.0, float(ev.time_of_departure) - float(current_step))
        urgency = 1.0 / (1.0 + rem_steps)
        soc = float(ev.current_capacity) / battery_capacity
        return gap_norm, urgency, soc

    def _cluster_id(self, cs_id, ev, current_step, n_cs):
        loc_bin = self._location_bin(cs_id, n_cs)
        gap_norm, urgency, _ = self._urgency_gap_features(ev, current_step)
        urgency_score = self.progress_weight * urgency + (1.0 - self.progress_weight) * gap_norm
        urgency_bin = min(self.urgency_bins - 1, max(0, int(urgency_score * self.urgency_bins)))
        cluster_id = loc_bin * self.urgency_bins + urgency_bin
        return int(cluster_id % self.cluster_count), gap_norm, urgency

    def _build_cluster_obs(self):
        records = self._iter_active_ports()
        current_step = int(self._safe_env_attr('current_step', 0))
        simulation_length = max(1, int(self._safe_env_attr('simulation_length', 1)))
        n_cs = max(1, int(self._safe_env_attr('cs', 1)))

        counts = np.zeros(self.cluster_count, dtype=np.float32)
        gap_sum = np.zeros(self.cluster_count, dtype=np.float32)
        urg_sum = np.zeros(self.cluster_count, dtype=np.float32)
        soc_sum = np.zeros(self.cluster_count, dtype=np.float32)

        for rec in records:
            ev = rec['ev']
            if ev is None:
                continue
            cluster_id, gap_norm, urgency = self._cluster_id(
                rec['cs_id'], ev, rec['current_step'], n_cs
            )
            _, _, soc = self._urgency_gap_features(ev, rec['current_step'])
            counts[cluster_id] += 1.0
            gap_sum[cluster_id] += float(gap_norm)
            urg_sum[cluster_id] += float(urgency)
            soc_sum[cluster_id] += float(soc)

        total_ports = max(1.0, float(self._port_dim))
        obs = []
        for c in range(self.cluster_count):
            cnt = counts[c]
            if cnt > 0:
                gap_mean = gap_sum[c] / cnt
                urg_mean = urg_sum[c] / cnt
                soc_mean = soc_sum[c] / cnt
            else:
                gap_mean = 0.0
                urg_mean = 0.0
                soc_mean = 0.0

            if self.cluster_obs_dim == 4:
                obs.extend([
                    cnt / total_ports,
                    gap_mean,
                    urg_mean,
                    soc_mean,
                ])
            else:
                obs.extend([
                    cnt / total_ports,
                    gap_mean,
                    urg_mean,
                    soc_mean,
                    float(self._last_cluster_action[c]),
                ])

        step_progress = float(current_step) / float(simulation_length)
        price_signal = 0.0
        load_signal = 0.0

        try:
            cp = self._safe_env_attr('charge_prices', None)
            if cp is not None:
                t_idx = max(0, min(current_step, cp.shape[1] - 1))
                price_signal = float(np.mean(cp[:, t_idx]))
        except Exception:
            price_signal = 0.0

        try:
            p_usage = self._safe_env_attr('current_power_usage', None)
            if p_usage is not None and len(p_usage) > 0:
                p_idx = max(0, min(current_step - 1, len(p_usage) - 1))
                load_signal = float(p_usage[p_idx])
        except Exception:
            load_signal = 0.0

        obs.extend([
            step_progress,
            float(np.tanh(price_signal)),
            float(np.tanh(load_signal / 1000.0)),
        ])
        return np.asarray(obs, dtype=np.float32)

    def to_env_action(self, cluster_action):
        cluster_action = np.asarray(cluster_action, dtype=np.float32).reshape(-1)
        if cluster_action.size != self.cluster_count:
            raise ValueError(
                f"Cluster action size mismatch: got {cluster_action.size}, expected {self.cluster_count}"
            )

        records = self._iter_active_ports()
        n_cs = max(1, int(self._safe_env_attr('cs', 1)))
        current_step = int(self._safe_env_attr('current_step', 0))

        mapped = np.zeros(self._port_dim, dtype=np.float32)
        cluster_members = {c: [] for c in range(self.cluster_count)}

        for rec in records:
            ev = rec['ev']
            if ev is None:
                continue
            c_id, gap_norm, urgency = self._cluster_id(rec['cs_id'], ev, current_step, n_cs)
            cluster_members[c_id].append((rec['port_idx'], gap_norm, urgency))

        eps = 1e-8
        for c_id, members in cluster_members.items():
            if not members:
                continue
            a_c = float(np.clip(cluster_action[c_id], -1.0, 1.0))
            gaps = np.asarray([m[1] for m in members], dtype=np.float32)
            urgs = np.asarray([m[2] for m in members], dtype=np.float32)

            if np.sum(gaps) <= eps:
                g_norm = np.full_like(gaps, 1.0 / len(gaps))
            else:
                g_norm = gaps / (np.sum(gaps) + eps)

            if np.sum(urgs) <= eps:
                u_norm = np.full_like(urgs, 1.0 / len(urgs))
            else:
                u_norm = urgs / (np.sum(urgs) + eps)

            weights = self.gap_weight * g_norm + self.urgency_weight * u_norm
            weights = weights / (np.sum(weights) + eps)

            scale = float(len(members))
            for i, (port_idx, _, _) in enumerate(members):
                mapped[port_idx] = np.clip(a_c * weights[i] * scale, -1.0, 1.0)

        self._last_cluster_action = cluster_action.astype(np.float32)
        return mapped

    def step_with_env_action(self, env_action):
        obs, reward, done, truncated, info = self.env.step(env_action)
        return self._build_cluster_obs(), reward, done, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_cluster_action = np.zeros(self.cluster_count, dtype=np.float32)
        return self._build_cluster_obs(), info

    def step(self, action):
        env_action = self.to_env_action(action)
        return self.step_with_env_action(env_action)


def maybe_wrap_cluster_env(env, args):
    if not getattr(args, 'enable_cluster_aggregation', False):
        return env
    return ClusterAggregationWrapper(env, args)


def prepare_env_action(env, action, args):
    if getattr(args, 'enable_cluster_aggregation', False) and hasattr(env, 'to_env_action'):
        return env.to_env_action(action)
    return action


def step_with_prepared_action(env, env_action, args):
    if getattr(args, 'enable_cluster_aggregation', False) and hasattr(env, 'step_with_env_action'):
        return env.step_with_env_action(env_action)
    return env.step(env_action)


def get_base_env(env):
    try:
        return env.unwrapped
    except Exception:
        return env


def parse_eval_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--enable_cluster_aggregation', action='store_true', default=False,
                        help='Enable cluster-level aggregation wrapper during evaluation.')
    parser.add_argument('--cluster_count', type=int, default=12,
                        help='Number of clusters for aggregated action control.')
    parser.add_argument('--cluster_location_bins', type=int, default=4,
                        help='Location bins for hybrid grouping (location x urgency).')
    parser.add_argument('--cluster_urgency_bins', type=int, default=3,
                        help='Urgency bins for hybrid grouping (location x urgency).')
    parser.add_argument('--cluster_gap_weight', type=float, default=0.7,
                        help='Intra-cluster allocation weight for SOC gap term.')
    parser.add_argument('--cluster_urgency_weight', type=float, default=0.3,
                        help='Intra-cluster allocation weight for departure urgency term.')
    parser.add_argument('--cluster_progress_weight', type=float, default=0.5,
                        help='Weight to mix urgency and gap when deciding urgency bin.')
    parser.add_argument('--cluster_obs_dim', type=int, default=5, choices=[4, 5],
                        help='Per-cluster observation feature dimension (4 without last action, 5 with last action).')
    parser.add_argument('--n_test_cycles', type=int, default=25,
                        help='Number of evaluation episodes per algorithm.')
    parser.add_argument('--config', type=str, default='v2g_grid_150_300.yaml',
                        help='Config filename under ./config_files/ used for evaluation.')
    parser.add_argument('--load_model', action='append', default=None,
                        help='Model folder name to evaluate (repeatable or comma-separated).')

    parser.set_defaults(enable_battery_health=False, bh_enable_shield=False)
    parser.add_argument('--enable_battery_health', dest='enable_battery_health', action='store_true',
                        help='Enable battery-health-aware evaluation shaping.')
    parser.add_argument('--disable_battery_health', dest='enable_battery_health', action='store_false',
                        help='Disable battery-health-aware evaluation shaping.')
    parser.add_argument('--bh_enable_shield', dest='bh_enable_shield', action='store_true',
                        help='Enable BH discharge shield during evaluation.')
    parser.add_argument('--no_bh_enable_shield', dest='bh_enable_shield', action='store_false',
                        help='Disable BH discharge shield during evaluation.')
    parser.add_argument('--bh_reward_lambda', type=float, default=0.0,
                        help='Reward penalty weight for BH cost during evaluation.')
    parser.add_argument('--bh_deg_cost_per_kwh', type=float, default=0.0,
                        help='Estimated degradation cost in EUR/kWh used by BH shield.')
    parser.add_argument('--bh_soc_floor', type=float, default=0.20,
                        help='SoC floor for BH risk multiplier.')
    parser.add_argument('--bh_soc_risk_coeff', type=float, default=1.0,
                        help='SoC risk coefficient for BH shield.')
    parser.add_argument('--bh_departure_guard_steps', type=int, default=2,
                        help='Departure guard window (steps) for BH shield.')
    parser.add_argument('--bh_departure_risk_coeff', type=float, default=1.0,
                        help='Departure risk coefficient for BH shield.')
    parser.add_argument('--bh_profit_margin', type=float, default=0.0,
                        help='Profit margin threshold for BH shield.')
    # M2: UV rescue at evaluation time
    parser.add_argument('--enable_uv_rescue', action='store_true', default=False,
                        help='Enable under-voltage rescue at evaluation time (M2).')
    parser.add_argument('--uv_rescue_strength', type=float, default=1.0,
                        help='UV rescue charge reduction strength.')
    parser.add_argument('--uv_rescue_clip', type=float, default=0.3,
                        help='Max discharge allowed for UV rescue per port.')
    parser.add_argument('--uv_rescue_topk', type=int, default=None,
                        help='Top-k buses for UV rescue. None=all buses.')

    parser.add_argument('--deg_throughput_lambda', type=float, default=0.0,
                        help='Per-step throughput degradation penalty weight.')
    parser.add_argument('--deg_terminal_lambda', type=float, default=0.0,
                        help='Terminal degradation penalty weight.')
    parser.add_argument('--deg_use', type=str, default='total', choices=['total', 'cycling', 'calendar'],
                        help='Which degradation metric to penalize at episode end.')
    parser.add_argument('--battery_kwh', type=float, default=60.0,
                        help='Battery size (kWh) used for degradation monetization.')
    parser.add_argument('--battery_eur_per_kwh', type=float, default=0.0,
                        help='Battery replacement cost (EUR/kWh) for terminal degradation monetization.')
    return parser.parse_args()


def safe_device_check():
    """
    Safely determine the device to use, ensuring CUDA is actually available and working
    """
    try:
        if torch.cuda.is_available():
            # Test if we can actually create a tensor on CUDA
            test_tensor = torch.tensor([1.0]).cuda()
            device = "cuda"
            print(f"CUDA is available and working. Using device: {device}")
            return device
        else:
            device = "cpu"
            print(f"CUDA not available. Using device: {device}")
            return device
    except (RuntimeError, AssertionError) as e:
        device = "cpu"
        print(f"CUDA detection failed ({e}). Falling back to CPU. Using device: {device}")
        return device

def safe_load_yaml_with_device(file_path, device):
    """
    Safely load YAML file with PyTorch objects, mapping them to the correct device
    """
    import io
    
    # Custom constructor for PyTorch tensors
    def torch_constructor(loader, node):
        # Get the tensor data
        data = loader.construct_python_object(node)
        # If it's a tensor, map it to the correct device
        if hasattr(data, 'to'):
            return data.to(device)
        return data
    
    # Temporarily set device mapping for torch.load
    original_load = torch.load
    
    def custom_torch_load(*args, **kwargs):
        kwargs['map_location'] = device
        return original_load(*args, **kwargs)
    
    # Monkey patch torch.load
    torch.load = custom_torch_load
    
    try:
        with open(file_path, 'r') as file:
            data = yaml.load(file, Loader=yaml.UnsafeLoader)
        return data
    finally:
        # Restore original torch.load
        torch.load = original_load


def battery_health_action_shield(env, action, cfg):
    """
    Rule-based shield used during evaluation:
    block per-EV discharge when estimated battery-health cost exceeds expected revenue.
    """
    if not bool(cfg.get('enable_battery_health', False)):
        return action, 0.0, 0, 0

    def _safe_env_attr(name, default=None):
        try:
            return env.get_wrapper_attr(name)
        except Exception:
            return getattr(env, name, default)

    try:
        config = _safe_env_attr('config', {})
        v2g_enabled = bool(config.get('v2g_enabled', True)) if isinstance(config, dict) else True
    except Exception:
        v2g_enabled = True

    if not v2g_enabled:
        return action, 0.0, 0, 0

    original = np.array(action, dtype=np.float64, copy=True)
    if original.ndim == 0:
        return action, 0.0, 0, 0

    flat = original.reshape(-1)
    step_health_cost = 0.0
    blocked_discharge = 0
    discharge_candidates = 0

    port_counter = 0
    current_step = int(_safe_env_attr('current_step', 0))
    simulation_length = int(_safe_env_attr('simulation_length', 1))
    timescale_h = float(_safe_env_attr('timescale', 60.0)) / 60.0
    charging_stations = _safe_env_attr('charging_stations', [])
    discharge_prices = _safe_env_attr('discharge_prices', None)
    step_idx = max(0, min(current_step, simulation_length - 1))

    for cs in charging_stations:
        cs_voltage_ll = float(cs.voltage)
        cs_phases = max(1.0, float(cs.phases))
        cs_voltage = cs_voltage_ll * np.sqrt(cs_phases)

        for ev in cs.evs_connected:
            idx = port_counter
            port_counter += 1

            if idx >= flat.shape[0]:
                break

            if ev is None:
                continue

            a = float(flat[idx])
            if a >= 0.0:
                continue

            discharge_candidates += 1

            amps = a * abs(float(cs.max_discharge_current))
            if amps > float(cs.min_discharge_current) - 0.01:
                amps = float(cs.min_discharge_current)

            power_kw = amps * cs_voltage / 1000.0
            if power_kw < float(ev.max_discharge_power):
                power_kw = float(ev.max_discharge_power)

            if power_kw >= -1e-9:
                continue

            if isinstance(ev.discharge_efficiency, dict):
                eff = ev.discharge_efficiency.get(np.abs(np.round(amps)), 100) / 100.0
            else:
                eff = float(ev.discharge_efficiency)
            eff = max(eff, 1e-6)

            expected_discharge_kwh = abs(power_kw) * eff * timescale_h
            if expected_discharge_kwh <= 0.0:
                continue

            discharge_price = float(discharge_prices[cs.id, step_idx])
            expected_revenue = expected_discharge_kwh * discharge_price

            soc = float(ev.current_capacity) / max(float(ev.battery_capacity), 1e-6)
            soc_risk = max(0.0, (float(cfg.get('bh_soc_floor', 0.2)) - soc) /
                           max(float(cfg.get('bh_soc_floor', 0.2)), 1e-6))

            remaining_steps = max(int(ev.time_of_departure) - current_step, 0)
            energy_gap = max(0.0, float(ev.desired_capacity) - float(ev.current_capacity))
            dep_risk = 1.0 if (remaining_steps <= int(cfg.get('bh_departure_guard_steps', 2)) and energy_gap > 0.0) else 0.0

            deg_multiplier = (
                1.0
                + float(cfg.get('bh_soc_risk_coeff', 1.0)) * soc_risk
                + float(cfg.get('bh_departure_risk_coeff', 1.0)) * dep_risk
            )

            health_cost = expected_discharge_kwh * float(cfg.get('bh_deg_cost_per_kwh', 0.1)) * deg_multiplier

            if bool(cfg.get('bh_enable_shield', False)) and \
               health_cost > expected_revenue * (1.0 + float(cfg.get('bh_profit_margin', 0.0))):
                flat[idx] = 0.0
                blocked_discharge += 1
                continue

            step_health_cost += health_cost

    return flat.reshape(original.shape), step_health_cost, blocked_discharge, discharge_candidates


def uv_rescue_eval(env, action, uv_cfg):
    """
    Lightweight under-voltage rescue for evaluation.
    On buses with under-voltage: reduce charging, allow moderate discharge.
    """
    if not uv_cfg.get('enable_uv_rescue', False):
        return action

    try:
        return _uv_rescue_impl(env, action, uv_cfg)
    except Exception:
        return action


def _uv_rescue_impl(env, action, uv_cfg):
    vmin = 0.95
    rescue_strength = uv_cfg.get('uv_rescue_strength', 1.0)
    rescue_clip = uv_cfg.get('uv_rescue_clip', 0.3)

    original = np.array(action, dtype=np.float64, copy=True)
    if original.ndim == 0:
        return action
    flat = original.reshape(-1)

    # Access current bus voltages: env.node_voltage shape (n_bus, n_steps)
    try:
        nv = np.asarray(getattr(env, 'node_voltage', None))
        if nv is None or nv.ndim != 2:
            return action
        cur_step = int(getattr(env, 'current_step', nv.shape[1] - 1))
        cur_step = min(cur_step, nv.shape[1] - 1)
        vm_pu = nv[:, cur_step]  # 1-D array, one per bus
    except Exception:
        return action

    # Top-k active bus selection
    topk = uv_cfg.get('uv_rescue_topk', None)
    active_buses = set(range(len(vm_pu)))
    if topk is not None and topk > 0 and topk < len(vm_pu):
        scores = vm_pu - vmin
        worst_k = np.argsort(scores)[:topk]
        active_buses = set(int(b) for b in worst_k if scores[b] < 0)

    # Access charging stations
    cs_list = getattr(env, 'charging_stations', None)
    if cs_list is None or len(cs_list) == 0:
        return action

    port_idx = 0
    for cs in cs_list:
        try:
            bus_idx = int(getattr(cs, 'connected_bus', -1))
        except Exception:
            bus_idx = -1

        if bus_idx < 0 or bus_idx >= len(vm_pu):
            ev_list = getattr(cs, 'evs_connected', [])
            port_idx += len(ev_list) if ev_list else 0
            continue

        v_bus = float(vm_pu[bus_idx])
        is_uv = v_bus < vmin and bus_idx in active_buses

        ev_list = getattr(cs, 'evs_connected', [])
        for ev in ev_list:
            if port_idx >= len(flat):
                break
            if ev is None:
                port_idx += 1
                continue

            if is_uv:
                a = float(flat[port_idx])
                if a > 0:  # charging → reduce
                    flat[port_idx] = max(0.0, a * (1.0 - rescue_strength))
                elif a < 0:  # discharging → preserve or boost for voltage support
                    soc = float(getattr(ev, 'current_capacity', 0.5))
                    if soc > 0.30:
                        # min(a, -clip): keeps strong discharge, boosts weak discharge to at least -clip
                        flat[port_idx] = min(a, float(-rescue_clip))

            port_idx += 1

    return flat.reshape(original.shape)


def apply_degradation_reward_shaping(env, reward, done, stats, cfg):
    """
    Evaluation-time reward shaping for battery degradation, mirroring train.py behavior.
    """
    shaped_reward = reward

    if float(cfg.get('deg_throughput_lambda', 0.0)) != 0.0:
        try:
            step_idx = env.get_wrapper_attr('current_step') - 1
            timescale_min = float(env.get_wrapper_attr('timescale'))
            p_kw = float(env.get_wrapper_attr('current_power_usage')[step_idx])
            throughput_kwh = abs(p_kw) * (timescale_min / 60.0)
            shaped_reward -= float(cfg.get('deg_throughput_lambda', 0.0)) * throughput_kwh
        except Exception:
            pass

    if done and float(cfg.get('deg_terminal_lambda', 0.0)) != 0.0 and isinstance(stats, dict):
        deg_use = cfg.get('deg_use', 'total')
        key = {
            'total': 'battery_degradation',
            'cycling': 'battery_degradation_cycling',
            'calendar': 'battery_degradation_calendar',
        }.get(deg_use, 'battery_degradation')

        if key in stats:
            deg_pct_points = float(stats.get(key, 0.0))
            battery_eur_per_kwh = float(cfg.get('battery_eur_per_kwh', 0.0))
            if battery_eur_per_kwh > 0.0:
                battery_cost_eur = float(cfg.get('battery_kwh', 60.0)) * battery_eur_per_kwh
                eur_per_pct_point = battery_cost_eur / 100.0
                shaped_reward -= float(cfg.get('deg_terminal_lambda', 0.0)) * eur_per_pct_point * deg_pct_points
            else:
                shaped_reward -= float(cfg.get('deg_terminal_lambda', 0.0)) * deg_pct_points

    return shaped_reward

def evaluator(args):
    # More robust device detection
    device = safe_device_check()

    ############# Simulation Parameters #################
    n_test_cycles = int(args.n_test_cycles)
    SAVE_REPLAY_BUFFER = False
    SAVE_EV_PROFILES = False
    SAVE_VOLTAGE_MINIMUM = False

    # Battery-health evaluation settings (aligned with train.py defaults/meaning)
    bh_cfg = {
        'enable_battery_health': bool(args.enable_battery_health),
        'bh_enable_shield': bool(args.bh_enable_shield),
        'bh_reward_lambda': float(args.bh_reward_lambda),
        'bh_deg_cost_per_kwh': float(args.bh_deg_cost_per_kwh),
        'bh_soc_floor': float(args.bh_soc_floor),
        'bh_soc_risk_coeff': float(args.bh_soc_risk_coeff),
        'bh_departure_guard_steps': int(args.bh_departure_guard_steps),
        'bh_departure_risk_coeff': float(args.bh_departure_risk_coeff),
        'bh_profit_margin': float(args.bh_profit_margin),
        'deg_throughput_lambda': float(args.deg_throughput_lambda),
        'deg_terminal_lambda': float(args.deg_terminal_lambda),
        'deg_use': str(args.deg_use),
        'battery_kwh': float(args.battery_kwh),
        'battery_eur_per_kwh': float(args.battery_eur_per_kwh),
    }

    # M2: UV rescue eval config
    uv_cfg = {
        'enable_uv_rescue': bool(args.enable_uv_rescue),
        'uv_rescue_strength': float(args.uv_rescue_strength),
        'uv_rescue_clip': float(args.uv_rescue_clip),
        'uv_rescue_topk': args.uv_rescue_topk,
    }

    # config_file = "./config_files/v2g_grid_150_300.yaml"
    # config_file = "./config_files/v2g_grid_150_300_l=085.yaml"
    # config_file = "./config_files/v2g_grid_150_300_l=095.yaml"
    # config_file = "./config_files/v2g_grid_150.yaml"
    # config_file = "./config_files/v2g_grid_50.yaml"
    
    config_file_list = [f"./config_files/{args.config}"]

    state_function_Normal = V2G_grid_state_ModelBasedRL
    reward_function = Grid_V2G_profitmaxV2

    # Algorithms to compare:
    # Use algorithm name or the saved RL model path as string
    algorithms = []
    if args.load_model:
        for item in args.load_model:
            for token in str(item).split(','):
                token = token.strip()
                if token:
                    algorithms.append(token)
    if not algorithms:
        algorithms = ["td3_cluster_bh_v1-985440"]

    print(f"[EvalCLI] config={args.config}, n_test_cycles={n_test_cycles}")
    print(f"[EvalCLI] algorithms={algorithms}")
    print(
        "[EvalCLI] BH config: "
        f"enable_battery_health={bh_cfg['enable_battery_health']}, "
        f"bh_enable_shield={bh_cfg['bh_enable_shield']}, "
        f"bh_reward_lambda={bh_cfg['bh_reward_lambda']}, "
        f"bh_deg_cost_per_kwh={bh_cfg['bh_deg_cost_per_kwh']}"
    )

    def resolve_model_load_path(algorithm_path):
        """Resolve model directory by trying eval_models first, then saved_models."""
        candidates = [
            f'./eval_models/{algorithm_path}/',
            f'./saved_models/{algorithm_path}/',
        ]
        for candidate in candidates:
            if os.path.isfile(os.path.join(candidate, 'kwargs.yaml')):
                return candidate
        raise FileNotFoundError(
            f"Could not find kwargs.yaml for '{algorithm_path}'. Tried: {candidates}"
        )

    def resolve_checkpoint_base(load_model_path):
        """Prefer model.best, fallback to model.last when best checkpoint is unavailable."""
        for base in ('model.best', 'model.last'):
            full_base = f'{load_model_path}{base}'
            if any(
                os.path.isfile(full_base + suffix)
                for suffix in ('', '_critic', '_actor', '_policy')
            ):
                return full_base
        return f'{load_model_path}model.best'
    
    for config_file in config_file_list:

        # create a AnalysisReplayBuffer object for each algorithm

        env = EV2Gym(config_file=config_file,
                    generate_rnd_game=True,
                    state_function=state_function_Normal,
                    reward_function=reward_function,
                    )

        if SAVE_REPLAY_BUFFER:
            # Note: AnalysisReplayBuffer import is commented out
            # Uncomment the import at the top if you need this functionality
            print("Warning: SAVE_REPLAY_BUFFER is True but AnalysisReplayBuffer is not imported")
            # replay_buffers = {}
            # for algorithm in algorithms:
            #     replay_buffers[algorithm] = AnalysisReplayBuffer(state_dim=env.observation_space.shape[0],
            #                                                      action_dim=env.action_space.shape[0],
            #                                                      max_size=int(1e4))

        #####################################################

        config = yaml.load(open(config_file, 'r'), Loader=yaml.FullLoader)

        number_of_charging_stations = config["number_of_charging_stations"]
        n_transformers = config["number_of_transformers"]
        timescale = config["timescale"]
        simulation_length = config["simulation_length"]
        scenario = config_file.split("/")[-1].split(".")[0]

        eval_replay_path = f'./replay/{config["number_of_charging_stations"]}cs_{scenario}/'

        print(f'Looking for replay files in {eval_replay_path}')
        try:
            eval_replay_files = [f for f in os.listdir(
                eval_replay_path) if os.path.isfile(os.path.join(eval_replay_path, f))]

            print(
                f'Found {len(eval_replay_files)} replay files in {eval_replay_path}')
            if n_test_cycles > len(eval_replay_files):
                # n_test_cycles = len(eval_replay_files)
                replays_exist = False
            else:

                replay_to_print = 1
                replay_to_print = min(replay_to_print, len(eval_replay_files)-1)
                replays_exist = True

        except:
            n_test_cycles = n_test_cycles
            replays_exist = False

        print(f'Number of test cycles: {n_test_cycles}')

        if SAVE_EV_PROFILES:
            ev_profiles = []

        if SAVE_VOLTAGE_MINIMUM:
            voltage_minimum = {}
            for i in algorithms:
                voltage_minimum[i] = {}
                for j in range(34):  # nbuses
                    voltage_minimum[i][j] = []

        def generate_replay(evaluation_name):
            env = EV2Gym(config_file=config_file,
                        save_replay=True,
                        replay_save_path=f"{evaluation_name}/",
                        )
            replay_path = f"{evaluation_name}/replay_{env.sim_name}.pkl"

            for _ in range(env.simulation_length):
                actions = np.ones(env.cs)

                new_state, reward, done, truncated, _ = env.step(
                    actions, visualize=False)  # takes action

                if done:
                    break

            if SAVE_EV_PROFILES:
                ev_profiles.append(env.EVs_profiles)
            return replay_path

        evaluation_name = f'eval_{number_of_charging_stations}cs_{n_transformers}tr_{scenario}_{len(algorithms)}_algos' +\
            f'_{n_test_cycles}_exp_' +\
            f'{datetime.datetime.now().strftime("%Y_%m_%d_%f")}'

        # make a directory for the evaluation
        save_path = f'./results/{evaluation_name}/'
        os.makedirs(save_path, exist_ok=True)
        os.system(f'cp {config_file} {save_path}')

        if not replays_exist:
            eval_replay_files = [generate_replay(
                eval_replay_path) for _ in range(n_test_cycles)]

        # save the list of EV profiles to a pickle file
        if SAVE_EV_PROFILES:
            with open(save_path + 'ev_profiles.pkl', 'wb') as f:
                print(f'Saving EV profiles to {save_path}ev_profiles.pkl')
                pickle.dump(ev_profiles, f)

            exit()

        plot_results_dict = {}
        counter = 0

        results = None

        for i_a, algorithm in enumerate(algorithms):
            print(' +------- Evaluating', algorithm, " -------+")
            model = None
            for k in range(n_test_cycles):
                
                try:
                
                    print(f' Test cycle {k+1}/{n_test_cycles} -- {algorithm}')
                    counter += 1
                    h = -1

                    if replays_exist:
                        replay_path = eval_replay_path + eval_replay_files[k]
                    else:
                        replay_path = eval_replay_files[k]

                    if type(algorithm) == str:
                        if "GNN" in algorithm:
                            # state_function = state_function_GNN
                            pass
                        else:
                            state_function = state_function_Normal
                    else:
                        state_function = state_function_Normal

                    env = EV2Gym(config_file=config_file,
                                load_from_replay_path=replay_path,
                                state_function=state_function,
                                reward_function=reward_function,
                                lightweight_plots=False,
                                )
                    env = maybe_wrap_cluster_env(env, args)

                    # Store the base environment for plotting (wrapper may not expose plotting attrs)
                    original_env = get_base_env(env)
                    
                    # initialize the timer
                    timer = time.time()
                    state, _ = env.reset()

                    if k == 0 and getattr(args, 'enable_cluster_aggregation', False):
                        print(
                            f"[ClusterAggregation][Eval] enabled | clusters={args.cluster_count}, "
                            f"weights(gap/urgency)={args.cluster_gap_weight:.2f}/{args.cluster_urgency_weight:.2f}, "
                            f"policy_action_dim={env.action_space.shape[0]}, policy_state_dim={env.observation_space.shape[0]}"
                        )
                    # try:
                    if type(algorithm) == str:
                        if any(algo in algorithm for algo in ['ppo', 'a2c', 'ddpg', 'tqc', 'trpo', 'ars', 'rppo']):
                            gym.envs.register(id='evs-v0', entry_point='ev2gym.models.ev2gym_env:EV2Gym',
                                            kwargs={'config_file': config_file,
                                                    'state_function': state_function_Normal,
                                                    'reward_function': reward_function,
                                                    'load_from_replay_path': replay_path,
                                                    })
                            env = gym.make('evs-v0')

                            load_path = f'./eval_models/{algorithm}/best_model.zip'

                            # initialize the timer
                            timer = time.time()
                            algorithm_name = algorithm.split('_')[0]

                            # if 'rppo' in algorithm:
                            #     sb3_algo = RecurrentPPO
                            # el
                            if 'ppo' in algorithm:
                                sb3_algo = PPO
                            # elif 'a2c' in algorithm:
                            #     sb3_algo = A2C
                            # elif 'tqc' in algorithm:
                            #     sb3_algo = TQC
                            # elif 'trpo' in algorithm:
                            #     sb3_algo = TRPO

                            else:
                                exit()

                            model = sb3_algo.load(load_path,
                                                env,
                                                device=device
                                                )
                            # set replay buffer to None

                            env = model.get_env()
                            state = env.reset()

                        elif "pi_sac" in algorithm and k == 0:

                            algorithm_path = algorithm
                            load_model_path = resolve_model_load_path(algorithm_path)
                            # Load kwargs.yaml as a dictionary
                            kwargs = safe_load_yaml_with_device(f'{load_model_path}kwargs.yaml', device)

                            # Ensure device in kwargs matches our safe device
                            if 'device' in kwargs:
                                kwargs['device'] = device

                            state_dim = env.observation_space.shape[0]
                            model = PI_SAC(num_inputs=state_dim,
                                        action_space=env.action_space,
                                        args=kwargs)

                            algorithm_name = "PI_SAC"
                            ckpt_base = resolve_checkpoint_base(load_model_path)
                            model.load(ckpt_path=ckpt_base,
                                       evaluate=True,
                                       map_location=device)

                            if k == 0:
                                actor_model = model.policy
                                model_parameters = filter(
                                    lambda p: p.requires_grad, actor_model.parameters())
                                params = sum([np.prod(p.size())
                                            for p in model_parameters])
                                print(
                                    f'Actor model has {params} trainable parameters')

                        elif "sac" in algorithm and k == 0:
                            algorithm_path = algorithm
                            load_model_path = resolve_model_load_path(algorithm_path)
                            # print(f'Loading SAC model from {load_model_path}')
                            # Load kwargs.yaml as a dictionary
                            kwargs = safe_load_yaml_with_device(f'{load_model_path}kwargs.yaml', device)

                            # Ensure device in kwargs matches our safe device
                            if 'device' in kwargs:
                                kwargs['device'] = device

                            state_dim = env.observation_space.shape[0]
                            model = SAC(num_inputs=state_dim,
                                        action_space=env.action_space,
                                        args=kwargs)

                            algorithm_name = "SAC"
                            ckpt_base = resolve_checkpoint_base(load_model_path)
                            model.load(ckpt_path=ckpt_base,
                                       evaluate=True,
                                       map_location=device)

                            if k == 0:
                                actor_model = model.policy
                                model_parameters = filter(
                                    lambda p: p.requires_grad, actor_model.parameters())
                                params = sum([np.prod(p.size())
                                            for p in model_parameters])
                                print(
                                    f'Actor model has {params} trainable parameters')

                        elif "pi_td3" in algorithm and k == 0:
                            algorithm_path = algorithm
                            load_model_path = resolve_model_load_path(algorithm_path)
                            kwargs = safe_load_yaml_with_device(f'{load_model_path}kwargs.yaml', device)

                            # Ensure device in kwargs matches our safe device
                            kwargs['device'] = device
                            
                            # else:
                            print("Loading PI_TD3 model")
                            model = PI_TD3(**kwargs)
                            algorithm_name = "PI_TD3"
                            ckpt_base = resolve_checkpoint_base(load_model_path)
                            model.load(
                                filename=ckpt_base,
                                map_location=device)

                            if k == 0:
                                actor_model = model.actor
                                model_parameters = filter(
                                    lambda p: p.requires_grad, actor_model.parameters())
                                params = sum([np.prod(p.size())
                                            for p in model_parameters])
                                print(
                                    f'Actor model has {params} trainable parameters')

                        elif "td3" in algorithm and k == 0:
                            algorithm_path = algorithm
                            load_model_path = resolve_model_load_path(algorithm_path)
                            kwargs = safe_load_yaml_with_device(f'{load_model_path}kwargs.yaml', device)

                            # Ensure device in kwargs matches our safe device
                            kwargs['device'] = device

                            print("Loading TD3 model")
                            model = TD3(**kwargs)
                            algorithm_name = "TD3"
                            ckpt_base = resolve_checkpoint_base(load_model_path)
                            model.load(
                                filename=ckpt_base,
                                map_location=device)

                            if k == 0:
                                actor_model = model.actor
                                model_parameters = filter(
                                    lambda p: p.requires_grad, actor_model.parameters())
                                params = sum([np.prod(p.size())
                                            for p in model_parameters])
                                print(
                                    f'Actor model has {params} trainable parameters')

                        elif "shac" in algorithm and k == 0:
                            algorithm_path = algorithm
                            load_model_path = resolve_model_load_path(algorithm_path)
                            kwargs = safe_load_yaml_with_device(f'{load_model_path}kwargs.yaml', device)

                            # Ensure device in kwargs matches our safe device
                            kwargs['device'] = device

                            print("Loading SHAC model")
                            model = SHAC(**kwargs)
                            algorithm_name = "SHAC"
                            ckpt_base = resolve_checkpoint_base(load_model_path)
                            model.load(
                                filename=ckpt_base,
                                map_location=device)

                        # else:
                        #     raise ValueError(
                        #         f'Unknown algorithm {algorithm}')
                    else:
                        model = algorithm(env=env,
                                        replay_path=replay_path,
                                        verbose=False)
                        algorithm_name = algorithm.__name__

                    rewards_raw = []
                    rewards_shaped = []
                    bh_penalty_total = 0.0
                    bh_blocked_discharge = 0
                    bh_discharge_candidates = 0
                    episode_done = False

                    for i in range(simulation_length):

                        if type(algorithm) == str:
                            if any(algo in algorithm for algo in ['ppo', 'a2c', 'ddpg', 'tqc', 'trpo', 'ars', 'rppo']):
                                action, _ = model.predict(
                                    state, deterministic=True)
                                action_arr = np.asarray(action, dtype=np.float64)
                                env_core = env.get_attr('env')[0]
                                action_shielded, bh_cost, blocked_cnt, cand_cnt = battery_health_action_shield(
                                    env_core, action_arr.reshape(-1), bh_cfg
                                )
                                action = action_shielded.reshape(action_arr.shape)
                                state, reward, done, stats = env.step(action)
                                reward_scalar = float(np.asarray(reward).reshape(-1)[0])
                                episode_done = bool(np.asarray(done).reshape(-1)[0])

                                if i == simulation_length - 2:
                                    saved_env = deepcopy(
                                        env.get_attr('env')[0])

                                stats = stats[0] if isinstance(stats, (list, tuple)) else stats
                            else:
                                action = model.select_action(state,
                                                            return_mapped_action=True)
                                # Apply trained M2 safety layer (Ray-CBF) at eval time
                                if hasattr(model, 'safety_layer') and model.safety_layer is not None:
                                    try:
                                        state_t = torch.FloatTensor(state.reshape(1, -1)).to(model.device)
                                        act_t = torch.FloatTensor(np.asarray(action).reshape(1, -1)).to(model.device)
                                        safe_act_t, _ = model._apply_safety_layer(state_t, act_t)
                                        if safe_act_t is not None:
                                            action = safe_act_t.cpu().numpy().flatten()
                                    except Exception:
                                        pass
                                env_action = prepare_env_action(env, action, args)
                                env_action_arr = np.asarray(env_action, dtype=np.float64)
                                env_core = get_base_env(env)
                                action_shielded, bh_cost, blocked_cnt, cand_cnt = battery_health_action_shield(
                                    env_core, env_action_arr.reshape(-1), bh_cfg
                                )
                                env_action = action_shielded.reshape(env_action_arr.shape)
                                # M2: UV rescue on under-voltage buses
                                env_action = uv_rescue_eval(env_core, env_action, uv_cfg)
                                state, reward, done, _, stats = step_with_prepared_action(
                                    env, env_action, args)
                                reward_scalar = float(np.asarray(reward).reshape(-1)[0])
                                episode_done = bool(done)

                            # else:
                            #     raise ValueError(
                            #         f'Unknown algorithm {algorithm}')

                        else:

                            action = model.get_action(env=env)
                            env_action = prepare_env_action(env, action, args)
                            env_action_arr = np.asarray(env_action, dtype=np.float64)
                            env_core = get_base_env(env)
                            action_shielded, bh_cost, blocked_cnt, cand_cnt = battery_health_action_shield(
                                env_core, env_action_arr.reshape(-1), bh_cfg
                            )
                            env_action = action_shielded.reshape(env_action_arr.shape)
                            new_state, reward, done, _, stats = step_with_prepared_action(
                                env, env_action, args)
                            state = new_state
                            reward_scalar = float(np.asarray(reward).reshape(-1)[0])
                            episode_done = bool(done)

                        shaped_reward = reward_scalar - float(bh_cfg.get('bh_reward_lambda', 0.0)) * float(bh_cost)
                        shaped_reward = apply_degradation_reward_shaping(
                            env=env_core,
                            reward=shaped_reward,
                            done=episode_done,
                            stats=stats,
                            cfg=bh_cfg,
                        )

                        rewards_raw.append(reward_scalar)
                        rewards_shaped.append(float(shaped_reward))
                        bh_penalty_total += float(bh_cost)
                        bh_blocked_discharge += int(blocked_cnt)
                        bh_discharge_candidates += int(cand_cnt)

                        if episode_done:
                            break

                    if episode_done:

                        results_i = pd.DataFrame({'run': k,
                                                'Algorithm': algorithm_name,
                                                'algorithm_version': algorithm,
                                                'control_horizon': h,
                                                'discharge_price_factor': config['discharge_price_factor'],
                                                'total_ev_served': stats['total_ev_served'],
                                                'total_profits': stats['total_profits'],
                                                'total_energy_charged': stats['total_energy_charged'],
                                                'total_energy_discharged': stats['total_energy_discharged'],
                                                'average_user_satisfaction': stats['average_user_satisfaction'],
                                                'power_tracker_violation': stats['power_tracker_violation'],
                                                'tracking_error': stats['tracking_error'],
                                                'energy_tracking_error': stats['energy_tracking_error'],
                                                'energy_user_satisfaction': stats['energy_user_satisfaction'],
                                                'min_energy_user_satisfaction': stats['min_energy_user_satisfaction'],
                                                'std_energy_user_satisfaction': stats['std_energy_user_satisfaction'],
                                                'total_transformer_overload': stats['total_transformer_overload'],
                                                'battery_degradation': stats['battery_degradation'],
                                                'battery_degradation_calendar': stats['battery_degradation_calendar'],
                                                'battery_degradation_cycling': stats['battery_degradation_cycling'],
                                                'voltage_violation': stats['voltage_violation'],
                                                'voltage_violation_counter': stats['voltage_violation_counter'],
                                                'voltage_violation_counter_per_step': stats['voltage_violation_counter_per_step'],
                                                'total_reward_raw': float(np.sum(rewards_raw)),
                                                'total_reward_shaped': float(np.sum(rewards_shaped)),
                                                'total_reward': float(np.sum(rewards_shaped)),
                                                'bh_penalty_total': float(bh_penalty_total),
                                                'bh_blocked_discharge': int(bh_blocked_discharge),
                                                'bh_discharge_candidates': int(bh_discharge_candidates),
                                                'bh_block_rate': float(
                                                    bh_blocked_discharge / max(1, bh_discharge_candidates)
                                                ),
                                                'time': time.time() - timer,
                                                }, index=[counter])

                        # change name of key to algorithm_name
                        if SAVE_REPLAY_BUFFER:
                            # Note: replay_buffers functionality disabled
                            pass
                            # if k == n_test_cycles - 1:
                            #     replay_buffers[algorithm_name] = replay_buffers.pop(
                            #         algorithm)

                        if SAVE_VOLTAGE_MINIMUM:
                            voltages = env.node_voltage
                            print(f'Voltages: {voltages.shape}')
                            for i_bus in range(len(voltages)):
                                voltage_minimum[algorithm][i_bus].append(
                                    # just empty values of the voltage
                                    voltages[i_bus].tolist())

                        if counter == 1:
                            results = results_i
                        else:
                            results = pd.concat([results, results_i])

                        if type(algorithm) == str:
                            if "ppo" in algorithm:
                                env = saved_env

                        if k == 0:
                            # Store the original unwrapped environment for plotting
                            plot_results_dict[str(algorithm)] = deepcopy(original_env)
                            
                except Exception as e:
                    print(f"Error during evaluation of {algorithm} on cycle {k}: {e}")
                    continue

        if results is None:
            raise RuntimeError(
                "No successful evaluation episodes were produced. "
                "Please verify model path, replay files, and algorithm selection."
            )

        # save the replay buffers to a pickle file
        if SAVE_REPLAY_BUFFER:
            # Note: replay_buffers functionality disabled
            print("Warning: SAVE_REPLAY_BUFFER is True but replay_buffers is not available")
            # with open(save_path + 'replay_buffers.pkl', 'wb') as f:
            #     pickle.dump(replay_buffers, f)

        # save the plot_results_dict to a pickle file
        # with open(save_path + 'plot_results_dict.pkl', 'wb') as f:
        #     pickle.dump(plot_results_dict, f)

            # replace some algorithm_version to other names:
        # change from PowerTrackingErrorrMin -> PowerTrackingError

        # print unique algorithm versions

        results['algorithm_version'] = results['algorithm_version'].astype(str).replace(
            "<class 'ev2gym.baselines.heuristics.ChargeAsFastAsPossible'>", 'ChargeAsFastAsPossible')
        results['algorithm_version'] = results['algorithm_version'].astype(str).replace(
            "<class 'ev2gym.baselines.heuristics.RoundRobin_GF_off_allowed'>", 'RoundRobin_GF_off_allowed')
        results['algorithm_version'] = results['algorithm_version'].astype(str).replace(
            "<class 'ev2gym.baselines.heuristics.RoundRobin_GF'>", 'RoundRobin_GF')
        results['algorithm_version'] = results['algorithm_version'].astype(str).replace(
            "<class 'ev2gym.baselines.heuristics.RoundRobin'>", 'RoundRobin')
        results['algorithm_version'] = results['algorithm_version'].astype(str).replace(
            "<class 'ev2gym.baselines.heuristics.DoNothing'>", 'DoNothing')
        results['algorithm_version'] = results['algorithm_version'].astype(str).replace(
            "<class 'ev2gym.baselines.heuristics.RandomAgent'>", 'RandomAgent')
        results['algorithm_version'] = results['algorithm_version'].astype(str).replace(
            "<class 'ev2gym.baselines.gurobi_models.tracking_error.PowerTrackingErrorrMin'>",
            'Oracle'
        )

        if SAVE_VOLTAGE_MINIMUM:
            # print the sizes
            for algo in voltage_minimum:
                print(
                    f'Voltage minimum for {algo}: {len(voltage_minimum[algo])} runs')
                for i_bus in voltage_minimum[algo]:
                    print(
                        f'Bus {i_bus}: {len(voltage_minimum[algo][i_bus])} voltages')

            with gzip.open(save_path + 'voltage_minimum.pkl.gz', 'wb') as f:
                pickle.dump(voltage_minimum, f)
                print(
                    f'Saving voltage minimum to {save_path}voltage_minimum.pkl.gz')
            exit()

        # Print unique algorithm versions without truncation
        unique_algorithms = results['algorithm_version'].unique()
        print("Unique algorithm versions:")
        for i, algo in enumerate(unique_algorithms):
            print(f"  {i+1}: {algo}")
        print(f"Total: {len(unique_algorithms)} unique algorithm versions\n")

        # save the results to a csv file
        results.to_csv(save_path + 'data.csv')

        drop_columns = ['algorithm_version']
        # drop_columns = ['Algorithm']

        results = results.drop(columns=drop_columns)

        results_grouped = results.groupby(
            'Algorithm',).agg(['mean', 'std'])

        # sort results by tracking error
        results_grouped = results_grouped.sort_values(
            by=('voltage_violation', 'mean'), ascending=False)

        # Print results with full output (no truncation)
        print("\nDetailed Results Summary:")
        print("=" * 80)
        result_cols = [
            'total_profits',
            # 'total_ev_served',
            'average_user_satisfaction',
            'total_energy_charged',
            'total_energy_discharged',
            'total_reward_raw',
            'total_reward_shaped',
            'total_reward',
            'bh_penalty_total',
            'bh_blocked_discharge',
            'bh_block_rate',
            'voltage_violation',
            'voltage_violation_counter',
            'voltage_violation_counter_per_step',
        ]
        print(results_grouped[result_cols])
        print("=" * 80)

        with gzip.open(save_path + 'plot_results_dict.pkl.gz', 'wb') as f:
            pickle.dump(plot_results_dict, f)

        algorithm_names = []
        for algorithm in algorithms:
            # if class has attribute .name, use it
            if hasattr(algorithm, 'algo_name'):
                algorithm_names.append(algorithm.algo_name)
            elif type(algorithm) == str:
                if "GNN" in algorithm:
                    # algorithm_names.append('RL')
                    algorithm_names.append(algorithm.split(
                        '_')[0] + '_' + algorithm.split('_')[1])

                else:
                    # algorithm_names.append(algorithm.split('_')[0])
                    algorithm_names.append(algorithm)
            else:
                algorithm_names.append(algorithm.__name__)

        # save algorithm names to a txt file
        with open(save_path + 'algorithm_names.txt', 'w') as f:
            for item in algorithm_names:
                f.write("%s\n" % item)

        # Print algorithm names without truncation
        print(f"\nAlgorithms being evaluated ({len(algorithm_names)} total):")
        for i, name in enumerate(algorithm_names):
            print(f"  {i+1}: {name}")
        print()

        print(f'Plottting results at {save_path}')

        plot_grid_metrics(results_path=save_path + 'plot_results_dict.pkl.gz',
                        save_path=save_path,
                        algorithm_names=algorithm_names)

        # plot_total_power(results_path=save_path + 'plot_results_dict.pkl',
        #                  save_path=save_path,
        #                  algorithm_names=algorithm_names)

        # plot_comparable_EV_SoC(results_path=save_path + 'plot_results_dict.pkl',
        #                        save_path=save_path,
        #                        algorithm_names=algorithm_names)

        # plot_actual_power_vs_setpoint(results_path=save_path + 'plot_results_dict.pkl',
        #                               save_path=save_path,
        #                               algorithm_names=algorithm_names)

        # plot_total_power_V2G(results_path=save_path + 'plot_results_dict.pkl',
        #                      save_path=save_path,
        #                      algorithm_names=algorithm_names)

        # plot_comparable_EV_SoC_single(results_path=save_path + 'plot_results_dict.pkl',
        #                               save_path=save_path,
        #                               algorithm_names=algorithm_names)

        # plot_prices(results_path=save_path + 'plot_results_dict.pkl',
        #             save_path=save_path,
        #             algorithm_names=algorithm_names)


if __name__ == "__main__":
    args = parse_eval_args()
    evaluator(args)
