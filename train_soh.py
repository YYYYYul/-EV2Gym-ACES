import numpy as np
import torch
import gymnasium as gym
import argparse
import os
import wandb
import yaml
import random
import time
from tqdm import tqdm
# import resource
import sys
if sys.platform != "win32":
    import resource  # 仅Linux/macOS导入
else:
    # Windows空实现，模拟resource库接口
    class resource:
        @staticmethod
        def setrlimit(*args, **kwargs):
            pass
        @staticmethod
        def RLIMIT_AS(*args, **kwargs):
            return 9

# Ensure project root is in sys.path for agent/ module imports
if not getattr(sys, '_project_root_added', False):
    _project_root = os.path.dirname(os.path.abspath(__file__))
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)
    sys._project_root_added = True

from agent.state import V2G_grid_state_ModelBasedRL
from agent.reward import Grid_V2G_profitmaxV2, V2G_profitmaxV2, V2G_costs_simple, pst_V2G_profitmaxV2
from agent.transition_fn import V2G_Grid_StateTransition
from agent.loss_fn import V2GridLoss

from agent.utils import (Trajectory_ReplayBuffer,
                         ThreeStep_Action,
                         TwoStep_Action,
                         ReplayBuffer,
                         SAPO_Trajectory_ReplayBuffer,
                         ParallelEnvs_ReplayBuffer)

from ev2gym.models.ev2gym_env import EV2Gym

from algorithms.SAC.sac import SAC
from algorithms.SAC.pi_SAC import PI_SAC
from algorithms.ppo import PPO
from algorithms.TD3 import TD3
from algorithms.pi_TD3 import PI_TD3
from algorithms.pi_DDPG import PI_DDPG
from algorithms.pi_ppo import PhysicsInformedPPO
from algorithms.shac import SHAC
from algorithms.shac_onpolicy import SHAC_OnPolicy
from algorithms.reinforce import Reinforce
from algorithms.sapo import SAPO
from algorithms.sapo_onpolicy import SAPO_OnPolicy
from risk_aware_wrappers import RiskAwareObservationWrapper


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


def maybe_wrap_risk_aware_obs_env(env, args):
    if not getattr(args, 'enable_risk_aware_obs_aggregation', False):
        return env
    return RiskAwareObservationWrapper(
        env,
        cluster_count=int(args.ra_cluster_count),
        high_risk_soc_threshold=float(args.ra_high_risk_soc_threshold),
        departure_guard_steps=int(args.ra_departure_guard_steps),
        include_global_features=(not bool(args.ra_disable_global_features)),
        include_grid_features=(not bool(args.ra_disable_grid_features)),
    )


def prepare_env_action(env, action, args):
    if getattr(args, 'enable_cluster_aggregation', False) and hasattr(env, 'to_env_action'):
        return env.to_env_action(action)
    return action


def build_safety_base_env_action(env, args):
    """Build a conservative per-port safety baseline action in env action space."""

    def _safe_env_attr(name, default=None):
        try:
            return env.get_wrapper_attr(name)
        except Exception:
            return getattr(env, name, default)

    action_dim = int(np.prod(env.action_space.shape))
    base = np.zeros(action_dim, dtype=np.float64)

    charging_stations = _safe_env_attr('charging_stations', [])
    current_step = int(_safe_env_attr('current_step', 0))

    idx = 0
    for cs in charging_stations:
        for ev in getattr(cs, 'evs_connected', []):
            if idx >= action_dim:
                break

            if ev is None:
                base[idx] = 0.0
                idx += 1
                continue

            battery_capacity = max(float(getattr(ev, 'battery_capacity', 0.0)), 1e-6)
            current_capacity = float(getattr(ev, 'current_capacity', 0.0))
            desired_capacity = float(getattr(ev, 'desired_capacity', current_capacity))
            departure_step = float(getattr(ev, 'time_of_departure', current_step))

            gap = max(0.0, desired_capacity - current_capacity)
            gap_norm = np.clip(gap / battery_capacity, 0.0, 1.0)
            rem_steps = max(0.0, departure_step - float(current_step))
            urgency = 1.0 / (1.0 + rem_steps)

            base_charge = (
                float(args.safety_gap_weight) * float(gap_norm)
                + float(args.safety_urgency_weight) * float(urgency)
            )
            base_charge = float(np.clip(base_charge, 0.0, 1.0))

            if bool(getattr(args, 'safety_voltage_derate', True)):
                grid_stress = get_step_voltage_violation_signal(env)
                derate = 1.0 - float(args.safety_voltage_derate_gain) * float(grid_stress)
                derate = float(np.clip(derate, float(args.safety_min_derate), 1.0))
                base_charge *= derate

            if bool(getattr(args, 'safety_allow_discharge', False)):
                base[idx] = float(np.clip(2.0 * base_charge - 1.0, -1.0, 1.0))
            else:
                base[idx] = float(np.clip(base_charge, 0.0, 1.0))

            idx += 1

    return base


def apply_safety_residual_blend(env, state, env_action, args):
    """final_action = safety_base + alpha * (policy_action - safety_base)."""
    raw = np.asarray(env_action, dtype=np.float64).reshape(-1)
    expected_dim = int(np.prod(env.action_space.shape))
    if raw.size != expected_dim:
        raise ValueError(f"Invalid env_action size for safety blend: got {raw.size}, expected {expected_dim}")

    if not bool(getattr(args, 'enable_safety_residual_blend', False)):
        return apply_ray_cbf_projection(env, state, raw, args)

    base = build_safety_base_env_action(env, args)
    alpha = float(np.clip(getattr(args, 'residual_alpha', 0.2), 0.0, 1.0))
    blended = base + alpha * (raw - base)
    blended = np.clip(blended, -1.0, 1.0)

    if not bool(getattr(args, 'safety_allow_discharge', False)):
        blended = np.maximum(blended, 0.0)

    return apply_ray_cbf_projection(env, state, blended, args)


def apply_physical_voltage_projection(env, env_action, args):
    """Hard voltage gate: suppress charging when real-time voltage stress is high."""
    if not bool(getattr(args, 'enable_physical_projection', True)):
        return env_action

    action = np.asarray(env_action, dtype=np.float64).reshape(-1)
    if action.size == 0:
        return action

    voltage_signal = float(get_step_voltage_violation_signal(env))
    hard_cutoff = float(getattr(args, 'physical_projection_voltage_threshold', 0.15))
    charge_cap = float(getattr(args, 'physical_projection_charge_cap', 0.0))
    discharge_cap = float(getattr(args, 'physical_projection_discharge_cap', 0.0))

    projected = action.copy()

    if voltage_signal >= hard_cutoff:
        projected[projected > 0.0] = np.minimum(projected[projected > 0.0], charge_cap)
        if getattr(args, 'safety_allow_discharge', False):
            projected[projected < 0.0] = np.maximum(projected[projected < 0.0], -discharge_cap)
        else:
            projected = np.maximum(projected, 0.0)
        return np.clip(projected, -1.0, 1.0)

    scale = 1.0 - voltage_signal / max(hard_cutoff, 1e-6)
    scale = float(np.clip(scale, 0.0, 1.0))
    projected[projected > 0.0] *= scale
    if not bool(getattr(args, 'safety_allow_discharge', False)):
        projected = np.maximum(projected, 0.0)
    return np.clip(projected, -1.0, 1.0)


def _safe_env_attr(env, name, default=None):
    try:
        return env.get_wrapper_attr(name)
    except Exception:
        return getattr(env, name, default)


class RayCBFSafetyLayer(torch.nn.Module):
    def __init__(
        self,
        *,
        port_to_bus,
        station_port_matrix,
        port_charge_kw,
        port_discharge_kw,
        port_battery_capacity,
        port_min_battery_capacity,
        bus_action_matrix,
        voltage_sensitivity,
        voltage_offset,
        s_base,
        state_prefix_len,
        timescale_hours,
        vmin,
        vmax,
        tau=0.99,
        allow_discharge=False,
        softmin_tau=0.05,
        softmin_topk=8,
        eps=1e-8,
        # NEW: constraint reduction + repair parameters
        topk_buses=None,
        active_constraint_ratio=1.0,
        repair_strength=0.0,
        repair_clip=0.2,
        repair_margin=0.01,
        enable_uv_rescue=False,
        uv_rescue_strength=1.0,
        uv_rescue_clip=0.3,
        uv_rescue_topk=33,
    ):
        super().__init__()
        self.register_buffer('port_to_bus', torch.as_tensor(port_to_bus, dtype=torch.long))
        self.register_buffer('station_port_matrix', torch.as_tensor(station_port_matrix, dtype=torch.float32))
        self.register_buffer('port_charge_kw', torch.as_tensor(port_charge_kw, dtype=torch.float32))
        self.register_buffer('port_discharge_kw', torch.as_tensor(port_discharge_kw, dtype=torch.float32))
        self.register_buffer('port_battery_capacity', torch.as_tensor(port_battery_capacity, dtype=torch.float32))
        self.register_buffer('port_min_battery_capacity', torch.as_tensor(port_min_battery_capacity, dtype=torch.float32))
        self.register_buffer('bus_action_matrix', torch.as_tensor(bus_action_matrix, dtype=torch.float32))
        self.register_buffer('voltage_sensitivity', torch.as_tensor(voltage_sensitivity, dtype=torch.float32))
        self.register_buffer('voltage_offset', torch.as_tensor(voltage_offset, dtype=torch.float32).reshape(-1))
        self.register_buffer('s_base', torch.as_tensor(float(s_base), dtype=torch.float32))
        self.state_prefix_len = int(state_prefix_len)
        self.timescale_hours = float(timescale_hours)
        self.vmin = float(vmin)
        self.vmax = float(vmax)
        self.tau = float(tau)
        self.allow_discharge = bool(allow_discharge)
        self.softmin_tau = float(softmin_tau)
        self.softmin_topk = int(softmin_topk)
        self.eps = float(eps)
        self.topk_buses = int(topk_buses) if topk_buses is not None else int(voltage_sensitivity.shape[0])
        self.active_constraint_ratio = float(active_constraint_ratio)
        self.repair_strength = float(repair_strength)
        self.repair_clip = float(repair_clip)
        self.repair_margin = float(repair_margin)
        # UV Rescue
        self.enable_uv_rescue = bool(enable_uv_rescue)
        self.uv_rescue_strength = float(uv_rescue_strength)
        self.uv_rescue_clip = float(uv_rescue_clip)
        self.uv_rescue_topk = int(uv_rescue_topk) if uv_rescue_topk is not None else int(voltage_sensitivity.shape[0])
        # VSDG: Voltage-Support Discharge Guidance
        self.enable_vsdg = False
        self.vsdg_ratio = 0.08
        self.vsdg_strength = 1.0
        self.vsdg_min_soc = 0.65
        self.vsdg_clip = 0.25

    def _ensure_batch(self, tensor):
        if tensor.dim() == 1:
            return tensor.unsqueeze(0)
        return tensor

    def _parse_state(self, state):
        state = self._ensure_batch(state)
        if state.shape[1] < self.state_prefix_len + 3 * int(self.port_to_bus.numel()):
            return None
        port_dim = int(self.port_to_bus.numel())
        port_slice = state[:, self.state_prefix_len:self.state_prefix_len + 3 * port_dim]
        port_slice = port_slice.reshape(state.shape[0], port_dim, 3)
        current_capacity = port_slice[:, :, 0]
        return current_capacity

    def _parse_base_power(self, state):
        state = self._ensure_batch(state)
        base_len = int(self.voltage_sensitivity.shape[1])
        base_offset = 6
        if state.shape[1] < base_offset + 2 * base_len:
            return None
        return state[:, base_offset:base_offset + base_len]

    def _safe_ratio_upper(self, base_voltage, voltage_dir):
        active = voltage_dir > self.eps
        rhs = self.vmax - base_voltage
        denom = torch.clamp(voltage_dir, min=self.eps)
        ratio = torch.where(active, rhs / denom, torch.full_like(voltage_dir, float('inf')))
        return ratio

    def _safe_ratio_lower(self, base_voltage, voltage_dir):
        active = voltage_dir < -self.eps
        rhs = self.vmin - base_voltage
        denom = torch.clamp(voltage_dir, max=-self.eps)
        ratio = torch.where(active, rhs / denom, torch.full_like(voltage_dir, float('inf')))
        return ratio

    def _hard_forward_soft_backward_lambda(self, ratios):
        lambda_hard = ratios.min(dim=-1).values

        k = min(self.softmin_topk, ratios.shape[-1])
        r_top = torch.topk(ratios, k=k, dim=-1, largest=False).values
        lambda_soft = -self.softmin_tau * torch.logsumexp(-r_top / self.softmin_tau, dim=-1)
        lambda_soft = torch.clamp(lambda_soft, min=0.0, max=1.0)

        lambda_st = lambda_hard.detach() + lambda_soft - lambda_soft.detach()
        return lambda_st, lambda_hard

    def _compute_repair_action(self, base_voltage, voltage_dir, bus_injection_pu):
        """Compute corrective repair to reduce PREDICTED RAW voltage violations.

        Uses v_pred_raw = base_voltage + voltage_dir (the predicted voltage from raw action).
        NOT just base_voltage (zero-action baseline).
        """
        B_device = base_voltage.device
        dtype = base_voltage.dtype

        v_pred_raw = base_voltage + voltage_dir  # (B, n_bus)

        # Use preventive margin: tighter effective bounds for repair trigger
        vmin_eff = self.vmin + self.repair_margin
        vmax_eff = self.vmax - self.repair_margin

        # Violation at each bus with margin
        over_viol = torch.clamp(v_pred_raw - vmax_eff, min=0.0)  # (B, n_bus)
        under_viol = torch.clamp(vmin_eff - v_pred_raw, min=0.0)

        # Net violation direction: over-voltage → reduce injection (negative), under-voltage → increase (positive)
        viol_sign = over_viol - under_viol  # (B, n_bus)
        viol_mag = over_viol + under_viol

        # Hybrid bus scoring: combine violation magnitude + K sensitivity magnitude
        K = self.voltage_sensitivity  # (n_bus, n_bus)
        K_sensitivity = K.abs().sum(dim=1)  # (n_bus,) — total sensitivity of each bus
        bus_score = viol_mag + 0.2 * K_sensitivity.unsqueeze(0)  # (B, n_bus)

        # Top-k buses by hybrid score
        if self.topk_buses < base_voltage.shape[1]:
            _, topk_idx = torch.topk(bus_score, k=self.topk_buses, dim=1)
            mask = torch.zeros_like(bus_score).scatter_(1, topk_idx, 1.0)
        else:
            mask = (bus_score > self.eps).float()

        # Further reduce by active constraint ratio
        if self.active_constraint_ratio < 1.0:
            n_active = max(1, int(self.active_constraint_ratio * self.topk_buses))
            _, topk_idx = torch.topk(bus_score, k=n_active, dim=1)
            mask = torch.zeros_like(bus_score).scatter_(1, topk_idx, 1.0)

        viol_sign = viol_sign * mask

        # Back-propagate bus violation to port action via K and B
        # violation_dir: (B, n_bus), K: (n_bus, n_bus)
        # K^T * violation_sign: (B, n_bus), then B: (B, n_port)
        ktv = torch.matmul(viol_sign, K)  # (B, n_bus)
        B_mat = self.bus_action_matrix  # (n_bus, n_port)
        repair_unnorm = torch.matmul(ktv, B_mat)  # (B, n_port)

        # Scale to action space: -repair_strength pushes violation toward zero
        # repair_unnorm ~ pu * n_bus sensitivity units; need to scale up significantly
        # Use repair_strength directly (0-1) multiplied by a base scale
        repair_scale = self.repair_strength * 10.0  # empirical scale for meaningful magnitude
        repair_action = -repair_scale * repair_unnorm

        repair_action = torch.clamp(repair_action, -self.repair_clip, self.repair_clip)

        # Apply repair only where violations actually exist
        viol_active = (viol_mag.sum(dim=1) > self.eps).float().unsqueeze(-1)
        repair_action = repair_action * viol_active

        if not self.allow_discharge:
            repair_action = torch.clamp(repair_action, min=0.0)

        return repair_action, mask.sum(dim=1), v_pred_raw

    def forward(self, state, a_raw):
        state = self._ensure_batch(state)
        a_raw = self._ensure_batch(a_raw)
        if state.shape[0] != a_raw.shape[0]:
            if state.shape[0] == 1:
                state = state.expand(a_raw.shape[0], -1)
            elif a_raw.shape[0] == 1:
                a_raw = a_raw.expand(state.shape[0], -1)
            else:
                raise ValueError('State and action batch sizes do not match.')

        device = a_raw.device
        dtype = a_raw.dtype
        state = state.to(device=device, dtype=dtype)

        current_capacity = self._parse_state(state)
        if current_capacity is None:
            a_safe = self.tau * a_raw
            cert = {
                'lambda': torch.full((a_raw.shape[0],), self.tau, device=device, dtype=dtype),
                'station_lambda': torch.full((a_raw.shape[0],), 1.0, device=device, dtype=dtype),
                'voltage_lambda': torch.full((a_raw.shape[0],), 1.0, device=device, dtype=dtype),
                'base_violation': torch.zeros((a_raw.shape[0],), device=device, dtype=dtype),
                'repair_active_rate': torch.zeros((a_raw.shape[0],), device=device, dtype=dtype),
                'active_bus_count': torch.zeros((a_raw.shape[0],), device=device, dtype=dtype),
                'constraint_reduction_ratio': torch.zeros((a_raw.shape[0],), device=device, dtype=dtype),
                'repair_action_norm': torch.zeros((a_raw.shape[0],), device=device, dtype=dtype),
            }
            return a_safe, cert

        port_charge_kw = self.port_charge_kw.unsqueeze(0).expand_as(current_capacity)
        port_discharge_kw = self.port_discharge_kw.unsqueeze(0).expand_as(current_capacity)
        port_battery_capacity = self.port_battery_capacity.unsqueeze(0).expand_as(current_capacity)
        port_min_battery_capacity = self.port_min_battery_capacity.unsqueeze(0).expand_as(current_capacity)

        charge_headroom_kw = torch.clamp((port_battery_capacity - current_capacity) / max(self.timescale_hours, self.eps), min=0.0)
        discharge_headroom_kw = torch.clamp((current_capacity - port_min_battery_capacity) / max(self.timescale_hours, self.eps), min=0.0)

        charge_limit_kw = torch.minimum(port_charge_kw, charge_headroom_kw)
        if self.allow_discharge:
            discharge_limit_kw = torch.minimum(port_discharge_kw, discharge_headroom_kw)
        else:
            discharge_limit_kw = torch.zeros_like(charge_limit_kw)

        # === COMPUTE BASE VOLTAGE (from state) ===
        base_voltage = self.voltage_offset.unsqueeze(0).expand(state.shape[0], -1)
        base_power = self._parse_base_power(state)
        if base_power is not None and base_power.shape[1] == self.voltage_sensitivity.shape[1]:
            base_power_pu = base_power / self.s_base
            base_voltage = base_voltage + torch.matmul(base_power_pu, self.voltage_sensitivity.t())
        base_voltage = base_voltage.to(device=device, dtype=dtype)

        # Compute bus injection and voltage direction FIRST (needed for repair)
        direction_scale_kw = torch.where(a_raw >= 0.0, charge_limit_kw, discharge_limit_kw)
        p_dir_kw = direction_scale_kw * a_raw
        p_dir_pu = p_dir_kw / self.s_base
        bus_injection_pu = torch.matmul(p_dir_pu, self.bus_action_matrix.t())
        voltage_dir = torch.matmul(bus_injection_pu, self.voltage_sensitivity.t())

        # === ENERGY-PRESERVING SAFETY MIXER (unconditional when repair_strength > 0) ===
        # Redistribute charging power from high-sensitivity buses to low-sensitivity buses
        # to preserve total service energy while reducing voltage stress.
        repair_action = torch.zeros_like(a_raw)
        active_bus_count = torch.zeros(a_raw.shape[0], device=device, dtype=dtype)
        total_buses = base_voltage.shape[1]

        if self.repair_strength > 0.0:
            # Per-bus risk score: K sensitivity (how much action at this bus affects ANY node)
            K = self.voltage_sensitivity  # (n_bus, n_bus)
            K_col_norm = K.abs().sum(dim=0)  # (n_bus,) - total sensitivity per bus
            # Normalize to [0,1]
            K_risk = K_col_norm / (K_col_norm.max() + self.eps)  # (n_bus,)

            # Map bus risk to port risk via bus_action_matrix
            B_mat = self.bus_action_matrix  # (n_bus, n_port)
            port_risk = torch.matmul(K_risk.unsqueeze(0), B_mat)  # (1, n_port)
            # Normalize: each port's risk = risk of connected bus
            port_conn_count = torch.matmul(torch.ones(1, K_risk.shape[0], device=device, dtype=dtype), B_mat)  # (1,n_port)
            port_risk = port_risk / (port_conn_count + self.eps)  # (1, n_port)

            # Identify top-k high-risk and low-risk buses for redistribution
            risk_thresh = torch.quantile(K_risk, 1.0 - self.active_constraint_ratio)
            high_risk_buses = (K_risk >= risk_thresh).float()  # (n_bus,)
            low_risk_buses = (K_risk <= torch.quantile(K_risk, self.active_constraint_ratio)).float()

            # Map to ports
            port_high_risk = torch.matmul(high_risk_buses.unsqueeze(0), B_mat)  # (1, n_port)
            port_high_risk = (port_high_risk > 0.5).float()
            port_low_risk_mask = torch.matmul(low_risk_buses.unsqueeze(0), B_mat)
            port_low_risk_mask = (port_low_risk_mask > 0.5).float()

            # Charging actions only (no discharge redistribution)
            charge_actions = a_raw.clamp(min=0.0)  # (B, n_port)
            total_charge = charge_actions.sum(dim=1, keepdim=True)  # (B, 1)

            # Amount to redistribute: repair_strength fraction of high-risk port charging
            to_reduce = charge_actions * port_high_risk * self.repair_strength  # (B, n_port)
            reduced_total = to_reduce.sum(dim=1, keepdim=True)  # (B, 1)

            # Redistribute to low-risk ports proportionally to their existing charge capacity
            low_risk_charge = charge_actions * port_low_risk_mask  # (B, n_port)
            low_total = low_risk_charge.sum(dim=1, keepdim=True) + self.eps
            to_increase = (low_risk_charge / low_total) * reduced_total  # (B, n_port)

            repair_action = to_increase - to_reduce
            repair_action = torch.clamp(repair_action, -self.repair_clip, self.repair_clip)

            if not self.allow_discharge:
                repair_action = torch.clamp(repair_action, min=-charge_actions)

            # === SATISFACTION GUARD: don't reduce total service power too much ===
            raw_service = charge_actions.sum(dim=1, keepdim=True)  # (B, 1)
            corrected_service = (a_raw + self.repair_strength * repair_action).clamp(min=0.0).sum(dim=1, keepdim=True)
            service_ratio = corrected_service / (raw_service + self.eps)
            # If service drops below min_service_power_ratio, scale back repair
            min_service_ratio = 0.9  # keep at least 90% of original service
            guard_mask = (service_ratio < min_service_ratio).float()
            if guard_mask.sum() > 0:
                # Scale down repair to maintain min service ratio
                needed_ratio = min_service_ratio / (service_ratio + self.eps)
                repair_scale_factor = 1.0 - guard_mask * (1.0 - torch.clamp(needed_ratio, max=1.0))
                repair_action = repair_action * repair_scale_factor.unsqueeze(-1)

            active_bus_count = (high_risk_buses + low_risk_buses).clamp(max=1.0).sum().unsqueeze(0).expand(a_raw.shape[0])

        # Station constraint ratios (reuse p_dir_pu from above)
        pos_action = torch.clamp(a_raw, min=0.0)
        neg_action = torch.clamp(-a_raw, min=0.0)
        station_pos_sum = torch.matmul(pos_action, self.station_port_matrix.t())
        station_neg_sum = torch.matmul(neg_action, self.station_port_matrix.t())

        station_ratio_pos = torch.where(
            station_pos_sum > 1.0 + self.eps,
            1.0 / (station_pos_sum + self.eps),
            torch.ones_like(station_pos_sum),
        )
        station_ratio_neg = torch.where(
            station_neg_sum > 1.0 + self.eps,
            1.0 / (station_neg_sum + self.eps),
            torch.ones_like(station_neg_sum),
        )
        station_lambda = torch.minimum(station_ratio_pos.min(dim=1).values, station_ratio_neg.min(dim=1).values)

        # Voltage constraint ratios (reuse bus_injection_pu and voltage_dir from above)

        ratio_up = self._safe_ratio_upper(base_voltage, voltage_dir)
        ratio_low = self._safe_ratio_lower(base_voltage, voltage_dir)

        soc_ratios = torch.ones_like(a_raw)

        ratios = torch.cat(
            [torch.ones((a_raw.shape[0], 1), device=device, dtype=dtype),
             ratio_up, ratio_low, station_ratio_pos, station_ratio_neg, soc_ratios], dim=-1)

        raw_ratio_nan_count = torch.isnan(ratios).sum(dim=1)
        raw_ratio_inf_count = torch.isinf(ratios).sum(dim=1)
        ratios = torch.nan_to_num(ratios, nan=0.0, posinf=1.0, neginf=0.0)
        ratios = torch.clamp(ratios, min=0.0, max=1.0)
        ratio_nan_count = torch.isnan(ratios).sum(dim=1)
        ratio_inf_count = torch.isinf(ratios).sum(dim=1)

        lambda_st, lambda_hard = self._hard_forward_soft_backward_lambda(ratios)

        # Backup feasibility (zero action)
        backup_upper_violation = base_voltage - self.vmax
        backup_lower_violation = self.vmin - base_voltage
        backup_violation = torch.maximum(
            backup_upper_violation.max(dim=1).values,
            backup_lower_violation.max(dim=1).values,
        )
        # With repair, backup is "is base voltage already violating?"
        backup_feasible = backup_violation <= self.eps

        backup_mask = backup_feasible.to(dtype)
        lambda_hard = torch.clamp(lambda_hard, min=0.0, max=1.0) * backup_mask
        lambda_st = torch.clamp(lambda_st, min=0.0, max=1.0) * backup_mask

        lambda_used = lambda_st if self.training else lambda_hard

        # === UV RESCUE: when base voltage is under vmin, allow discharge on affected ports ===
        uv_rescue_action = torch.zeros_like(a_raw)
        if self.enable_uv_rescue and self.uv_rescue_strength > 0.0:
            # Find buses with under-voltage in base (zero-action state)
            base_under_v = torch.clamp(self.vmin - base_voltage, min=0.0)  # (B, n_bus)
            # Top-k buses by under-voltage severity
            _, uv_topk_idx = torch.topk(base_under_v, k=min(self.uv_rescue_topk, base_voltage.shape[1]), dim=1)
            uv_mask = torch.zeros_like(base_under_v).scatter_(1, uv_topk_idx, 1.0)
            # Map to ports
            uv_port_mask = torch.matmul(uv_mask, self.bus_action_matrix)  # (B, n_port)
            uv_port_mask = (uv_port_mask > 0.5).float()

            # On UV-affected ports: reduce charging, allow mild discharge to support voltage
            charge_actions = a_raw.clamp(min=0.0)
            uv_charge = charge_actions * uv_port_mask
            # Reduce charging on UV ports
            reduce_charge = -self.uv_rescue_strength * uv_charge * uv_port_mask
            # Allow mild discharge on UV ports to support voltage
            allow_disch = -self.uv_rescue_clip * uv_port_mask
            uv_rescue_action = (reduce_charge + allow_disch) * uv_port_mask
            uv_rescue_action = torch.clamp(uv_rescue_action, -self.uv_rescue_clip, self.uv_rescue_clip)

        # === VSDG: Voltage-Support Discharge Guidance ===
        vsdg_action = torch.zeros_like(a_raw)
        vsdg_active = torch.zeros(a_raw.shape[0], device=device, dtype=dtype)
        if self.enable_vsdg and self.vsdg_strength > 0.0:
            # Find buses with under-voltage in base state
            base_under_v = torch.clamp(self.vmin - base_voltage, min=0.0)  # (B, n_bus)
            # Top-k under-voltage buses
            k_uv = min(self.uv_rescue_topk, base_voltage.shape[1])
            _, uv_bus_idx = torch.topk(base_under_v, k=k_uv, dim=1)
            uv_bus_mask = torch.zeros_like(base_under_v).scatter_(1, uv_bus_idx, 1.0)
            # Map to ports: ports on UV buses are candidates for discharge support
            port_uv = torch.matmul(uv_bus_mask, self.bus_action_matrix)  # (B, n_port)
            port_uv_mask = (port_uv > 0.5).float()

            # Find high-SOC ports (SOC > vsdg_min_soc) using current_capacity
            # current_capacity from parsed state: (B, n_port)
            cc = current_capacity  # (B, n_port)
            port_bat = self.port_battery_capacity.unsqueeze(0).expand_as(cc)
            port_soc = cc / (port_bat + self.eps)  # (B, n_port)
            high_soc_mask = (port_soc > self.vsdg_min_soc).float()

            # Candidate ports: on UV buses AND high SOC
            vsdg_candidates = port_uv_mask * high_soc_mask  # (B, n_port)
            vsdg_active = (vsdg_candidates.sum(dim=1) > 0).float()

            # Target: vsdg_ratio fraction of candidate ports should discharge
            target_disch_ports = self.vsdg_ratio * vsdg_candidates.sum(dim=1, keepdim=True)
            # Discharge magnitude: -vsdg_clip (negative = discharge)
            vsdg_action = -self.vsdg_clip * vsdg_candidates * self.vsdg_strength
            vsdg_action = torch.clamp(vsdg_action, -self.vsdg_clip, 0.0)  # only discharge, no charge

        # === APPLY: repair + UV rescue + VSDG override, then CBF safety ===
        # VSDG overrides: on UV high-SOC ports, set discharge directly instead of adding bias
        vsdg_override_mask = (vsdg_action < -self.eps).float()  # ports where VSDG wants discharge
        a_corrected = a_raw + self.repair_strength * repair_action + uv_rescue_action
        # VSDG overrides charging on UV high-SOC ports
        a_corrected = a_corrected * (1.0 - vsdg_override_mask) + vsdg_action * vsdg_override_mask
        a_corrected = torch.clamp(a_corrected, -1.0, 1.0)
        a_safe = self.tau * lambda_used.unsqueeze(-1) * a_corrected
        a_safe = torch.clamp(a_safe, -1.0, 1.0)

        # Diagnostics
        p_bus_kw = bus_injection_pu * self.s_base
        v_pred_raw = base_voltage + voltage_dir
        active_upper_count = (voltage_dir > self.eps).sum(dim=1)
        active_lower_count = (voltage_dir < -self.eps).sum(dim=1)

        ratio_min_vals, ratio_min_idx = ratios.min(dim=1)
        raw_action_norm = torch.norm(a_raw, dim=1)
        safe_action_norm = torch.norm(a_safe, dim=1)
        mean_abs_safe_raw = torch.mean(torch.abs(a_safe - a_raw), dim=1)
        raw_action_saturation = (torch.abs(a_raw) > 0.999).to(dtype).mean(dim=1)
        repair_action_norm = torch.norm(repair_action, dim=1)
        repair_active_rate = (repair_action_norm > self.eps).to(dtype)

        constraint_reduction_ratio = torch.full_like(active_bus_count, total_buses)
        if total_buses > 0:
            constraint_reduction_ratio = 1.0 - active_bus_count / total_buses

        cert = {
            'lambda': lambda_hard.detach(),
            'lambda_soft': lambda_st.detach(),
            'station_lambda': station_lambda.detach(),
            'voltage_ratio_min': ratios.min(dim=1).values.detach(),
            'ratio_min_source': ratio_min_idx.detach(),
            'backup_feasible': backup_feasible.detach(),
            'backup_violation': backup_violation.detach(),
            'ratio_nan_count': ratio_nan_count.detach(),
            'ratio_inf_count': ratio_inf_count.detach(),
            'raw_ratio_nan_count': raw_ratio_nan_count.detach(),
            'raw_ratio_inf_count': raw_ratio_inf_count.detach(),
            'raw_action_saturation': raw_action_saturation.detach(),
            'mean_charge_kw': torch.mean(charge_limit_kw, dim=1).detach(),
            'mean_discharge_kw': torch.mean(discharge_limit_kw, dim=1).detach(),
            'action_delta_mean': torch.mean(torch.abs(a_safe - a_raw), dim=1).detach(),
            'raw_action_norm': raw_action_norm.detach(),
            'safe_action_norm': safe_action_norm.detach(),
            'mean_abs_safe_raw': mean_abs_safe_raw.detach(),
            'v_dir_norm': torch.norm(voltage_dir, dim=1).detach(),
            'v_dir_min': voltage_dir.min(dim=1).values.detach(),
            'v_dir_max': voltage_dir.max(dim=1).values.detach(),
            'base_voltage_min': base_voltage.min(dim=1).values.detach(),
            'base_voltage_max': base_voltage.max(dim=1).values.detach(),
            'v_pred_raw_min': v_pred_raw.min(dim=1).values.detach(),
            'v_pred_raw_max': v_pred_raw.max(dim=1).values.detach(),
            'p_bus_norm': torch.norm(p_bus_kw, dim=1).detach(),
            'p_bus_min': p_bus_kw.min(dim=1).values.detach(),
            'p_bus_max': p_bus_kw.max(dim=1).values.detach(),
            'active_upper_count': active_upper_count.detach(),
            'active_lower_count': active_lower_count.detach(),
            # NEW: repair + constraint reduction metrics
            'repair_action_norm': repair_action_norm.detach(),
            'repair_active_rate': repair_active_rate.detach(),
            'active_bus_count': active_bus_count.detach(),
            'total_buses': torch.full_like(active_bus_count, float(total_buses)),
            'constraint_reduction_ratio': constraint_reduction_ratio.detach(),
            'base_over_voltage_count': (base_voltage > self.vmax).sum(dim=1).float().detach(),
            'base_under_voltage_count': (base_voltage < self.vmin).sum(dim=1).float().detach(),
            # VSDG metrics
            'vsdg_active': vsdg_active.detach(),
            'vsdg_action_norm': torch.norm(vsdg_action, dim=1).detach(),
            'vsdg_discharge_ratio': vsdg_active.detach(),
            'safe_discharge_ratio': (a_safe < -self.eps).float().mean(dim=1).detach(),
        }
        return a_safe, cert


def _build_ray_cbf_layer(env, args):
    cache = getattr(env, '_ray_cbf_cache', None)
    cache_key = (
        int(np.prod(env.action_space.shape)),
        int(_safe_env_attr(env, 'grid').net.nb),
        int(len(_safe_env_attr(env, 'charging_stations', []))),
        bool(getattr(args, 'enable_ray_cbf', bool(getattr(args, 'enable_qp_guard', True)))),
        float(getattr(args, 'ray_cbf_vmin', getattr(args, 'qp_guard_vmin', 0.95))),
        float(getattr(args, 'ray_cbf_vmax', getattr(args, 'qp_guard_vmax', 1.05))),
        float(getattr(args, 'ray_cbf_margin', 0.0)),
        float(getattr(args, 'ray_cbf_tau', 0.99)),
        bool(getattr(args, 'ray_cbf_allow_discharge', getattr(args, 'safety_allow_discharge', False))),
        int(getattr(args, 'ray_cbf_topk_buses', 33)),
        float(getattr(args, 'ray_cbf_active_constraint_ratio', 1.0)),
        float(getattr(args, 'ray_cbf_repair_strength', 0.0)),
        float(getattr(args, 'ray_cbf_repair_clip', 0.2)),
    )
    if cache is not None and getattr(cache, 'key', None) == cache_key:
        return cache.layer

    grid = _safe_env_attr(env, 'grid', None)
    if grid is None:
        return None

    grid_net = getattr(grid, 'net', None)
    if grid_net is None:
        return None

    k_raw = getattr(grid_net, '_K_', None)
    l_raw = getattr(grid_net, '_L_', None)
    if k_raw is None or l_raw is None:
        return None

    k_mat = np.asarray(k_raw)
    l_vec = np.asarray(l_raw).reshape(-1)
    if np.iscomplexobj(k_mat):
        k_mat = k_mat.real
    if np.iscomplexobj(l_vec):
        l_vec = l_vec.real
    k_mat = k_mat.astype(np.float32)
    l_vec = l_vec.astype(np.float32)

    charging_stations = _safe_env_attr(env, 'charging_stations', None)
    if charging_stations is None:
        return None

    port_to_bus = []
    port_charge_kw = []
    port_discharge_kw = []
    port_battery_capacity = []
    port_min_battery_capacity = []
    station_rows = []
    station_port_matrix = []
    port_index = 0
    timescale_hours = float(_safe_env_attr(env, 'timescale', 15.0)) / 60.0
    timescale_hours = max(timescale_hours, 1e-6)
    default_battery_capacity = float(getattr(args, 'ray_cbf_battery_capacity', 50.0))
    default_min_battery_capacity = float(getattr(args, 'ray_cbf_min_battery_capacity', 10.0))

    for cs in charging_stations:
        cs_bus = int(getattr(cs, 'connected_bus', -1))
        if cs_bus >= int(grid_net.nb) and (cs_bus - 1) >= 0:
            cs_bus -= 1
        if cs_bus < 0 or cs_bus >= int(grid_net.nb):
            return None

        voltage = float(getattr(cs, 'voltage', 230.0))
        phases = max(1.0, float(getattr(cs, 'phases', 1.0)))
        station_charge_kw = max(0.0, float(getattr(cs, 'max_charge_current', 0.0))) * voltage * np.sqrt(phases) / 1000.0
        station_discharge_kw = max(0.0, abs(float(getattr(cs, 'max_discharge_current', 0.0)))) * voltage * np.sqrt(phases) / 1000.0

        row = []
        for ev in getattr(cs, 'evs_connected', []):
            port_to_bus.append(cs_bus)
            row.append(port_index)
            if ev is None:
                port_charge_kw.append(0.0)
                port_discharge_kw.append(0.0)
                port_battery_capacity.append(default_battery_capacity)
                port_min_battery_capacity.append(default_min_battery_capacity)
            else:
                ev_battery_capacity = float(getattr(ev, 'battery_capacity', default_battery_capacity))
                ev_min_battery_capacity = float(getattr(ev, 'min_battery_capacity', default_min_battery_capacity))
                ev_max_charge_kw = float(getattr(ev, 'max_ac_charge_power', station_charge_kw))
                ev_max_discharge_kw = abs(float(getattr(ev, 'max_discharge_power', 0.0)))
                port_charge_kw.append(min(station_charge_kw, ev_max_charge_kw))
                port_discharge_kw.append(min(station_discharge_kw, ev_max_discharge_kw))
                port_battery_capacity.append(ev_battery_capacity)
                port_min_battery_capacity.append(ev_min_battery_capacity)
            port_index += 1
        station_port_matrix.append(row)

    port_to_bus = np.asarray(port_to_bus, dtype=np.int64)
    if port_to_bus.size == 0:
        return None

    n_ports = int(port_to_bus.size)
    n_bus = int(k_mat.shape[1])
    if n_ports != int(np.prod(env.action_space.shape)):
        return None

    bus_action_matrix = np.zeros((n_bus, n_ports), dtype=np.float32)
    for idx, bus in enumerate(port_to_bus):
        bus_action_matrix[int(bus), idx] = 1.0

    station_port_matrix_dense = np.zeros((len(station_port_matrix), n_ports), dtype=np.float32)
    for station_idx, members in enumerate(station_port_matrix):
        for member_idx in members:
            station_port_matrix_dense[station_idx, member_idx] = 1.0

    state_prefix_len = 6 + 2 * max(0, int(n_bus) - 1)
    s_base = float(getattr(grid_net, 's_base', 1000.0))
    vmin = float(getattr(args, 'ray_cbf_vmin', getattr(args, 'qp_guard_vmin', 0.95)))
    vmax = float(getattr(args, 'ray_cbf_vmax', getattr(args, 'qp_guard_vmax', 1.05)))
    margin = max(0.0, float(getattr(args, 'ray_cbf_margin', 0.0)))
    vmin_eff = vmin + margin
    vmax_eff = vmax - margin
    if vmin_eff >= vmax_eff:
        vmin_eff = vmin
        vmax_eff = vmax
        if not bool(getattr(env, '_ray_cbf_margin_warned', False)):
            print('[RayCBF][WARN] ray_cbf_margin too large; using original vmin/vmax.')
            setattr(env, '_ray_cbf_margin_warned', True)

    layer = RayCBFSafetyLayer(
        port_to_bus=port_to_bus,
        station_port_matrix=station_port_matrix_dense,
        port_charge_kw=port_charge_kw,
        port_discharge_kw=port_discharge_kw,
        port_battery_capacity=port_battery_capacity,
        port_min_battery_capacity=port_min_battery_capacity,
        bus_action_matrix=bus_action_matrix,
        voltage_sensitivity=k_mat,
        voltage_offset=l_vec,
        s_base=s_base,
        topk_buses=getattr(args, 'ray_cbf_topk_buses', None),
        active_constraint_ratio=float(getattr(args, 'ray_cbf_active_constraint_ratio', 1.0)),
        repair_strength=float(getattr(args, 'ray_cbf_repair_strength', 0.0)),
        repair_clip=float(getattr(args, 'ray_cbf_repair_clip', 0.2)),
        repair_margin=float(getattr(args, 'ray_cbf_repair_margin', 0.01)),
        enable_uv_rescue=bool(getattr(args, 'enable_uv_rescue', False)),
        uv_rescue_strength=float(getattr(args, 'uv_rescue_strength', 1.0)),
        uv_rescue_clip=float(getattr(args, 'uv_rescue_clip', 0.3)),
        state_prefix_len=state_prefix_len,
        timescale_hours=timescale_hours,
        vmin=float(vmin_eff),
        vmax=float(vmax_eff),
        tau=float(getattr(args, 'ray_cbf_tau', 0.99)),
        allow_discharge=bool(getattr(args, 'ray_cbf_allow_discharge', getattr(args, 'safety_allow_discharge', False))),
    )
    cache = type('RayCBFEnvCache', (), {})()
    cache.key = cache_key
    cache.layer = layer
    setattr(env, '_ray_cbf_cache', cache)
    return layer


def apply_ray_cbf_projection(env, state, env_action, args):
    """Pure tensor, solver-free action projection with a Ray-CBF safety layer."""
    if not bool(getattr(args, 'enable_ray_cbf', bool(getattr(args, 'enable_qp_guard', True)))):
        return np.asarray(env_action, dtype=np.float64).reshape(-1)

    action = np.asarray(env_action, dtype=np.float64).reshape(-1)
    if action.size == 0:
        return action

    layer = _build_ray_cbf_layer(env, args)
    if layer is None:
        return action

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    layer = layer.to(device)
    layer.eval()

    with torch.no_grad():
        state_t = torch.as_tensor(np.asarray(state, dtype=np.float32), device=device)
        action_t = torch.as_tensor(action, dtype=torch.float32, device=device)
        safe_t, cert = layer(state_t, action_t)
        safe = safe_t.squeeze(0).detach().cpu().numpy().astype(np.float64)

        setattr(
            env,
            '_ray_cbf_last',
            {
                'state': np.asarray(state, dtype=np.float32),
                'raw_action': action.copy(),
                'safe_action': safe.copy(),
                'cert': cert,
                'step': int(_safe_env_attr(env, 'current_step', -1)),
            },
        )

        if cert is not None and isinstance(cert, dict) and 'backup_feasible' in cert:
            try:
                backup_feasible = bool(cert['backup_feasible'].cpu().numpy().reshape(-1)[0])
            except Exception:
                backup_feasible = True
            if not backup_feasible:
                current_step = int(_safe_env_attr(env, 'current_step', -1))
                last_warn = getattr(env, '_ray_cbf_last_backup_warn_step', None)
                if last_warn != current_step:
                    print('[RayCBF][WARN] backup action infeasible: zero action violates voltage bounds.')
                    setattr(env, '_ray_cbf_last_backup_warn_step', current_step)

    return np.clip(safe, -1.0, 1.0)


def apply_qp_guard_projection(env, state, env_action, args):
    """Backward-compatible alias for the removed QP guard path."""
    return apply_ray_cbf_projection(env, state, env_action, args)


def _ray_cbf_compute_voltage(layer, state, action):
    device = layer.port_to_bus.device
    state_t = torch.as_tensor(np.asarray(state, dtype=np.float32), device=device)
    action_t = torch.as_tensor(np.asarray(action, dtype=np.float32), device=device)
    state_t = layer._ensure_batch(state_t)
    action_t = layer._ensure_batch(action_t)

    current_capacity = layer._parse_state(state_t)
    if current_capacity is None:
        return None

    port_charge_kw = layer.port_charge_kw.unsqueeze(0).expand_as(current_capacity)
    port_discharge_kw = layer.port_discharge_kw.unsqueeze(0).expand_as(current_capacity)
    port_battery_capacity = layer.port_battery_capacity.unsqueeze(0).expand_as(current_capacity)
    port_min_battery_capacity = layer.port_min_battery_capacity.unsqueeze(0).expand_as(current_capacity)

    charge_headroom_kw = torch.clamp(
        (port_battery_capacity - current_capacity) / max(layer.timescale_hours, layer.eps), min=0.0
    )
    discharge_headroom_kw = torch.clamp(
        (current_capacity - port_min_battery_capacity) / max(layer.timescale_hours, layer.eps), min=0.0
    )

    charge_limit_kw = torch.minimum(port_charge_kw, charge_headroom_kw)
    if layer.allow_discharge:
        discharge_limit_kw = torch.minimum(port_discharge_kw, discharge_headroom_kw)
    else:
        discharge_limit_kw = torch.zeros_like(charge_limit_kw)

    direction_scale_kw = torch.where(action_t >= 0.0, charge_limit_kw, discharge_limit_kw)
    p_dir_kw = direction_scale_kw * action_t
    p_dir_pu = p_dir_kw / layer.s_base
    bus_injection_pu = torch.matmul(p_dir_pu, layer.bus_action_matrix.t())
    voltage_dir = torch.matmul(bus_injection_pu, layer.voltage_sensitivity.t())
    base_voltage = layer.voltage_offset.unsqueeze(0).expand_as(voltage_dir)
    base_power = layer._parse_base_power(state_t)
    if base_power is not None and base_power.shape[1] == layer.voltage_sensitivity.shape[1]:
        base_power_pu = base_power / layer.s_base
        base_voltage = base_voltage + torch.matmul(base_power_pu, layer.voltage_sensitivity.t())
    v_pred = base_voltage + voltage_dir

    return {
        'p_dir_kw': p_dir_kw.detach().cpu().numpy(),
        'p_bus_kw': (bus_injection_pu * layer.s_base).detach().cpu().numpy(),
        'voltage_dir': voltage_dir.detach().cpu().numpy(),
        'base_voltage': base_voltage.detach().cpu().numpy(),
        'v_pred': v_pred.detach().cpu().numpy(),
    }


def _ray_cbf_debug_voltage(env, args, label, state, raw_action, safe_action, final_action):
    if not bool(getattr(args, 'ray_cbf_debug_voltage', False)):
        return

    layer = _build_ray_cbf_layer(env, args)
    if layer is None:
        print(f"[RayCBFDebug] {label} | layer unavailable")
        return

    info_raw = _ray_cbf_compute_voltage(layer, state, raw_action)
    info_safe = _ray_cbf_compute_voltage(layer, state, safe_action)
    info_final = _ray_cbf_compute_voltage(layer, state, final_action)

    node_voltage = _safe_env_attr(env, 'node_voltage', None)
    env_v = None
    if node_voltage is not None:
        v = np.asarray(node_voltage)
        if v.ndim == 2 and v.shape[1] > 0:
            step_idx = int(np.clip(int(_safe_env_attr(env, 'current_step', 0)) - 1, 0, v.shape[1] - 1))
            env_v = v[:, step_idx]

    vmin = float(getattr(args, 'ray_cbf_vmin', getattr(args, 'qp_guard_vmin', 0.95)))
    vmax = float(getattr(args, 'ray_cbf_vmax', getattr(args, 'qp_guard_vmax', 1.05)))

    def _violation_counts(v_arr):
        if v_arr is None:
            return None
        v_flat = np.asarray(v_arr).reshape(-1)
        upper = np.maximum(v_flat - vmax, 0.0)
        lower = np.maximum(vmin - v_flat, 0.0)
        violation = np.maximum(upper, lower)
        return int(np.sum(violation > 0.0)), float(np.max(violation)) if violation.size else 0.0

    def _align_env_pred(v_pred):
        if env_v is None or v_pred is None:
            return None, None
        pred = np.asarray(v_pred).reshape(-1)
        env_flat = np.asarray(env_v).reshape(-1)
        if pred.shape[0] == env_flat.shape[0] - 1:
            env_flat = env_flat[1:]
        elif pred.shape[0] != env_flat.shape[0]:
            return None, None
        return pred, env_flat

    raw_counts = _violation_counts(info_raw['v_pred'] if info_raw else None)
    safe_counts = _violation_counts(info_safe['v_pred'] if info_safe else None)
    final_counts = _violation_counts(info_final['v_pred'] if info_final else None)
    env_counts = _violation_counts(env_v)

    last_cert = getattr(env, '_ray_cbf_last', {}).get('cert', None)
    lambda_mean = float('nan')
    shield_active = float('nan')
    if isinstance(last_cert, dict) and 'lambda' in last_cert:
        try:
            lambda_vals = last_cert['lambda'].detach().cpu().numpy().reshape(-1)
            lambda_mean = float(np.mean(lambda_vals))
            shield_active = float(np.mean(lambda_vals < 0.999))
        except Exception:
            pass

    print(f"[RayCBFDebug] {label} | step={int(_safe_env_attr(env, 'current_step', -1))}")
    print(
        f"  lambda_mean={lambda_mean:.6f} shield_active={shield_active:.6f} "
        f"raw_norm={np.linalg.norm(np.asarray(raw_action)):.6f} "
        f"safe_norm={np.linalg.norm(np.asarray(safe_action)):.6f} "
        f"final_norm={np.linalg.norm(np.asarray(final_action)):.6f} "
        f"mean_abs_safe_raw={np.mean(np.abs(np.asarray(safe_action) - np.asarray(raw_action))):.6f} "
        f"mean_abs_final_safe={np.mean(np.abs(np.asarray(final_action) - np.asarray(safe_action))):.6f}"
    )

    if isinstance(last_cert, dict):
        active_upper = last_cert.get('active_upper_count', None)
        active_lower = last_cert.get('active_lower_count', None)
        ratio_min_source = last_cert.get('ratio_min_source', None)
        if active_upper is not None and active_lower is not None:
            try:
                au = int(active_upper.detach().cpu().numpy().reshape(-1)[0])
                al = int(active_lower.detach().cpu().numpy().reshape(-1)[0])
                print(f"  active_upper_count={au} active_lower_count={al}")
            except Exception:
                pass
        if ratio_min_source is not None:
            try:
                idx = int(ratio_min_source.detach().cpu().numpy().reshape(-1)[0])
                source_map = {
                    0: 'bias',
                    1: 'upper',
                    2: 'lower',
                    3: 'station_pos',
                    4: 'station_neg',
                    5: 'soc',
                }
                print(f"  min_ratio_source={source_map.get(idx, 'unknown')}")
            except Exception:
                pass

    if info_final is not None:
        k_mat = layer.voltage_sensitivity.detach().cpu().numpy()
        l_vec = layer.voltage_offset.detach().cpu().numpy().reshape(-1)
        p_dir = info_final['p_dir_kw']
        p_bus = info_final['p_bus_kw']
        v_dir = info_final['voltage_dir']
        print(
            f"  K_norm={np.linalg.norm(k_mat):.6f} K_abs_max={np.max(np.abs(k_mat)):.6f} "
            f"L_min={np.min(l_vec):.6f} L_max={np.max(l_vec):.6f}"
        )
        print(
            f"  P_dir_norm={np.linalg.norm(p_dir):.6f} P_dir_min={np.min(p_dir):.6f} P_dir_max={np.max(p_dir):.6f} "
            f"P_bus_norm={np.linalg.norm(p_bus):.6f} P_bus_min={np.min(p_bus):.6f} P_bus_max={np.max(p_bus):.6f} "
            f"V_dir_norm={np.linalg.norm(v_dir):.6f} V_dir_min={np.min(v_dir):.6f} V_dir_max={np.max(v_dir):.6f}"
        )

    if raw_counts is not None:
        print(f"  pred_raw_violation_count={raw_counts[0]} pred_raw_max={raw_counts[1]:.6f}")
    if safe_counts is not None:
        print(f"  pred_safe_violation_count={safe_counts[0]} pred_safe_max={safe_counts[1]:.6f}")
    if final_counts is not None:
        print(f"  pred_final_violation_count={final_counts[0]} pred_final_max={final_counts[1]:.6f}")
    if env_counts is not None:
        print(f"  env_voltage_min={np.min(env_v):.6f} env_voltage_max={np.max(env_v):.6f} env_voltage_violation_count={env_counts[0]}")
        viol_ids = np.where((env_v < vmin) | (env_v > vmax))[0]
        if viol_ids.size:
            viol_list = ",".join([str(int(x)) for x in viol_ids[:10]])
            print(f"  env_voltage_violation_bus_ids={viol_list}")

    pred_final, env_aligned = _align_env_pred(info_final['v_pred'] if info_final else None)
    if pred_final is not None and env_aligned is not None:
        residual = np.abs(env_aligned - pred_final)
        print(
            f"  linear_vs_env_residual_mean={np.mean(residual):.6f} "
            f"linear_vs_env_residual_p95={np.quantile(residual, 0.95):.6f} "
            f"linear_vs_env_residual_p99={np.quantile(residual, 0.99):.6f}"
        )

    if info_final is not None and not bool(getattr(env, '_ray_cbf_inactive_reported', False)):
        p_bus_norm = np.linalg.norm(info_final['p_bus_kw'])
        v_dir_norm = np.linalg.norm(info_final['voltage_dir'])
        if p_bus_norm > 1e-6 and v_dir_norm <= 1e-8:
            print('[RGCBF_INACTIVE_CAUSE] K or port-to-bus mapping ineffective.')
            setattr(env, '_ray_cbf_inactive_reported', True)
        elif raw_counts is not None and raw_counts[0] == 0:
            print('[RGCBF_INACTIVE_CAUSE] Linear voltage model sees no unsafe raw actions.')
            setattr(env, '_ray_cbf_inactive_reported', True)


def compute_final_satisfaction_stats(env):
    try:
        evs = env.get_wrapper_attr('EVs')
    except Exception:
        evs = getattr(env, 'EVs', [])

    sat_values = []
    soc_values = []
    target_soc_values = []
    unmet_energy = []
    unsatisfied = 0
    below_09 = 0
    below_08 = 0
    below_07 = 0

    for ev in evs:
        if ev is None:
            continue
        desired = float(getattr(ev, 'desired_capacity', 0.0))
        current = float(getattr(ev, 'current_capacity', 0.0))
        capacity = max(float(getattr(ev, 'battery_capacity', 1.0)), 1e-6)

        if desired > 0.0:
            unmet = max(0.0, desired - current)
            sat = np.clip(1.0 - unmet / max(desired, 1e-6), 0.0, 1.0)
            if unmet > 1e-6:
                unsatisfied += 1
            if sat < 0.9:
                below_09 += 1
            if sat < 0.8:
                below_08 += 1
            if sat < 0.7:
                below_07 += 1
            unmet_energy.append(unmet)
            sat_values.append(float(sat))
            target_soc_values.append(float(desired / capacity))

        soc_values.append(float(current / capacity))

    return {
        'satisfaction_values': np.asarray(sat_values, dtype=np.float64),
        'soc_values': np.asarray(soc_values, dtype=np.float64),
        'target_soc_values': np.asarray(target_soc_values, dtype=np.float64),
        'mean_unmet_energy': float(np.mean(unmet_energy)) if unmet_energy else 0.0,
        'total_unmet_energy': float(np.sum(unmet_energy)) if unmet_energy else 0.0,
        'unsatisfied_count': int(unsatisfied),
        'below_09_count': int(below_09),
        'below_08_count': int(below_08),
        'below_07_count': int(below_07),
    }


def get_ray_cbf_safety_layer(env, args):
    """Return the cached Ray-CBF safety layer if it can be constructed."""
    return _build_ray_cbf_layer(env, args)


def step_with_prepared_action(env, env_action, args):
    if getattr(args, 'enable_cluster_aggregation', False) and hasattr(env, 'step_with_env_action'):
        return env.step_with_env_action(env_action)
    return env.step(env_action)


def configure_reward_satisfaction_scale(env, args):
    setattr(env, 'reward_satisfaction_scale', float(getattr(args, 'reward_satisfaction_scale', 1.0)))
    setattr(env, 'voltage_penalty_weight', float(getattr(args, 'voltage_penalty_weight', 5000.0)))
    setattr(env, 'enable_profit_floor', bool(getattr(args, 'enable_profit_floor', False)))
    setattr(env, 'profit_floor_value', float(getattr(args, 'profit_floor_value', -2379.43)))
    return env


def get_total_cycling_degradation(env):
    """
    Return total cycling degradation (% points) over all EVs currently tracked by env.
    Uses env-side true degradation model (not throughput proxy).
    """
    try:
        evs = env.get_wrapper_attr('EVs')
    except Exception:
        evs = getattr(env, 'EVs', [])

    total_cycling = 0.0
    for ev in evs:
        if ev is None:
            continue
        try:
            deg = ev.get_battery_degradation()
            total_cycling += float(np.asarray(deg).reshape(-1)[1])
        except Exception:
            continue
    return float(total_cycling)


def battery_health_action_shield(env, action, args):
    """
    Rule-based train-script shield:
    block per-EV discharge when estimated degradation cost exceeds expected discharge revenue.
    """
    if not getattr(args, 'enable_battery_health', False):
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
            soc_risk = max(0.0, (float(args.bh_soc_floor) - soc) / max(float(args.bh_soc_floor), 1e-6))

            remaining_steps = max(int(ev.time_of_departure) - current_step, 0)
            energy_gap = max(0.0, float(ev.desired_capacity) - float(ev.current_capacity))
            dep_risk = 1.0 if (remaining_steps <= int(args.bh_departure_guard_steps) and energy_gap > 0.0) else 0.0

            deg_multiplier = 1.0 + float(args.bh_soc_risk_coeff) * soc_risk + \
                float(args.bh_departure_risk_coeff) * dep_risk

            health_cost = expected_discharge_kwh * float(args.bh_deg_cost_per_kwh) * deg_multiplier

            if getattr(args, 'bh_enable_shield', False) and \
               health_cost > expected_revenue * (1.0 + float(args.bh_profit_margin)):
                flat[idx] = 0.0
                blocked_discharge += 1
                step_health_cost += health_cost
                continue

            step_health_cost += health_cost

    return flat.reshape(original.shape), step_health_cost, blocked_discharge, discharge_candidates


def apply_degradation_reward_shaping(env, reward, done, stats, args, prev_cycling_deg=None, deg_weight=1.0):
    """
    Train.py-only reward shaping for battery degradation.
    Why here: avoids touching env/algorithms while letting you trade profit vs SOH.
    """
    shaped_reward = reward
    step_cycling_delta = 0.0
    step_cycling_penalty = 0.0

    # (0) Exact dense term: penalize true per-step cycling degradation delta from EV model.
    if args.deg_step_cycling_lambda != 0.0 and prev_cycling_deg is not None:
        try:
            curr_cycling_deg = get_total_cycling_degradation(env)
            step_cycling_delta = max(0.0, float(curr_cycling_deg) - float(prev_cycling_deg))
            step_cycling_penalty = float(deg_weight) * float(args.deg_step_cycling_lambda) * step_cycling_delta
            shaped_reward -= step_cycling_penalty
        except Exception:
            # Keep backward compatibility if env internals are unavailable.
            pass

    # (1) Dense proxy: penalize energy throughput to discourage rapid charge/discharge cycling.
    if args.deg_throughput_lambda != 0.0:
        try:
            step_idx = env.get_wrapper_attr('current_step') - 1
            timescale_min = float(env.get_wrapper_attr('timescale'))
            p_kw = float(env.get_wrapper_attr('current_power_usage')[step_idx])
            throughput_kwh = abs(p_kw) * (timescale_min / 60.0)
            shaped_reward -= args.deg_throughput_lambda * throughput_kwh
        except Exception:
            # If an attribute is missing (custom wrappers), silently skip to preserve backward compatibility.
            pass

    # (2) Terminal penalty: use environment's own degradation accounting at episode end.
    if done and args.deg_terminal_lambda != 0.0 and isinstance(stats, dict):
        key = {
            'total': 'battery_degradation',
            'cycling': 'battery_degradation_cycling',
            'calendar': 'battery_degradation_calendar',
        }[args.deg_use]
        if key in stats:
            deg_pct_points = float(stats.get(key, 0.0))

            # Optional monetization: convert "%-points capacity loss" into EUR using battery cost.
            # If battery_eur_per_kwh==0, we keep the penalty in raw %-points to avoid assumptions.
            if args.battery_eur_per_kwh and args.battery_eur_per_kwh > 0:
                battery_cost_eur = float(args.battery_kwh) * float(args.battery_eur_per_kwh)
                eur_per_pct_point = battery_cost_eur / 100.0
                shaped_reward -= float(deg_weight) * args.deg_terminal_lambda * eur_per_pct_point * deg_pct_points
            else:
                shaped_reward -= float(deg_weight) * args.deg_terminal_lambda * deg_pct_points

    return shaped_reward, step_cycling_delta, step_cycling_penalty


def get_curriculum_weights(global_step, args):
    """
    Three-stage curriculum schedule for non-invasive reward shaping.

    Stage 1: [0, stage1_end)           -> volt=0.0, deg=0.0
    Stage 2: [stage1_end, stage2_end)   -> volt ramps 0.0 -> 1.0, deg=0.0
    Stage 3: [stage2_end, total_steps]  -> volt=1.0, deg ramps 0.0 -> 1.0
    """
    if not getattr(args, 'enable_curriculum_learning', False):
        return 1, 0.0, 0.0

    stage1_end = int(getattr(args, 'curriculum_stage1_end', 150_000))
    stage2_end = int(getattr(args, 'curriculum_stage2_end', 350_000))
    total_steps = int(getattr(args, 'curriculum_total_steps', 500_000))

    stage1_end = max(0, stage1_end)
    stage2_end = max(stage1_end + 1, stage2_end)
    total_steps = max(stage2_end + 1, total_steps)

    step = max(0, int(global_step))
    if step < stage1_end:
        return 1, 0.0, 0.0

    if step < stage2_end:
        ramp = (step - stage1_end) / max(1, stage2_end - stage1_end)
        return 2, float(np.clip(ramp, 0.0, 1.0)), 0.0

    ramp = (step - stage2_end) / max(1, total_steps - stage2_end)
    return 3, 1.0, float(np.clip(ramp, 0.0, 1.0))


def _safe_env_attr(env, name, default=None):
    try:
        return env.get_wrapper_attr(name)
    except Exception:
        return getattr(env, name, default)


def get_step_voltage_violation_signal(env):
    """
    Compute normalized per-step voltage violation severity from env internals.
    This is available every step (unlike terminal statistics in info dict).
    """
    node_voltage = _safe_env_attr(env, 'node_voltage', None)
    if node_voltage is None:
        return 0.0

    try:
        v = np.asarray(node_voltage)
        if v.ndim == 2:
            current_step = int(_safe_env_attr(env, 'current_step', 0))
            step_idx = int(np.clip(current_step - 1, 0, v.shape[1] - 1))
            vm = v[:, step_idx]
        else:
            vm = v.reshape(-1)

        # Positive magnitude outside the [0.95, 1.05] p.u. band.
        raw_violation = np.maximum(np.abs(1.0 - vm) - 0.05, 0.0)
        if raw_violation.size == 0:
            return 0.0

        # Normalize by 0.05 p.u. and average over nodes.
        violation_norm = np.clip(raw_violation / 0.05, 0.0, 1.0)
        return float(np.mean(violation_norm))
    except Exception:
        return 0.0


def get_ac_pf_spotcheck_stats(env, args):
    if not bool(getattr(args, 'enable_ac_pf_spotcheck', False)):
        return None

    grid = _safe_env_attr(env, 'grid', None)
    if grid is None:
        return None

    if getattr(grid, 'algorithm', None) != 'PandaPower':
        return None

    node_voltage = _safe_env_attr(env, 'node_voltage', None)
    if node_voltage is None:
        return None

    v = np.asarray(node_voltage)
    if v.ndim != 2 or v.shape[1] == 0:
        return None

    current_step = int(_safe_env_attr(env, 'current_step', 0))
    sample_every = int(max(1, getattr(args, 'ac_pf_sample_every', 1)))
    if current_step % sample_every != 0:
        return None
    step_idx = int(np.clip(current_step - 1, 0, v.shape[1] - 1))
    vm = v[:, step_idx]

    vmin = float(getattr(args, 'ray_cbf_vmin', getattr(args, 'qp_guard_vmin', 0.95)))
    vmax = float(getattr(args, 'ray_cbf_vmax', getattr(args, 'qp_guard_vmax', 1.05)))

    upper = np.maximum(vm - vmax, 0.0)
    lower = np.maximum(vmin - vm, 0.0)
    violation = np.maximum(upper, lower)

    ac_violation_count = int(np.sum(violation > 0.0))
    ac_violation_max = float(np.max(violation)) if violation.size else 0.0

    linear_mean = float('nan')
    linear_p95 = float('nan')
    linear_p99 = float('nan')
    linear_residuals = None

    k_raw = getattr(getattr(grid, 'net', None), '_K_', None)
    l_raw = getattr(getattr(grid, 'net', None), '_L_', None)
    ev_power = _safe_env_attr(env, 'node_ev_power', None)
    if k_raw is not None and l_raw is not None and ev_power is not None:
        k_mat = np.asarray(k_raw)
        l_vec = np.asarray(l_raw).reshape(-1)
        if np.iscomplexobj(k_mat):
            k_mat = k_mat.real
        if np.iscomplexobj(l_vec):
            l_vec = l_vec.real

        ev_power = np.asarray(ev_power)
        if ev_power.ndim == 2:
            ev_step = ev_power[:, step_idx]
        else:
            ev_step = ev_power.reshape(-1)

        if k_mat.shape[1] == ev_step.shape[0] - 1:
            ev_step = ev_step[1:]
        elif k_mat.shape[1] != ev_step.shape[0]:
            ev_step = None

        if ev_step is not None:
            v_lin = k_mat @ ev_step + l_vec
            if v_lin.shape[0] == vm.shape[0] - 1:
                vm_use = vm[1:]
            elif v_lin.shape[0] == vm.shape[0]:
                vm_use = vm
            else:
                vm_use = None

            if vm_use is not None:
                residual = np.abs(vm_use - v_lin)
                if residual.size:
                    linear_residuals = residual
                    linear_mean = float(np.mean(residual))
                    linear_p95 = float(np.quantile(residual, 0.95))
                    linear_p99 = float(np.quantile(residual, 0.99))

    return {
        'ac_violation_count': ac_violation_count,
        'ac_violation_max': ac_violation_max,
        'ac_linear_residual_mean': linear_mean,
        'ac_linear_residual_p95': linear_p95,
        'ac_linear_residual_p99': linear_p99,
        'ac_linear_residuals': linear_residuals,
    }


def apply_curriculum_voltage_shaping(reward, stats, volt_weight, env, args):
    """
    Add a lightweight, non-invasive voltage penalty proxy on top of the base reward.
    This keeps reward.py untouched while allowing staged voltage pressure.
    """
    if volt_weight <= 0.0:
        return reward, 0.0

    # Prefer true per-step physical signal from env; info stats are terminal-only in EV2Gym.
    voltage_signal = get_step_voltage_violation_signal(env)
    if voltage_signal <= 0.0 and isinstance(stats, dict):
        voltage_signal = float(stats.get('voltage_violation_counter_per_step', 0.0))

    penalty_scale = float(getattr(args, 'curriculum_voltage_penalty_scale', 200.0))

    curriculum_voltage_penalty = float(volt_weight) * penalty_scale * voltage_signal
    return reward - curriculum_voltage_penalty, curriculum_voltage_penalty


def eval_policy(policy,
                args,
                eval_config,
                config_file=None,
                ):

    def _build_eval_env(replay_path):
        eval_env = EV2Gym(
            config_file=config_file,
            load_from_replay_path=replay_path,
            state_function=eval_config['state_function'],
            reward_function=eval_config['reward_function'],
        )
        configure_reward_satisfaction_scale(eval_env, args)

        if args.discrete_actions == 3:
            eval_env = ThreeStep_Action(eval_env)
        elif args.discrete_actions == 2:
            eval_env = TwoStep_Action(eval_env)

        eval_env = maybe_wrap_cluster_env(eval_env, args)
        eval_env = maybe_wrap_risk_aware_obs_env(eval_env, args)
        return eval_env

    eval_episodes = len(eval_config['eval_replays'])

    avg_reward = 0.
    bh_eval_cost_raw = 0.0
    bh_eval_penalty_weighted = 0.0
    bh_eval_blocked = 0
    bh_eval_candidates = 0
    ac_violation_counts = []
    ac_violation_maxes = []
    ac_linear_residuals = []
    stats_list = []
    sat_values_all = []
    soc_values_all = []
    target_soc_values_all = []
    unsatisfied_counts = []
    below_09_counts = []
    below_08_counts = []
    below_07_counts = []
    mean_unmet_energy = []
    total_unmet_energy = []
    departure_unmet_energy_total = []
    connected_ev_counts = []
    power_traj_all = []
    baseline_stats_list = []
    baseline_meta = {}

    for replay in tqdm(eval_config['eval_replays']):
        # Support both filename entries and already-resolved replay paths.
        if isinstance(replay, str) and os.path.isfile(replay):
            replay = replay
        else:
            replay = os.path.join(eval_config["eval_path"], str(replay))
        eval_env = _build_eval_env(replay)

        state, _ = eval_env.reset()
        done = False
        while not done:
            action = policy.select_action(state, evaluate=True)
            action = np.asarray(action, dtype=np.float64).reshape(-1)
            expected_dim = int(np.prod(eval_env.action_space.shape))
            if action.size != expected_dim:
                raise ValueError(
                    f"Invalid action size in eval: got {action.size}, expected {expected_dim}, policy={args.policy}"
                )

            state_pre = state
            env_action = prepare_env_action(eval_env, action, args)
            raw_env_action = env_action.copy()
            env_action, bh_cost, bh_blocked, bh_candidates = battery_health_action_shield(eval_env, env_action, args)
            bh_env_action = np.asarray(env_action, dtype=np.float64).reshape(-1)
            env_action = apply_safety_residual_blend(eval_env, state, env_action, args)
            final_env_action = np.asarray(env_action, dtype=np.float64).reshape(-1)
            prev_cycling_deg = get_total_cycling_degradation(eval_env) if args.deg_step_cycling_lambda != 0.0 else None
            state, reward, done, _, stats = step_with_prepared_action(eval_env, env_action, args)
            reward -= float(args.bh_reward_lambda) * bh_cost
            reward, _, _ = apply_degradation_reward_shaping(
                env=eval_env, reward=reward, done=done, stats=stats, args=args,
                prev_cycling_deg=prev_cycling_deg)
            avg_reward += reward
            bh_eval_cost_raw += float(bh_cost)
            bh_eval_penalty_weighted += float(args.bh_reward_lambda) * float(bh_cost)
            bh_eval_blocked += int(bh_blocked)
            bh_eval_candidates += int(bh_candidates)

            if bool(getattr(args, 'ray_cbf_debug_voltage', False)):
                debug_steps = int(max(1, getattr(args, 'ray_cbf_debug_steps', 20)))
                step_idx = int(_safe_env_attr(eval_env, 'current_step', 0))
                node_voltage = _safe_env_attr(eval_env, 'node_voltage', None)
                has_violation = False
                if node_voltage is not None:
                    v = np.asarray(node_voltage)
                    if v.ndim == 2 and v.shape[1] > 0:
                        v_step = v[:, max(0, min(step_idx - 1, v.shape[1] - 1))]
                        vmin = float(getattr(args, 'ray_cbf_vmin', getattr(args, 'qp_guard_vmin', 0.95)))
                        vmax = float(getattr(args, 'ray_cbf_vmax', getattr(args, 'qp_guard_vmax', 1.05)))
                        has_violation = bool(np.any((v_step < vmin) | (v_step > vmax)))

                first_violation = has_violation and not bool(getattr(eval_env, '_ray_cbf_debug_violation_logged', False))
                if step_idx <= debug_steps or first_violation:
                    last_safe = getattr(eval_env, '_ray_cbf_last', {}).get('safe_action', final_env_action)
                    _ray_cbf_debug_voltage(
                        eval_env,
                        args,
                        label="eval",
                        state=state_pre,
                        raw_action=raw_env_action,
                        safe_action=last_safe,
                        final_action=final_env_action,
                    )
                if first_violation:
                    setattr(eval_env, '_ray_cbf_debug_violation_logged', True)

            ac_stats = get_ac_pf_spotcheck_stats(eval_env, args)
            if ac_stats is not None:
                ac_violation_counts.append(ac_stats['ac_violation_count'])
                ac_violation_maxes.append(ac_stats['ac_violation_max'])
                residuals = ac_stats.get('ac_linear_residuals', None)
                if residuals is not None:
                    residuals = np.asarray(residuals).reshape(-1)
                    if residuals.size:
                        ac_linear_residuals.append(residuals)

            connected_count = 0
            for cs in getattr(eval_env, 'charging_stations', []):
                for ev in getattr(cs, 'evs_connected', []):
                    if ev is not None:
                        connected_count += 1
            connected_ev_counts.append(float(connected_count))

            step_departure_unmet = 0.0
            for ev in getattr(eval_env, 'departing_evs', []):
                if ev is None:
                    continue
                desired = float(getattr(ev, 'desired_capacity', 0.0))
                current = float(getattr(ev, 'current_capacity', 0.0))
                step_departure_unmet += max(0.0, desired - current)
            departure_unmet_energy_total.append(float(step_departure_unmet))

        # Add under/over voltage split
        node_v = _safe_env_attr(eval_env, 'node_voltage', None)
        if node_v is not None:
            v_flat = np.asarray(node_v).reshape(-1)
            stats['_under_voltage_count'] = float(np.sum(v_flat < 0.95))
            stats['_over_voltage_count'] = float(np.sum(v_flat > 1.05))

        stats_list.append(stats)

        sat_diag = compute_final_satisfaction_stats(eval_env)
        if sat_diag['satisfaction_values'].size:
            sat_values_all.append(sat_diag['satisfaction_values'])
        if sat_diag['soc_values'].size:
            soc_values_all.append(sat_diag['soc_values'])
        if sat_diag['target_soc_values'].size:
            target_soc_values_all.append(sat_diag['target_soc_values'])
        unsatisfied_counts.append(float(sat_diag['unsatisfied_count']))
        below_09_counts.append(float(sat_diag['below_09_count']))
        below_08_counts.append(float(sat_diag['below_08_count']))
        below_07_counts.append(float(sat_diag['below_07_count']))
        mean_unmet_energy.append(float(sat_diag['mean_unmet_energy']))
        total_unmet_energy.append(float(sat_diag['total_unmet_energy']))

        power_series = np.asarray(getattr(eval_env, 'current_power_usage', []), dtype=np.float64).reshape(-1)
        if power_series.size:
            power_traj_all.append(power_series[:int(getattr(eval_env, 'current_step', power_series.size))])

        if bool(getattr(args, 'enable_baseline_voltage_gate', False)):
            baseline_env = _build_eval_env(replay)
            state, _ = baseline_env.reset()
            done = False
            baseline_stats = None
            while not done:
                action = np.zeros(int(np.prod(baseline_env.action_space.shape)), dtype=np.float64)
                env_action = prepare_env_action(baseline_env, action, args)
                state, reward, done, _, baseline_stats = step_with_prepared_action(baseline_env, env_action, args)
            if baseline_stats is None:
                baseline_stats = {}
            baseline_stats_list.append(baseline_stats)

            if not baseline_meta:
                grid = _safe_env_attr(baseline_env, 'grid', None)
                baseline_meta = {
                    'baseline/config': str(config_file),
                    'baseline/seed': int(args.seed),
                    'baseline/episode_length': int(getattr(baseline_env, 'simulation_length', 0)),
                    'baseline/voltage_vmin': float(getattr(args, 'ray_cbf_vmin', getattr(args, 'qp_guard_vmin', 0.95))),
                    'baseline/voltage_vmax': float(getattr(args, 'ray_cbf_vmax', getattr(args, 'qp_guard_vmax', 1.05))),
                    'baseline/grid_algorithm': str(getattr(grid, 'algorithm', 'unknown')),
                }

    keys_to_keep = [
        'total_profits',
        'total_energy_charged',
        'total_energy_discharged',
        'average_user_satisfaction',
        'battery_degradation',
        'battery_degradation_cycling',
        'battery_degradation_calendar',
        # 'min_user_satisfaction',
        'voltage_violation',
        'voltage_violation_counter',
        'voltage_violation_counter_per_step',
        'power_tracker_violation',
    ]

    stats = {}
    for key in stats_list[0].keys():
        if "opt" in key:
            key_name = "opt/" + key.split("opt_")[1]
            if key.split("opt_")[1] not in keys_to_keep:
                continue
        else:
            if key not in keys_to_keep:
                continue
            key_name = "eval/" + key
        stats[key_name] = np.mean([stats_list[i][key]
                                   for i in range(len(stats_list))])

    avg_reward /= eval_episodes

    stats['eval/bh_cost_raw'] = bh_eval_cost_raw / max(1, eval_episodes)
    stats['eval/bh_penalty_weighted'] = bh_eval_penalty_weighted / max(1, eval_episodes)
    stats['eval/bh_block_rate'] = bh_eval_blocked / max(1, bh_eval_candidates)

    if ac_violation_counts:
        stats['eval/ac_voltage_violation_count'] = float(np.sum(ac_violation_counts))
        stats['eval/ac_voltage_max_violation'] = float(np.max(ac_violation_maxes))

    if ac_linear_residuals:
        all_residuals = np.concatenate(ac_linear_residuals)
        stats['eval/ac_linear_residual_mean'] = float(np.mean(all_residuals))
        stats['eval/ac_linear_residual_p95'] = float(np.quantile(all_residuals, 0.95))
        stats['eval/ac_linear_residual_p99'] = float(np.quantile(all_residuals, 0.99))

    if sat_values_all:
        sat_all = np.concatenate(sat_values_all)
        stats['eval/satisfaction_min'] = float(np.min(sat_all))
        stats['eval/satisfaction_p05'] = float(np.quantile(sat_all, 0.05))
        stats['eval/satisfaction_p50'] = float(np.quantile(sat_all, 0.50))
        stats['eval/satisfaction_p95'] = float(np.quantile(sat_all, 0.95))
        stats['eval/satisfaction_std'] = float(np.std(sat_all))
        stats['eval/unsatisfied_user_count_below_0p9'] = float(np.sum(sat_all < 0.9))
        stats['eval/unsatisfied_user_count_below_0p8'] = float(np.sum(sat_all < 0.8))
        stats['eval/unsatisfied_user_count_below_0p7'] = float(np.sum(sat_all < 0.7))

    if soc_values_all:
        soc_all = np.concatenate(soc_values_all)
        stats['eval/final_soc_mean'] = float(np.mean(soc_all))
        stats['eval/final_soc_min'] = float(np.min(soc_all))
        stats['eval/final_soc_p05'] = float(np.quantile(soc_all, 0.05))
        stats['eval/final_soc_p50'] = float(np.quantile(soc_all, 0.50))
        stats['eval/final_soc_p95'] = float(np.quantile(soc_all, 0.95))

    if target_soc_values_all:
        target_soc_all = np.concatenate(target_soc_values_all)
        stats['eval/target_soc_mean'] = float(np.mean(target_soc_all))
        stats['eval/target_soc_min'] = float(np.min(target_soc_all))
        stats['eval/target_soc_p05'] = float(np.quantile(target_soc_all, 0.05))
        stats['eval/target_soc_p50'] = float(np.quantile(target_soc_all, 0.50))
        stats['eval/target_soc_p95'] = float(np.quantile(target_soc_all, 0.95))

    if unsatisfied_counts:
        stats['eval/unsatisfied_user_count'] = float(np.mean(unsatisfied_counts))
    if mean_unmet_energy:
        stats['eval/mean_unmet_energy'] = float(np.mean(mean_unmet_energy))
    if total_unmet_energy:
        stats['eval/unmet_energy_total'] = float(np.sum(total_unmet_energy))
    if departure_unmet_energy_total:
        stats['eval/departure_unmet_energy_total'] = float(np.sum(departure_unmet_energy_total))
        stats['eval/departure_unmet_energy_mean'] = float(np.mean(departure_unmet_energy_total))
    if below_09_counts:
        stats['eval/below_0p9_count'] = float(np.sum(below_09_counts))
        stats['eval/below_0p8_count'] = float(np.sum(below_08_counts))
        stats['eval/below_0p7_count'] = float(np.sum(below_07_counts))
    if connected_ev_counts:
        connected_all = np.asarray(connected_ev_counts, dtype=np.float64)
        stats['eval/connected_ev_count_mean'] = float(np.mean(connected_all))
        stats['eval/connected_ev_count_p95'] = float(np.quantile(connected_all, 0.95))
    if power_traj_all:
        power_all = np.concatenate(power_traj_all)
        timescale_h = float(getattr(eval_env, 'timescale', 60.0)) / 60.0
        charge_power = np.maximum(power_all, 0.0)
        discharge_power = np.minimum(power_all, 0.0)
        stats['eval/total_charge_energy'] = float(np.sum(charge_power) * timescale_h)
        stats['eval/total_discharge_energy'] = float(np.sum(np.abs(discharge_power)) * timescale_h)
        stats['eval/charge_power_mean'] = float(np.mean(charge_power))
        stats['eval/discharge_power_mean'] = float(np.mean(discharge_power))
        stats['eval/charge_power_p95'] = float(np.quantile(charge_power, 0.95))
        stats['eval/discharge_power_p05'] = float(np.quantile(discharge_power, 0.05))

    # Compute total_reward from stats (original baseline-compatible)
    total_reward_pool = []
    for s in stats_list:
        if 'total_reward' in s:
            total_reward_pool.append(s['total_reward'])
    eval_total_reward = float(np.mean(total_reward_pool)) if total_reward_pool else float(avg_reward)

    stats['eval/total_reward'] = eval_total_reward
    stats['eval/original_eval_total_reward'] = eval_total_reward
    stats['eval/episode_return'] = float(avg_reward)

    stats['eval/composite_score'] = (
        float(args.score_w_reward) * float(avg_reward)
        + float(args.score_w_profit) * float(stats.get('eval/total_profits', 0.0))
        + float(args.score_w_satisfaction) * float(stats.get('eval/average_user_satisfaction', 0.0))
        - float(args.score_w_voltage_counter) * float(stats.get('eval/voltage_violation_counter', 0.0))
        - float(args.score_w_deg_total) * float(stats.get('eval/battery_degradation', 0.0))
    )

    print("---------------------------------------")
    print(f"Evaluation over {eval_episodes} episodes: {avg_reward:.3f}")
    print(
        f"Eval reward | total_reward={eval_total_reward:.2f}, episode_return={avg_reward:.3f}")
    print(
        "Eval focus | "
        f"profit={stats.get('eval/total_profits', 0.0):.2f}, "
        f"sat={stats.get('eval/average_user_satisfaction', 0.0):.4f}, "
        f"env_volt_cnt={stats.get('eval/voltage_violation_counter', 0.0):.2f}, "
        f"deg={stats.get('eval/battery_degradation_cycling', 0.0):.6f}, "
        f"bh_block_rate={stats.get('eval/bh_block_rate', 0.0):.4f}, "
        f"score={stats.get('eval/composite_score', 0.0):.3f}"
    )
    print(
        "SAT_DIAG | "
        f"sat_min={stats.get('eval/satisfaction_min', 0.0):.4f}, "
        f"sat_p05={stats.get('eval/satisfaction_p05', 0.0):.4f}, "
        f"sat_p50={stats.get('eval/satisfaction_p50', 0.0):.4f}, "
        f"sat_p95={stats.get('eval/satisfaction_p95', 0.0):.4f}, "
        f"below_0p9={stats.get('eval/below_0p9_count', 0.0):.0f}, "
        f"below_0p8={stats.get('eval/below_0p8_count', 0.0):.0f}, "
        f"below_0p7={stats.get('eval/below_0p7_count', 0.0):.0f}, "
        f"target_soc_mean={stats.get('eval/target_soc_mean', 0.0):.4f}, "
        f"final_soc_mean={stats.get('eval/final_soc_mean', 0.0):.4f}, "
        f"unmet_total={stats.get('eval/unmet_energy_total', 0.0):.4f}, "
        f"departure_unmet_total={stats.get('eval/departure_unmet_energy_total', 0.0):.4f}"
    )
    if 'eval/ac_voltage_violation_count' in stats:
        print(
            "Eval AC | "
            f"ac_cnt={stats.get('eval/ac_voltage_violation_count', 0.0):.2f}, "
            f"ac_max={stats.get('eval/ac_voltage_max_violation', 0.0):.6f}, "
            f"res_mean={stats.get('eval/ac_linear_residual_mean', float('nan')):.6f}, "
            f"res_p95={stats.get('eval/ac_linear_residual_p95', float('nan')):.6f}, "
            f"res_p99={stats.get('eval/ac_linear_residual_p99', float('nan')):.6f}"
        )

    # Compute under/over voltage split from raw env data in eval episodes
    under_total = 0.0
    over_total = 0.0
    for s in stats_list:
        under_total += float(s.get('_under_voltage_count', 0.0))
        over_total += float(s.get('_over_voltage_count', 0.0))
    if under_total > 0 or over_total > 0:
        stats['eval/under_voltage_count'] = under_total / max(1, len(stats_list))
        stats['eval/over_voltage_count'] = over_total / max(1, len(stats_list))
        total = under_total + over_total
        dom = "mixed"
        if total > 0:
            if under_total / total > 0.6: dom = "under-voltage dominant"
            elif over_total / total > 0.6: dom = "over-voltage dominant"
        print(
            f"[VOLTAGE_DIAGNOSIS] "
            f"under={stats['eval/under_voltage_count']:.1f}, "
            f"over={stats['eval/over_voltage_count']:.1f}, "
            f"dominant={dom}"
        )

    if baseline_stats_list:
        baseline_volt = float(np.mean([s.get('voltage_violation_counter', 0.0) for s in baseline_stats_list]))
        policy_volt = float(stats.get('eval/voltage_violation_counter', 0.0))
        delta_volt = baseline_volt - policy_volt
        reduction_rate = delta_volt / max(baseline_volt, 1.0)
        target_volt = float(getattr(args, 'baseline_target_volt_cnt', 100.0))
        min_reduction = float(getattr(args, 'baseline_min_reduction_rate', 0.4))
        target_pass = policy_volt <= target_volt
        reduction_pass = reduction_rate >= min_reduction
        mitigation_pass = bool(target_pass and reduction_pass)

        stats['eval/baseline_voltage_violation_counter'] = baseline_volt
        stats['eval/policy_voltage_violation_counter'] = policy_volt
        stats['eval/voltage_delta'] = delta_volt
        stats['eval/voltage_reduction_rate'] = reduction_rate
        stats['eval/voltage_target'] = target_volt
        stats['eval/voltage_min_reduction_rate'] = min_reduction
        stats['eval/voltage_mitigation_pass'] = mitigation_pass
        stats.update(baseline_meta)

        print(
            "[VoltageMitigation] "
            f"baseline_volt_cnt={baseline_volt:.2f} "
            f"policy_volt_cnt={policy_volt:.2f} "
            f"delta={delta_volt:.2f} "
            f"reduction_rate={reduction_rate:.4f} "
            f"target_volt_cnt={target_volt:.2f} "
            f"min_reduction_rate={min_reduction:.2f} "
            f"pass={mitigation_pass}"
        )
    print("---------------------------------------")
    return avg_reward, stats


if __name__ == "__main__":

    # log run time
    run_timer = time.time()

    parser = argparse.ArgumentParser()

    # sac, pi_sac
    # reinforce,
    # ppo, pi_ppo
    # td3, pi_td3
    # pi_ddpg
    # shac
    parser.add_argument("--policy", default="sac",)
    parser.add_argument("--name", default="base")
    parser.add_argument("--scenario", default="pst_v2g_profitmax")
    parser.add_argument("--project_name", default="EVs4Grid")
    parser.add_argument("--env", default="EV2Gym")
    parser.add_argument("--config", default="PST_V2G_ProfixMax_150_300.yaml")
    # parser.add_argument("--config", default="v2g_grid_3.yaml")
    parser.add_argument("--seed", default=9, type=int)
    parser.add_argument("--max_timesteps", default=1e7, type=int)  # 1e7
    parser.add_argument("--load_model", default="")
    parser.add_argument("--device", default="cuda")
    parser.add_argument('--group_name', type=str, default='Full_problem_')

    parser.add_argument("--time_limit_hours", default=200, type=float)  # 1e7
    parser.add_argument('--disable_development_mode', action='store_true',
                        default=False)

    parser.add_argument('--log_to_wandb', '-w', type=bool, default=True)        
    parser.add_argument('--lightweight_wandb', action='store_true')
    parser.add_argument("--eval_episodes", default=50, type=int)
    parser.add_argument("--start_timesteps", default=5000,
                        type=int)  # original 25e5
    parser.add_argument("--eval_freq", default=960,  # 2250
                        type=int)  # in episodes
    parser.add_argument("--batch_size", default=64, type=int)  # 256

    parser.add_argument("--discount", default=0.99,
                        type=float)     # Discount factor
    parser.add_argument("--tau", default=0.005, type=float)
    # TD3 parameters #############################################
    parser.add_argument("--expl_noise", default=0.1, type=float)  # 0.1
    parser.add_argument("--policy_noise", default=0.2)  # 0.2
    # Range to clip target policy noise
    parser.add_argument("--noise_clip", default=0.5)
    # Frequency of delayed policy updates
    parser.add_argument("--policy_freq", default=10, type=int)
    # Save model and optimizer parameters
    parser.add_argument("--save_replay_buffer", action="store_true")
    parser.add_argument("--delete_replay_buffer", action="store_true")
    parser.add_argument("--exp_prefix", default="")
    # Model load file name, "" doesn't load, "default" uses file_name
    parser.add_argument("--replay_buffer_size", default=1e6, type=int)

    # SAC parameters #############################################
    parser.add_argument('--alpha', type=float, default=0.2, metavar='G',
                        help='Temperature parameter α determines the relative importance of the entropy\
                            term against the reward (default: 0.2)')
    parser.add_argument('--automatic_entropy_tuning', type=bool, default=True, metavar='G',
                        help='Automaically adjust α (default: False)')
    parser.add_argument('--updates_per_step', type=int, default=1, metavar='N',
                        help='model updates per simulator step (default: 1)')
    parser.add_argument('--target_update_interval', type=int, default=1, metavar='N',
                        help='Value target update per no. of updates per step (default: 1)')
    parser.add_argument('--policy_SAC', default="Gaussian",
                        help='Policy Type: Gaussian | Deterministic (default: Gaussian)')

    # SHAC parameters #############################################
    parser.add_argument('--N_agents', type=int, default=8, metavar='N',
                        help='Number of parallel environments (default: 12)')

    # PPO parameters #############################################
    parser.add_argument('--eps_clip', type=float, default=0.2)
    parser.add_argument('--update_freq_PPO', type=int, default=4)  # in epochs
    parser.add_argument('--action_std', type=float, default=0.6)
    parser.add_argument('--train_updates_PPO', type=float, default=80)
    parser.add_argument('--action_std_decay_rate', type=float, default=0.05)
    parser.add_argument('--min_action_std', type=float, default=0.1)
    parser.add_argument('--action_std_decay_freq',
                        type=int, default=int(2.5e5))

    parser.add_argument('--K', type=int, default=10)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--lr_critic', type=float, default=3e-4)
    # add bollean argument to enable/disable critic
    parser.add_argument('--disable_critic', action='store_true',
                        default=False,
                        help='Enable critic in the policy.')
    parser.add_argument('--lookahead_critic_reward', type=int, default=4)
    parser.add_argument('--lambda_', type=float, default=0.95)
    parser.add_argument('--td_lambda_horizon', type=int, default=30)
    parser.add_argument('--critic_update_steps', type=int, default=8)
    parser.add_argument('--actor_update_steps', type=int, default=1)

    #pi PPO parameters #############################################
    parser.add_argument('--enable_entropy', action='store_true',
                        default=False,
                        help='Enable entropy in the policy.')       
    parser.add_argument('--critic_update_method', type=str, default='td_lambda',
                        choices=['td_lambda', 'soft_td_lambda'])    
    parser.add_argument('--reward_loss_coeff', type=float, default=1.0,
                        help='Coefficient for the reward loss in the critic update.')

    # Parameters #############################################
    parser.add_argument('--mlp_hidden_dim', type=int, default=128)
    parser.add_argument('--discrete_actions', type=int, default=1)

    # Cluster aggregation module (外挂式，默认关闭) ###############################
    parser.add_argument('--enable_cluster_aggregation', action='store_true', default=False,
                        help='Enable cluster-level control wrapper (policy outputs cluster actions, then maps to per-port actions).')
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

    # Safety-first residual architecture (Scheme B) #############################
    parser.add_argument('--enable_safety_residual_blend', action='store_true', default=False,
                        help='Enable safety-first baseline action + residual RL blending.')
    parser.add_argument('--residual_alpha', type=float, default=0.20,
                        help='Residual blend factor alpha in [0,1]. 0=baseline only, 1=raw policy action.')
    parser.add_argument('--safety_gap_weight', type=float, default=0.70,
                        help='Safety baseline weight for normalized energy gap feature.')
    parser.add_argument('--safety_urgency_weight', type=float, default=0.30,
                        help='Safety baseline weight for departure urgency feature.')
    parser.add_argument('--safety_voltage_derate', type=int, default=1, choices=[0, 1],
                        help='Enable(1)/disable(0) derating baseline charging intensity under real-time voltage stress.')
    parser.add_argument('--safety_voltage_derate_gain', type=float, default=0.35,
                        help='Voltage-stress derating gain for safety baseline action.')
    parser.add_argument('--safety_min_derate', type=float, default=0.20,
                        help='Minimum derating floor to avoid complete charging collapse.')
    parser.add_argument('--safety_allow_discharge', action='store_true', default=False,
                        help='Allow negative baseline/blended actions (V2G discharge) in safety-residual mode.')

    parser.add_argument('--enable_physical_projection', type=int, default=1, choices=[0, 1],
                        help='Enable(1)/disable(0) hard voltage projection after residual blend and before battery-health shield.')
    parser.add_argument('--physical_projection_voltage_threshold', type=float, default=0.15,
                        help='Voltage-severity threshold above which charging is hard-clipped to the cap.')
    parser.add_argument('--physical_projection_charge_cap', type=float, default=0.0,
                        help='Max positive action allowed when hard projection triggers.')
    parser.add_argument('--physical_projection_discharge_cap', type=float, default=0.0,
                        help='Max absolute discharge allowed when hard projection triggers.')

    parser.add_argument('--enable_qp_guard', type=int, default=0, choices=[0, 1],
                        help='Enable(1)/disable(0) QP-Guard linearized voltage projection after residual blend.')
    parser.add_argument('--qp_guard_vmin', type=float, default=0.95,
                        help='Lower voltage bound (p.u.) used by QP-Guard linear constraints.')
    parser.add_argument('--qp_guard_vmax', type=float, default=1.05,
                        help='Upper voltage bound (p.u.) used by QP-Guard linear constraints.')
    parser.add_argument('--qp_guard_slack_penalty', type=float, default=10000.0,
                        help='L1 slack penalty weight in QP-Guard objective (higher => stricter voltage).')

    parser.add_argument('--enable_ray_cbf', type=int, default=1, choices=[0, 1],
                        help='Enable(1)/disable(0) Ray-CBF solver-free safety layer.')
    parser.add_argument('--ray_cbf_vmin', type=float, default=0.95,
                        help='Lower voltage bound (p.u.) used by Ray-CBF constraints.')
    parser.add_argument('--ray_cbf_vmax', type=float, default=1.05,
                        help='Upper voltage bound (p.u.) used by Ray-CBF constraints.')
    parser.add_argument('--ray_cbf_margin', type=float, default=0.0,
                        help='Optional symmetric voltage margin that tightens vmin/vmax for Ray-CBF.')
    parser.add_argument('--ray_cbf_tau', type=float, default=0.99,
                        help='Safety contraction factor tau used by Ray-CBF.')
    parser.add_argument('--ray_cbf_allow_discharge', action='store_true', default=False,
                        help='Allow negative actions in Ray-CBF projection (if SOC allows discharge).')
    parser.add_argument('--ray_cbf_battery_capacity', type=float, default=50.0,
                        help='Default EV battery capacity (kWh) for missing-port state.')
    parser.add_argument('--ray_cbf_min_battery_capacity', type=float, default=10.0,
                        help='Default minimum EV capacity (kWh) for missing-port state.')

    parser.add_argument('--ray_cbf_topk_buses', type=int, default=None,
                        help='Top-k critical buses for constraint reduction. None=all buses.')
    parser.add_argument('--ray_cbf_active_constraint_ratio', type=float, default=1.0,
                        help='Active constraint ratio [0-1] for further reduction beyond topk.')
    parser.add_argument('--ray_cbf_repair_strength', type=float, default=0.0,
                        help='Corrective repair strength [0-1]. 0=disabled.')
    parser.add_argument('--ray_cbf_repair_clip', type=float, default=0.2,
                        help='Max absolute repair action per port [-1,1] scale.')
    parser.add_argument('--ray_cbf_repair_margin', type=float, default=0.01,
                        help='Preventive margin: repair triggers when V_pred < vmin+margin or V_pred > vmax-margin.')
    parser.add_argument('--enable_uv_rescue', action='store_true', default=False,
                        help='Enable Under-Voltage Rescue: reduce charging + allow discharge on UV buses.')
    parser.add_argument('--uv_rescue_strength', type=float, default=1.0,
                        help='Strength of UV rescue: how much to reduce charging on UV buses.')
    parser.add_argument('--uv_rescue_clip', type=float, default=0.3,
                        help='Max discharge allowed for UV rescue per port.')
    parser.add_argument('--enable_vsdg', action='store_true', default=False,
                        help='Enable Voltage-Support Discharge Guidance: guide discharge on UV buses.')
    parser.add_argument('--vsdg_ratio', type=float, default=0.08,
                        help='Target discharge action ratio for VSDG (baseline=0.092).')
    parser.add_argument('--vsdg_strength', type=float, default=1.0,
                        help='VSDG discharge strength multiplier.')
    parser.add_argument('--vsdg_min_soc', type=float, default=0.65,
                        help='Minimum SOC for VSDG discharge candidates.')
    parser.add_argument('--vsdg_clip', type=float, default=0.25,
                        help='Max discharge action per port from VSDG.')

    parser.add_argument('--ray_cbf_debug_voltage', type=int, default=0, choices=[0, 1],
                        help='Enable Ray-CBF voltage forensic debug logging in eval.')
    parser.add_argument('--ray_cbf_debug_steps', type=int, default=20,
                        help='Number of initial eval steps to log Ray-CBF voltage debug info.')

    parser.add_argument('--enable_baseline_voltage_gate', type=int, default=0, choices=[0, 1],
                        help='Enable baseline-relative voltage mitigation gate in eval.')
    parser.add_argument('--baseline_target_volt_cnt', type=float, default=100.0,
                        help='Target upper bound for env voltage violation count.')
    parser.add_argument('--baseline_min_reduction_rate', type=float, default=0.4,
                        help='Minimum reduction rate vs baseline for voltage mitigation.')

    parser.add_argument('--enable_ac_pf_spotcheck', action='store_true', default=False,
                        help='Enable AC power-flow spot-check metrics during evaluation (PandaPower only).')
    parser.add_argument('--ac_pf_sample_every', type=int, default=1,
                        help='Sample every N eval steps when AC PF spot-check is enabled.')

    # Risk-aware observation-only reduction (Scheme A, decoupled) ################
    parser.add_argument('--enable_risk_aware_obs_aggregation', action='store_true', default=False,
                        help='Enable risk-aware observation-only wrapper (action space remains unchanged).')
    parser.add_argument('--ra_cluster_count', type=int, default=71,
                        help='Number of risk-aware clusters. With global features enabled, obs_dim = cluster_count*6 + 3.')
    parser.add_argument('--ra_high_risk_soc_threshold', type=float, default=0.30,
                        help='SOC threshold used by high_risk_ratio feature.')
    parser.add_argument('--ra_departure_guard_steps', type=int, default=8,
                        help='Departure-window threshold used by high_risk_ratio feature.')
    parser.add_argument('--ra_disable_global_features', action='store_true', default=False,
                        help='Disable 3 global context features (step_progress, price, load).')
    parser.add_argument('--ra_disable_grid_features', action='store_true', default=False,
                        help='Disable 3 grid risk features (violation ratio/mean/max).')

    # Battery degradation penalty (train.py-only reward shaping) ###############
    # All defaults are 0.0 so existing experiments are unchanged unless enabled.
    parser.add_argument('--enable_battery_health', action='store_true', default=False,
                        help='Enable battery-health-aware shaping and optional discharge shield in train.py only.')
    parser.add_argument('--bh_enable_shield', action='store_true', default=False,
                        help='Hard safety gate: block EV discharge when estimated degradation cost exceeds expected revenue.')
    parser.add_argument('--bh_deg_cost_per_kwh', type=float, default=0.0,
                        help='Estimated degradation cost in EUR per discharged kWh used by per-EV shield/shaping.')
    parser.add_argument('--bh_reward_lambda', type=float, default=0.0,
                        help='Weight for per-step battery-health monetary penalty after shield (0 disables penalty).')
    parser.add_argument('--bh_soc_floor', type=float, default=0.30,
                        help='Risk floor for SoC; discharging below this SoC increases health cost multiplier.')
    parser.add_argument('--bh_departure_guard_steps', type=int, default=8,
                        help='If departure is this close and EV is under target energy, discharging risk is increased.')
    parser.add_argument('--bh_soc_risk_coeff', type=float, default=2.0,
                        help='Coefficient for SoC-based health-risk multiplier in per-EV shield.')
    parser.add_argument('--bh_departure_risk_coeff', type=float, default=1.0,
                        help='Coefficient for departure-pressure health-risk multiplier in per-EV shield.')
    parser.add_argument('--bh_profit_margin', type=float, default=0.0,
                        help='Optional margin: block discharge when health_cost > revenue*(1+margin).')

    parser.add_argument('--deg_throughput_lambda', type=float, default=0.0,
                        help='Per-step penalty weight on energy throughput |P_total|*dt (kWh).')
    parser.add_argument('--deg_terminal_lambda', type=float, default=0.0,
                        help='Terminal penalty weight on reported battery_degradation metrics (percent points).')
    parser.add_argument('--deg_step_cycling_lambda', type=float, default=0.0,
                        help='Per-step penalty weight on true cycling degradation delta (percent points).')
    parser.add_argument('--battery_kwh', type=float, default=78.0,
                        help='Battery size (kWh) used to monetize degradation (only if deg_cost_mode=money).')
    parser.add_argument('--battery_eur_per_kwh', type=float, default=0.0,
                        help='Battery replacement cost (EUR/kWh). If 0, terminal penalty uses raw percent points.')
    parser.add_argument('--deg_use', type=str, default='total',
                        choices=['total', 'cycling', 'calendar'],
                        help='Which degradation metric to penalize at episode end.')

    # Composite evaluation score (for model selection beyond raw reward)
    parser.add_argument('--score_w_reward', type=float, default=1.0,
                        help='Weight for eval mean reward in composite score.')
    parser.add_argument('--score_w_profit', type=float, default=0.0,
                        help='Weight for eval total_profits in composite score.')
    parser.add_argument('--score_w_satisfaction', type=float, default=0.0,
                        help='Weight for eval average_user_satisfaction in composite score.')
    parser.add_argument('--score_w_voltage_counter', type=float, default=0.0,
                        help='Penalty weight for eval voltage_violation_counter in composite score.')
    parser.add_argument('--score_w_deg_total', type=float, default=0.0,
                        help='Penalty weight for eval battery_degradation in composite score.')
    parser.add_argument('--reward_satisfaction_scale', type=float, default=1.0,
                        help='Scale factor applied to satisfaction-related user penalties in reward.py.')
    parser.add_argument('--voltage_penalty_weight', type=float, default=5000.0,
                        help='Weight for voltage penalty term in reward (was 50000, now 5000).')
    parser.add_argument('--enable_profit_floor', action='store_true', default=False,
                        help='Cap profit reward when profit exceeds floor value.')
    parser.add_argument('--profit_floor_value', type=float, default=-2379.43,
                        help='Profit floor value. Profit beyond this is not rewarded.')

    # Curriculum learning schedule (train_soh.py-only, non-invasive) ############
    parser.add_argument('--enable_curriculum_learning', action='store_true', default=False,
                        help='Enable three-stage curriculum reward shaping in train_soh.py only.')
    parser.add_argument('--curriculum_stage1_end', type=int, default=150000,
                        help='Stage 1 ends at this step: satisfaction-only warmup.')
    parser.add_argument('--curriculum_stage2_end', type=int, default=350000,
                        help='Stage 2 ends at this step: voltage penalty ramp finishes.')
    parser.add_argument('--curriculum_total_steps', type=int, default=500000,
                        help='Total steps for curriculum completion; stage 3 ramps degradation to full weight.')
    parser.add_argument('--curriculum_voltage_penalty_scale', type=float, default=200.0,
                        help='Scale for normalized per-step voltage violation severity used by curriculum shaping.')

    parser.add_argument('--td3_hidden_dim1', type=int, default=512,
                        help='TD3 hidden layer 1 width for actor/critic.')
    parser.add_argument('--td3_hidden_dim2', type=int, default=256,
                        help='TD3 hidden layer 2 width for actor/critic.')

    scale = 1
    args = parser.parse_args()
    args.policy = str(args.policy).lower()

    # Prevent silent reward-function mismatch when config/scenario are inconsistent.
    config_name_lower = str(args.config).lower()
    expected_scenario = None
    if config_name_lower.startswith('pst_'):
        expected_scenario = 'pst_v2g_profitmax'
    elif config_name_lower.startswith('v2g_grid_'):
        expected_scenario = 'grid_v2g_profitmax'

    scenario_explicitly_set = any(
        (arg == '--scenario') or arg.startswith('--scenario=')
        for arg in sys.argv[1:]
    )
    if expected_scenario is not None and args.scenario != expected_scenario:
        if scenario_explicitly_set:
            raise ValueError(
                f"Config '{args.config}' expects scenario '{expected_scenario}', "
                f"but got '{args.scenario}'. This mismatch can cause severe reward-scale drift."
            )
        print(
            f"[ConfigScenarioGuard] Auto-align scenario: '{args.scenario}' -> '{expected_scenario}' "
            f"for config '{args.config}'."
        )
        args.scenario = expected_scenario

    if not args.disable_development_mode:
        args.log_to_wandb = False
        args.eval_episodes = 1
        args.start_timesteps = 301
        args.eval_freq = 96*5
        args.batch_size = 3
        args.N_agents = 2

    if args.enable_cluster_aggregation:
        if args.discrete_actions != 1:
            raise ValueError("Cluster aggregation currently supports continuous actions only (set --discrete_actions 1).")
        cluster_supported_policies = {'td3', 'sac', 'ppo', 'reinforce'}
        if args.policy not in cluster_supported_policies:
            raise ValueError(
                f"Cluster aggregation is currently supported for {sorted(cluster_supported_policies)} only. "
                f"Got policy='{args.policy}'."
            )
        if args.cluster_count <= 0:
            raise ValueError("--cluster_count must be > 0")
        if args.cluster_location_bins <= 0 or args.cluster_urgency_bins <= 0:
            raise ValueError("--cluster_location_bins and --cluster_urgency_bins must be > 0")
        if args.cluster_location_bins * args.cluster_urgency_bins < args.cluster_count:
            print("[ClusterAggregation] Warning: location_bins * urgency_bins < cluster_count; wrapper will reuse bins by modulo.")
        if abs((args.cluster_gap_weight + args.cluster_urgency_weight) - 1.0) > 1e-6:
            print("[ClusterAggregation] Warning: gap/urgency weights do not sum to 1.0. They will be used as-is.")

    if args.enable_risk_aware_obs_aggregation:
        if args.ra_cluster_count <= 0:
            raise ValueError("--ra_cluster_count must be > 0")
        if not (0.0 <= float(args.ra_high_risk_soc_threshold) <= 1.0):
            raise ValueError("--ra_high_risk_soc_threshold must be within [0, 1]")
        if args.enable_cluster_aggregation:
            raise ValueError(
                "Do not enable --enable_cluster_aggregation together with --enable_risk_aware_obs_aggregation. "
                "Use the decoupled observation-only scheme alone."
            )

    if args.enable_curriculum_learning:
        if args.curriculum_stage1_end < 0 or args.curriculum_stage2_end < 0 or args.curriculum_total_steps <= 0:
            raise ValueError("Curriculum step thresholds must be non-negative and total steps must be > 0")
        if not (args.curriculum_stage1_end < args.curriculum_stage2_end < args.curriculum_total_steps):
            raise ValueError(
                "Curriculum schedule must satisfy stage1_end < stage2_end < curriculum_total_steps"
            )

    if args.enable_safety_residual_blend:
        if not (0.0 <= float(args.residual_alpha) <= 1.0):
            raise ValueError("--residual_alpha must be within [0,1]")
        if abs((float(args.safety_gap_weight) + float(args.safety_urgency_weight)) - 1.0) > 1e-6:
            print("[SafetyResidual] Warning: safety_gap_weight + safety_urgency_weight != 1.0; using as-is.")
        if float(args.physical_projection_voltage_threshold) < 0.0:
            raise ValueError("--physical_projection_voltage_threshold must be >= 0")
        if float(args.qp_guard_vmin) >= float(args.qp_guard_vmax):
            raise ValueError("--qp_guard_vmin must be < --qp_guard_vmax")
        if float(args.qp_guard_slack_penalty) < 0.0:
            raise ValueError("--qp_guard_slack_penalty must be >= 0")

    device = args.device

    replay_buffer_size = int(args.replay_buffer_size)

    config_file = f"./config_files/{args.config}"

    file_name = f"{args.policy}_{args.env}_{args.seed}"
    print("---------------------------------------")
    print(f"Policy: {args.policy}, Env: {args.env}, Seed: {args.seed}")
    print("  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -")
    print(f'device: {device}')
    print(f'Config File: {config_file}')
    print("---------------------------------------")

    if not os.path.exists("./results"):
        os.makedirs("./results")

    if args.scenario == "v2g":
        reward_function = V2G_costs_simple
    elif args.scenario == "v2g_profitmax":
        reward_function = V2G_profitmaxV2
    elif args.scenario == "grid_v2g_profitmax":
        reward_function = Grid_V2G_profitmaxV2
    elif args.scenario == 'pst_v2g_profitmax':
        reward_function = pst_V2G_profitmaxV2
    else:
        raise ValueError("Scenario not recognized.")

    state_function = V2G_grid_state_ModelBasedRL

    config = yaml.load(open(config_file, 'r'),
                       Loader=yaml.FullLoader)

    gym.envs.register(id='evs-v1', entry_point='ev2gym.models.ev2gym_env:EV2Gym',
                      kwargs={'config_file': config_file,
                              'reward_function': reward_function,
                              'state_function': state_function,
                              #   'load_from_replay_path': replay_path,
                              })

    env = gym.make('evs-v1')
    configure_reward_satisfaction_scale(env, args)

    if args.discrete_actions == 3:
        env = ThreeStep_Action(env)
    elif args.discrete_actions == 2:
        env = TwoStep_Action(env)
    elif args.discrete_actions != 1:
        raise ValueError(
            "Discrete action number not recognized. Only support 1 or 3 at the moment!")

    env = maybe_wrap_cluster_env(env, args)
    env = maybe_wrap_risk_aware_obs_env(env, args)
    if args.enable_cluster_aggregation:
        print(
            f"[ClusterAggregation] enabled | clusters={args.cluster_count}, "
            f"weights(gap/urgency)={args.cluster_gap_weight:.2f}/{args.cluster_urgency_weight:.2f}, "
            f"policy_action_dim={env.action_space.shape[0]}, policy_state_dim={env.observation_space.shape[0]}"
        )
    if args.enable_risk_aware_obs_aggregation:
        print(
            f"[RiskAwareObs] enabled | clusters={args.ra_cluster_count}, "
            f"global_features={'off' if args.ra_disable_global_features else 'on'}, "
            f"grid_features={'off' if args.ra_disable_grid_features else 'on'}, "
            f"policy_action_dim={env.action_space.shape[0]}, policy_state_dim={env.observation_space.shape[0]}"
        )
    if args.enable_curriculum_learning:
        print(
            f"[Curriculum] enabled | stage1_end={args.curriculum_stage1_end}, "
            f"stage2_end={args.curriculum_stage2_end}, total_steps={args.curriculum_total_steps}"
        )
    if args.enable_safety_residual_blend:
        print(
            f"[SafetyResidual] enabled | alpha={args.residual_alpha:.3f}, "
            f"weights(gap/urgency)={args.safety_gap_weight:.2f}/{args.safety_urgency_weight:.2f}, "
            f"voltage_derate={bool(args.safety_voltage_derate)}, allow_discharge={args.safety_allow_discharge}"
        )
    if args.enable_physical_projection:
        print(
            f"[PhysicalProjection] enabled | threshold={args.physical_projection_voltage_threshold:.3f}, "
            f"charge_cap={args.physical_projection_charge_cap:.3f}, discharge_cap={args.physical_projection_discharge_cap:.3f}"
        )
    if args.enable_ray_cbf:
        print(
            f"[RayCBF] enabled | V=[{args.ray_cbf_vmin:.3f}, {args.ray_cbf_vmax:.3f}], "
            f"tau={args.ray_cbf_tau:.3f}, allow_discharge={args.ray_cbf_allow_discharge}, "
            f"margin={float(getattr(args, 'ray_cbf_margin', 0.0)):.3f}"
        )

    # =========================================================================
    problem_name = config_file.split('/')[-1].split('.')[0]
    eval_replay_path = f'./replay/{problem_name}_{args.eval_episodes}evals/'
    print(f'Looking for replay files in {eval_replay_path}')
    try:
        eval_replay_files = [f for f in os.listdir(
            eval_replay_path) if os.path.isfile(os.path.join(eval_replay_path, f))]
        print(
            f'Found {len(eval_replay_files)} replay files in {eval_replay_path}')

        replays_exist = True

    except:
        replays_exist = False

    def generate_replay(evaluation_name):
        env = EV2Gym(config_file=config_file,
                     generate_rnd_game=True,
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

        return replay_path

    if not replays_exist:
        eval_replay_files = [generate_replay(
            eval_replay_path) for _ in range(args.eval_episodes)]

    eval_config = {
        'eval_path': eval_replay_path,
        'eval_replays': eval_replay_files,
        'state_function': state_function,
        'reward_function': reward_function,
    }
    # =========================================================================

    global_target_return = 0

    exp_prefix = args.exp_prefix
    if exp_prefix != "":
        load_path = f"saved_models/{exp_prefix}"
    else:
        load_path = None

    if "pst" in args.scenario:
        loss_fn = V2GridLoss(K=np.zeros(1),
                             L=np.zeros(1),
                             s_base=-1,
                             num_buses=34,
                             device=device,
                             verbose=False,
                             )

        transition_fn = V2G_Grid_StateTransition(verbose=False,
                                                 device=device,
                                                 num_buses=34,
                                                 )
    else:
        loss_fn = V2GridLoss(K=env.get_wrapper_attr('grid').net._K_,
                             L=env.get_wrapper_attr('grid').net._L_,
                             s_base=env.get_wrapper_attr(
            'grid').net.s_base,
            num_buses=env.get_wrapper_attr(
            'grid').net.nb,
            device=device,
            verbose=False,
        )

        transition_fn = V2G_Grid_StateTransition(verbose=False,
                                                 device=device,
                                                 num_buses=env.get_wrapper_attr(
                                                     'grid').net.nb,
                                                 )

    if args.scenario == "v2g":
        loss_fn = loss_fn.V2G_simpleV2
    elif args.scenario == "v2g_profitmax":
        loss_fn = loss_fn.V2G_profit_maxV2
    elif args.scenario == "grid_v2g_profitmax":
        loss_fn = loss_fn.grid_profit_maxV2
    elif args.scenario == "pst_v2g_profitmax":
        loss_fn = loss_fn.pst_V2G_profit_maxV2

    # Set seeds
    env.action_space.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])

    number_of_charging_stations = config["number_of_charging_stations"]
    n_transformers = config["number_of_transformers"]
    simulation_length = config["simulation_length"]

    group_name = f'{args.group_name}_{args.scenario}_{number_of_charging_stations}cs_{n_transformers}tr'

    if args.load_model == "":
        exp_prefix = f'{args.name}-{random.randint(int(1e5), int(1e6) - 1)}'
    else:
        exp_prefix = args.load_model
    # print(f'group_name: {group_name}, exp_prefix: {exp_prefix}')

    save_path = f'./saved_models/{exp_prefix}/'
    # create folder
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # save config file
    with open(f'{save_path}/config.yaml', 'w') as file:
        yaml.dump(config, file)

    if args.log_to_wandb:

        wandb.init(
            name=exp_prefix,
            group=group_name,
            id=exp_prefix,
            project=args.project_name,
            entity='stavrosorf',
            save_code= (not args.lightweight_wandb),
            config=config,            
            # mode="offline"
        )
        
        if not args.lightweight_wandb:
            wandb.run.log_code(".")

    state_dim = env.observation_space.shape[0]
    kwargs = {
        "action_dim": action_dim,
        "state_dim": state_dim,
        "max_action": max_action,
        "discount": args.discount,
        "tau": args.tau,
        "mlp_hidden_dim": args.mlp_hidden_dim,
        "hidden_size": args.mlp_hidden_dim,
        "device": device,
        "seed": args.seed,
        "loss_fn": loss_fn,
        "transition_fn": transition_fn,
        "alpha": args.alpha,
        "look_ahead": args.K,
        "critic_enabled": not args.disable_critic,
        "lookahead_critic_reward": args.lookahead_critic_reward,
        "lr": args.lr,
        "lr_critic": args.lr_critic,
        "alpha": args.alpha,
        "automatic_entropy_tuning": args.automatic_entropy_tuning,
        "updates_per_step": args.updates_per_step,
        "target_update_interval": args.target_update_interval,
        "policy_freq": args.policy_freq,
        "policy_noise": args.policy_noise * max_action,
        "noise_clip": args.noise_clip * max_action,
        "has_continuous_action_space": True if args.discrete_actions == 1 else False,
        "eps_clip": args.eps_clip,
        "action_std": args.action_std,
        "action_std_decay_rate": args.action_std_decay_rate,
        "min_action_std": args.min_action_std,
        "train_updates_PPO": args.train_updates_PPO,
        'td_lambda_horizon': args.td_lambda_horizon,
        "lambda_": args.lambda_,
        'N_agents': args.N_agents,
        'action_space': env.action_space,
        'critic_update_steps': args.critic_update_steps,
        'enable_entropy': args.enable_entropy,
        'reward_loss_coeff': args.reward_loss_coeff,
        'critic_update_method': args.critic_update_method,
        'actor_update_steps': args.actor_update_steps,
    }

    # Save kwargs to local path
    with open(f'{save_path}/kwargs.yaml', 'w') as file:
        yaml.dump(kwargs, file)

    if args.policy == "td3":
        # os.system(f'cp algorithms/TD3.py {save_path}')
        td3_kwargs = dict(kwargs)
        td3_kwargs['mlp_hidden_dim'] = int(args.td3_hidden_dim1)
        td3_kwargs['mlp_hidden_dim2'] = int(args.td3_hidden_dim2)
        td3_kwargs['safety_layer'] = get_ray_cbf_safety_layer(env, args)
        td3_kwargs['safety_layer_requires_state'] = True
        policy = TD3(**td3_kwargs)
        replay_buffer = ReplayBuffer(state_dim, action_dim)

    elif args.policy == 'sac':
        kwargs['policy'] = args.policy_SAC
        policy = SAC(num_inputs=state_dim,
                     action_space=env.action_space,
                     args=kwargs)
        replay_buffer = ReplayBuffer(state_dim, action_dim)
        # os.system(f'cp algorithms/SAC/sac.py {save_path}')

    elif args.policy == 'pi_sac':

        kwargs['policy'] = args.policy_SAC
        policy = PI_SAC(num_inputs=state_dim,
                        action_space=env.action_space,
                        args=kwargs)
        replay_buffer = Trajectory_ReplayBuffer(state_dim,
                                                action_dim,
                                                device=device,
                                                max_episode_length=simulation_length,)
        # os.system(f'cp algorithms/SAC/pi_SAC.py {save_path}')

    elif args.policy == "pi_td3":
        # os.system(f'cp algorithms/pi_TD3.py {save_path}')
        policy = PI_TD3(**kwargs)
        replay_buffer = Trajectory_ReplayBuffer(state_dim,
                                                action_dim,
                                                device=device,
                                                max_episode_length=simulation_length,)

    elif args.policy == "shac":

        # os.system(f'cp algorithms/shac.py {save_path}')
        policy = SHAC(**kwargs)
        replay_buffer = Trajectory_ReplayBuffer(state_dim,
                                                action_dim,
                                                device=device,
                                                max_episode_length=simulation_length,)
    elif args.policy == "sapo":

        # os.system(f'cp algorithms/sapo.py {save_path}')
        policy = SAPO(**kwargs)
        replay_buffer = SAPO_Trajectory_ReplayBuffer(state_dim,
                                                     action_dim,
                                                     device=device,
                                                     max_episode_length=simulation_length,)

    elif args.policy == "shac_op":

        # os.system(f'cp algorithms/shac_onpolicy.py {save_path}')
        policy = SHAC_OnPolicy(**kwargs)
        replay_buffer = ParallelEnvs_ReplayBuffer(state_dim,
                                                  action_dim,
                                                  device=device,
                                                  max_episode_length=args.K,
                                                  max_size=args.N_agents,)
    elif args.policy == "sapo_op":

        # os.system(f'cp algorithms/sapo_onpolicy.py {save_path}')
        policy = SAPO_OnPolicy(**kwargs)
        replay_buffer = ParallelEnvs_ReplayBuffer(state_dim,
                                                  action_dim,
                                                  device=device,
                                                  max_episode_length=args.K,
                                                  max_size=args.N_agents,)

    elif args.policy == "pi_ppo":

        # os.system(f'cp algorithms/pi_ppo.py {save_path}')
        policy = PhysicsInformedPPO(**kwargs)
        replay_buffer = ParallelEnvs_ReplayBuffer(state_dim,
                                                  action_dim,
                                                  device=device,
                                                  max_episode_length=args.K,
                                                  max_size=args.N_agents,)

    elif args.policy == "reinforce":

        # os.system(f'cp algorithms/reinforce.py {save_path}')
        policy = Reinforce(**kwargs)
        replay_buffer = Trajectory_ReplayBuffer(state_dim,
                                                action_dim,
                                                device=device,
                                                max_episode_length=simulation_length,)

    elif args.policy == "ppo":
        # os.system(f'cp algorithms/ppo.py {save_path}')
        policy = PPO(**kwargs)

    elif args.policy == "pi_ddpg":
        # os.system(f'cp algorithms/pi_DDPG.py {save_path}')
        policy = PI_DDPG(**kwargs)
        replay_buffer = Trajectory_ReplayBuffer(state_dim,
                                                action_dim,
                                                max_episode_length=simulation_length,)

    else:
        raise ValueError("Policy not recognized.")

    best_reward = -np.Inf
    start_timestep_training = 0
    episode_num = -1

    # save kwargs to save_path
    with open(f'{save_path}/kwargs.yaml', 'w') as file:
        yaml.dump(kwargs, file)

    if args.load_model != "":
        policy.load(f"./saved_models/{args.load_model}/model.last")

    print("---------------------------------------")
    print(f'action_dim: {action_dim}')
    print(f'max_episode_length: {simulation_length}')
    print("---------------------------------------")

    evaluations = []

    updates = 0

    episode_timesteps = -1
    episode_reward = 0
    episode_bh_cost_raw = 0.0
    episode_bh_penalty = 0.0
    episode_bh_blocked = 0
    episode_bh_discharge_candidates = 0
    curriculum_global_step = 0

    shac_trained = False

    state, _ = env.reset()
    ep_start_time = time.time()

    time_limit_minutes = int(args.time_limit_hours * 60)

    if args.policy in ["pi_td3", "pi_ddpg", "shac", 'reinforce', 'pi_sac',
                       'sapo']:
        action_traj = torch.zeros((simulation_length, action_dim)).to(device)
        state_traj = torch.zeros((simulation_length, state_dim)).to(device)
        done_traj = torch.zeros((simulation_length, 1)).to(device)
        reward_traj = torch.zeros((simulation_length, 1)).to(device)

        if args.policy == "sapo":
            log_probs_traj = torch.zeros(
                (simulation_length, 1)).to(device)

        if args.policy == "reinforce":
            log_probs_traj = torch.zeros(
                (simulation_length, action_dim)).to(device)
            entropy_traj = torch.zeros(
                (simulation_length, action_dim)).to(device)

    if args.policy in ['shac_op', 'sapo_op', 'pi_ppo']:

        print(f'Using {args.N_agents} parallel environments.')
        envs = [
            maybe_wrap_risk_aware_obs_env(
                maybe_wrap_cluster_env(gym.make('evs-v1'), args),
                args,
            )
            for _ in range(args.N_agents)
        ]
        states = [single_env.reset()[0] for single_env in envs]
        rewards = np.zeros(args.N_agents)
        bh_penalties = np.zeros(args.N_agents)
        bh_blocks = np.zeros(args.N_agents)
        bh_candidates = np.zeros(args.N_agents)
        episode_num = 0

        print(
            f'RAM usage: {os.getpid()} {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB')

        print(f'Starting training...')
        for t in range(start_timestep_training, int(args.max_timesteps)):

            start_time = time.time()
            any_done = False
            #  exploration phase
            for n, single_env in enumerate(envs):
                for step in range(args.K):

                    if n == 0:
                        episode_timesteps += 1

                    if args.policy in ["shac_op"]:
                        action = policy.select_action(
                            states[n], evaluate=False)

                    elif args.policy in ["sapo_op"]:
                        action, log_prob = policy.select_action(
                            states[n], evaluate=False)
                        
                    elif args.policy in ["pi_ppo"]:
                        action, log_prob = policy.select_action(
                            states[n], evaluate=False)

                    env_action = prepare_env_action(single_env, action, args)
                    env_action, bh_cost, bh_blocked, bh_candidates = battery_health_action_shield(
                        single_env, env_action, args)
                    env_action = apply_safety_residual_blend(single_env, states[n], env_action, args)
                    prev_cycling_deg = get_total_cycling_degradation(single_env) if args.deg_step_cycling_lambda != 0.0 else None
                    next_state, reward, done, _, stats = step_with_prepared_action(single_env, env_action, args)
                    any_done = any_done or bool(done)
                    reward -= float(args.bh_reward_lambda) * bh_cost
                    _, volt_weight, deg_weight = get_curriculum_weights(curriculum_global_step, args)
                    reward, _ = apply_curriculum_voltage_shaping(reward, stats, volt_weight, single_env, args)
                    reward, _, _ = apply_degradation_reward_shaping(
                        env=single_env, reward=reward, done=done, stats=stats, args=args,
                        deg_weight=deg_weight,
                        prev_cycling_deg=prev_cycling_deg)

                    rewards[n] += reward
                    if args.enable_battery_health:
                        bh_penalties[n] += float(args.bh_reward_lambda) * float(bh_cost)
                        bh_blocks[n] += float(bh_blocked)
                        bh_candidates[n] += float(bh_candidates)

                    replay_buffer.state[n][step] = torch.FloatTensor(
                        states[n]).to(device)
                    replay_buffer.action[n][step] = torch.FloatTensor(
                        action).to(device)
                    replay_buffer.rewards[n][step] = torch.FloatTensor(
                        [reward]).to(device)
                    replay_buffer.dones[n][step] = torch.FloatTensor(
                        [done]).to(device)

                    if args.policy in ["sapo_op", "pi_ppo"]:
                        replay_buffer.log_probs[n][step] = torch.FloatTensor(
                            log_prob).to(device)

                    if done:
                        states[n], _ = single_env.reset()
                    else:
                        states[n] = next_state

                    curriculum_global_step += 1

            #  training phase
            loss_dict = policy.train(
                replay_buffer, args.batch_size)

            if any_done:

                print(
                    f"Total T: {t+1} Episode Num: {episode_num+1} Episode T: {episode_timesteps} AvgReward: {np.mean(rewards):.3f}" +
                    f" Time: {time.time() - start_time:.3f}")

                if args.log_to_wandb:
                    
                    train_logs = {                     
                        'train_ep/episode_num': episode_num + 1,
                        'train_ep/episode_reward': np.mean(rewards),
                        'train/time': time.time() - ep_start_time,
                    }                    
                    if args.enable_battery_health:
                        train_logs['train_ep/bh_penalty'] = float(np.mean(bh_penalties))
                        train_logs['train_ep/bh_block_rate'] = float(np.sum(bh_blocks) / max(1.0, np.sum(bh_candidates)))
                    for key in loss_dict.keys():
                        train_logs[f'train/{key}'] = loss_dict[key]

                    wandb.log(train_logs, step=t)

                episode_num += 1
                episode_timesteps = -1
                rewards = np.zeros(args.N_agents)
                bh_penalties = np.zeros(args.N_agents)
                bh_blocks = np.zeros(args.N_agents)
                bh_candidates = np.zeros(args.N_agents)

            # Evaluate episode
            if (episode_num) % (args.eval_freq // simulation_length) == 0 and any_done:

                avg_reward, eval_stats = eval_policy(policy=policy,
                                                     args=args,
                                                     eval_config=eval_config,
                                                     config_file=config_file,
                                                     )
                evaluations.append(avg_reward)

                if evaluations[-1] > best_reward:
                    best_reward = evaluations[-1]

                    policy.save(f'saved_models/{exp_prefix}/model.best')

                if args.log_to_wandb:
                    eval_stats['eval/mean_reward'] = evaluations[-1]
                    eval_stats['eval/best_reward'] = best_reward

                    wandb.log(eval_stats,
                              step=t)

    else:
        # print(
        #     f'RAM usage: {os.getpid()} {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB')
        last_loss_dict = None
        for t in range(start_timestep_training, int(args.max_timesteps)):

            episode_timesteps += 1
            state_pre = state
            debug_raw_action = None
            debug_final_action = None

            if args.policy in ["sac", "shac", "pi_sac"]:
                action = policy.select_action(state, evaluate=False)
                env_action = prepare_env_action(env, action, args)
                raw_env_action = env_action.copy()
                env_action, bh_cost, bh_blocked, bh_candidates = battery_health_action_shield(
                    env, env_action, args)
                env_action = apply_safety_residual_blend(env, state, env_action, args)
                debug_raw_action = raw_env_action
                debug_final_action = np.asarray(env_action, dtype=np.float64).reshape(-1)
                prev_cycling_deg = get_total_cycling_degradation(env) if args.deg_step_cycling_lambda != 0.0 else None
                next_state, reward, done, _, stats = step_with_prepared_action(env, env_action, args)
                reward -= float(args.bh_reward_lambda) * bh_cost
                _, volt_weight, deg_weight = get_curriculum_weights(curriculum_global_step, args)
                reward, _ = apply_curriculum_voltage_shaping(reward, stats, volt_weight, env, args)
                reward, _, _ = apply_degradation_reward_shaping(
                    env=env, reward=reward, done=done, stats=stats, args=args,
                    deg_weight=deg_weight,
                    prev_cycling_deg=prev_cycling_deg)

            elif args.policy in ["sapo"]:
                action, log_prob = policy.select_action(state, evaluate=False)
                env_action = prepare_env_action(env, action, args)
                raw_env_action = env_action.copy()
                env_action, bh_cost, bh_blocked, bh_candidates = battery_health_action_shield(
                    env, env_action, args)
                env_action = apply_safety_residual_blend(env, state, env_action, args)
                debug_raw_action = raw_env_action
                debug_final_action = np.asarray(env_action, dtype=np.float64).reshape(-1)
                prev_cycling_deg = get_total_cycling_degradation(env) if args.deg_step_cycling_lambda != 0.0 else None
                next_state, reward, done, _, stats = step_with_prepared_action(env, env_action, args)
                reward -= float(args.bh_reward_lambda) * bh_cost
                _, volt_weight, deg_weight = get_curriculum_weights(curriculum_global_step, args)
                reward, _ = apply_curriculum_voltage_shaping(reward, stats, volt_weight, env, args)
                reward, _, _ = apply_degradation_reward_shaping(
                    env=env, reward=reward, done=done, stats=stats, args=args,
                    deg_weight=deg_weight,
                    prev_cycling_deg=prev_cycling_deg)

            elif args.policy == "reinforce":
                action, log_prob, entropy = policy.select_action(state)
                env_action = prepare_env_action(env, action, args)
                raw_env_action = env_action.copy()
                env_action, bh_cost, bh_blocked, bh_candidates = battery_health_action_shield(
                    env, env_action, args)
                env_action = apply_safety_residual_blend(env, state, env_action, args)
                debug_raw_action = raw_env_action
                debug_final_action = np.asarray(env_action, dtype=np.float64).reshape(-1)
                prev_cycling_deg = get_total_cycling_degradation(env) if args.deg_step_cycling_lambda != 0.0 else None
                next_state, reward, done, _, stats = step_with_prepared_action(env, env_action, args)
                reward -= float(args.bh_reward_lambda) * bh_cost
                _, volt_weight, deg_weight = get_curriculum_weights(curriculum_global_step, args)
                reward, _ = apply_curriculum_voltage_shaping(reward, stats, volt_weight, env, args)
                reward, _, _ = apply_degradation_reward_shaping(
                    env=env, reward=reward, done=done, stats=stats, args=args,
                    deg_weight=deg_weight,
                    prev_cycling_deg=prev_cycling_deg)

            elif args.policy == "ppo":
                action = policy.select_action(state, evaluate=False)
                env_action = prepare_env_action(env, action, args)
                raw_env_action = env_action.copy()
                env_action, bh_cost, bh_blocked, bh_candidates = battery_health_action_shield(
                    env, env_action, args)
                env_action = apply_safety_residual_blend(env, state, env_action, args)
                debug_raw_action = raw_env_action
                debug_final_action = np.asarray(env_action, dtype=np.float64).reshape(-1)
                prev_cycling_deg = get_total_cycling_degradation(env) if args.deg_step_cycling_lambda != 0.0 else None
                next_state, reward, done, _, stats = step_with_prepared_action(env, env_action, args)
                reward -= float(args.bh_reward_lambda) * bh_cost
                reward, _, _ = apply_degradation_reward_shaping(
                    env=env, reward=reward, done=done, stats=stats, args=args,
                    prev_cycling_deg=prev_cycling_deg)

            elif args.policy in ['td3', 'pi_td3', 'pi_DDPG']:
                # Select action randomly or according to policy + add noise
                action = (
                    policy.select_action(state)
                    + np.random.normal(0, max_action *
                                       args.expl_noise, size=action_dim)
                ).clip(-max_action, max_action)
                env_action = prepare_env_action(env, action, args)
                raw_env_action = env_action.copy()
                env_action, bh_cost, bh_blocked, bh_candidates = battery_health_action_shield(
                    env, env_action, args)
                env_action = apply_safety_residual_blend(env, state, env_action, args)
                debug_raw_action = raw_env_action
                debug_final_action = np.asarray(env_action, dtype=np.float64).reshape(-1)
                prev_cycling_deg = get_total_cycling_degradation(env) if args.deg_step_cycling_lambda != 0.0 else None
                # Perform action
                next_state, reward, done, _, stats = step_with_prepared_action(env, env_action, args)
                reward -= float(args.bh_reward_lambda) * bh_cost
                _, volt_weight, deg_weight = get_curriculum_weights(curriculum_global_step, args)
                reward, _ = apply_curriculum_voltage_shaping(reward, stats, volt_weight, env, args)
                reward, _, _ = apply_degradation_reward_shaping(
                    env=env, reward=reward, done=done, stats=stats, args=args,
                    deg_weight=deg_weight,
                    prev_cycling_deg=prev_cycling_deg)
            else:
                raise ValueError("Policy not recognized.")

            if bool(getattr(args, 'ray_cbf_debug_voltage', False)) and debug_raw_action is not None:
                debug_steps = int(max(1, getattr(args, 'ray_cbf_debug_steps', 20)))
                step_idx = int(_safe_env_attr(env, 'current_step', 0))
                node_voltage = _safe_env_attr(env, 'node_voltage', None)
                has_violation = False
                if node_voltage is not None:
                    v = np.asarray(node_voltage)
                    if v.ndim == 2 and v.shape[1] > 0:
                        v_step = v[:, max(0, min(step_idx - 1, v.shape[1] - 1))]
                        vmin = float(getattr(args, 'ray_cbf_vmin', getattr(args, 'qp_guard_vmin', 0.95)))
                        vmax = float(getattr(args, 'ray_cbf_vmax', getattr(args, 'qp_guard_vmax', 1.05)))
                        has_violation = bool(np.any((v_step < vmin) | (v_step > vmax)))

                first_violation = has_violation and not bool(getattr(env, '_ray_cbf_debug_violation_logged', False))
                if step_idx <= debug_steps or first_violation:
                    last_safe = getattr(env, '_ray_cbf_last', {}).get('safe_action', debug_final_action)
                    _ray_cbf_debug_voltage(
                        env,
                        args,
                        label="train",
                        state=state_pre,
                        raw_action=debug_raw_action,
                        safe_action=last_safe,
                        final_action=debug_final_action,
                    )
                if first_violation:
                    setattr(env, '_ray_cbf_debug_violation_logged', True)

            if args.enable_battery_health:
                episode_bh_cost_raw += float(bh_cost)
                episode_bh_penalty += float(args.bh_reward_lambda) * bh_cost
                episode_bh_blocked += bh_blocked
                episode_bh_discharge_candidates += bh_candidates

            if args.policy == "ppo":
                policy.buffer.rewards.append(reward)
                policy.buffer.is_terminals.append(done)

            elif args.policy not in ["pi_td3", "pi_DDPG", "shac", 'reinforce', 'pi_sac', 'sapo']:
                # Store data in replay buffer
                if args.policy == 'td3':
                    replay_buffer.add(state, env_action, next_state,
                                      reward, float(done))
                else:
                    replay_buffer.add(state, action, next_state,
                                      reward, float(done))
            else:
                action_traj[episode_timesteps] = torch.FloatTensor(
                    action).to(device)
                state_traj[episode_timesteps] = torch.FloatTensor(
                    state).to(device)
                done_traj[episode_timesteps] = torch.FloatTensor(
                    [done]).to(device)
                reward_traj[episode_timesteps] = torch.FloatTensor(
                    [reward]).to(device)
                if args.policy == "sapo":
                    # Store log probabilities in trajectory
                    log_probs_traj[episode_timesteps] = torch.FloatTensor(
                        log_prob).to(device)

                if args.policy == "reinforce":
                    # print(f'log_prob: {log_prob}, entropy: {entropy} step: {episode_timesteps}')
                    log_probs_traj[episode_timesteps] = log_prob.to(device)
                    entropy_traj[episode_timesteps] = entropy.to(device)

            state = next_state
            episode_reward += reward
            curriculum_global_step += 1

            # Train agent after collecting sufficient data
            if t >= args.start_timesteps:

                start_time = time.time()
                if args.policy == 'sac' or args.policy == 'pi_sac':

                    if t % args.policy_freq == 0:
                        loss_dict = policy.train(
                            replay_buffer, args.batch_size, updates)
                        updates += 1
                    else:
                        loss_dict = None
                elif args.policy in ['shac', 'sapo']:
                    if t % args.policy_freq == 0:
                        loss_dict = policy.train(
                            replay_buffer, args.batch_size)

                elif args.policy == "reinforce":
                    pass

                elif args.policy == "ppo":
                    if t % (args.update_freq_PPO * simulation_length) == 0:
                        loss_dict = policy.train()
                    else:
                        loss_dict = None

                else:
                    loss_dict = policy.train(
                        replay_buffer, args.batch_size)

                if loss_dict is not None:
                    last_loss_dict = loss_dict

                if args.log_to_wandb and policy != "reinforce" and loss_dict is not None:

                    if not args.lightweight_wandb:
                        for key in loss_dict.keys():
                            wandb.log({f'train/{key}': loss_dict[key]},
                                    step=t)
                                                                            
                        wandb.log({
                            'train/time': time.time() - start_time, },
                            step=t)

            if done:

                if args.policy in ["pi_td3", "pi_DDPG", "shac", 'reinforce', 'pi_sac','sapo']:
                    # Store trajectory in replay buffer

                    if args.policy == "sapo":
                        # Store log probabilities and entropy in trajectory
                        replay_buffer.add(state_traj,
                                          action_traj,
                                          reward_traj,
                                          done_traj,
                                          log_probs=log_probs_traj,
                                          )
                        log_probs_traj = torch.zeros(
                            (simulation_length, 1)).to(device)
                    else:
                        replay_buffer.add(state_traj,
                                          action_traj,
                                          reward_traj,
                                          done_traj)

                    action_traj = torch.zeros(
                        (simulation_length, action_dim)).to(device)
                    state_traj = torch.zeros(
                        (simulation_length, state_dim)).to(device)
                    done_traj = torch.zeros((simulation_length, 1)).to(device)
                    reward_traj = torch.zeros(
                        (simulation_length, 1)).to(device)

                if args.policy == "reinforce":
                    start_time = time.time()
                    loss_dict = policy.train(
                        replay_buffer, args.batch_size)

                    action_traj.zero_()
                    state_traj.zero_()
                    reward_traj.zero_()
                    done_traj.zero_()
                    log_probs_traj.detach_()
                    entropy_traj.detach_()
                    log_probs_traj.zero_()
                    entropy_traj.zero_()

                    if args.log_to_wandb and not args.lightweight_wandb:

                        # log all loss_dict keys, but add train/ in front of their name
                        for key in loss_dict.keys():
                            wandb.log({f'train/{key}': loss_dict[key]},
                                      step=t)
                        wandb.log({
                            #    'train/physics_loss': loss_dict['physics_loss'],
                            'train/time': time.time() - start_time, },
                            step=t)

                print(
                    f"Total T: {t+1} Episode Num: {episode_num+1} Episode T: {episode_timesteps} Reward: {episode_reward:.3f}" +
                    f" Time: {time.time() - ep_start_time:.3f}")
                if args.enable_battery_health:
                    print(
                        f"  BatteryHealth -> cost_raw: {episode_bh_cost_raw:.4f}, "
                        f"penalty_weighted: {episode_bh_penalty:.4f}, "
                        f"blocked_discharge: {episode_bh_blocked}/{episode_bh_discharge_candidates}")
                # Reset environment
                state, _ = env.reset()
                ep_start_time = time.time()
                done = False

                episode_num += 1

                if args.log_to_wandb:
                    ep_logs = {'train_ep/episode_reward': episode_reward,
                               'train_ep/episode_num': episode_num}
                    if args.enable_battery_health:
                        ep_logs['train_ep/bh_cost_raw'] = episode_bh_cost_raw
                        ep_logs['train_ep/bh_penalty'] = episode_bh_penalty
                        ep_logs['train_ep/bh_blocked_discharge'] = episode_bh_blocked
                        ep_logs['train_ep/bh_discharge_candidates'] = episode_bh_discharge_candidates
                        ep_logs['train_ep/bh_block_rate'] = episode_bh_blocked / \
                            max(1, episode_bh_discharge_candidates)
                    wandb.log(ep_logs, step=t)

                episode_reward = 0
                episode_timesteps = -1
                episode_bh_cost_raw = 0.0
                episode_bh_penalty = 0.0
                episode_bh_blocked = 0
                episode_bh_discharge_candidates = 0

            # Evaluate episode
            if ((t + 1) % args.eval_freq == 0 and t + 100 >= args.start_timesteps):

                avg_reward, eval_stats = eval_policy(policy=policy,
                                                     args=args,
                                                     eval_config=eval_config,
                                                     config_file=config_file,
                                                     )
                evaluations.append(avg_reward)

                if evaluations[-1] > best_reward:
                    best_reward = evaluations[-1]

                    policy.save(f'saved_models/{exp_prefix}/model.best')

                if args.log_to_wandb:
                    eval_stats['eval_a/mean_reward'] = evaluations[-1]
                    eval_stats['eval_a/best_reward'] = best_reward

                    wandb.log(eval_stats,
                              step=t)

                if last_loss_dict is not None:
                    print(
                        "Train snapshot | "
                        f"actor_loss={last_loss_dict.get('actor_loss', float('nan')):.6f}, "
                        f"critic_loss={last_loss_dict.get('critic_loss', float('nan')):.6f}, "
                        f"current_q_mean={last_loss_dict.get('current_q_mean', float('nan')):.6f}, "
                        f"target_q_mean={last_loss_dict.get('target_q_mean', float('nan')):.6f}, "
                        f"actor_grad_norm={last_loss_dict.get('actor_grad_norm', float('nan')):.6f}, "
                        f"critic_grad_norm={last_loss_dict.get('critic_grad_norm', float('nan')):.6f}"
                    )
                    print(
                        "Train safety | "
                        f"ray_lambda_mean={last_loss_dict.get('ray_lambda_mean', float('nan')):.6f}, "
                        f"ray_lambda_min={last_loss_dict.get('ray_lambda_min', float('nan')):.6f}, "
                        f"ray_lambda_p05={last_loss_dict.get('ray_lambda_p05', float('nan')):.6f}, "
                        f"ray_lambda_p50={last_loss_dict.get('ray_lambda_p50', float('nan')):.6f}, "
                        f"ray_lambda_p95={last_loss_dict.get('ray_lambda_p95', float('nan')):.6f}, "
                        f"ray_shield_rate={last_loss_dict.get('ray_shield_activation_rate', float('nan')):.6f}, "
                        f"ray_backup_feasible_rate={last_loss_dict.get('ray_backup_feasible_rate', float('nan')):.6f}, "
                        f"ray_backup_max_violation={last_loss_dict.get('ray_backup_max_violation', float('nan')):.6f}, "
                        f"ray_ratio_nan_count={last_loss_dict.get('ray_ratio_nan_count', float('nan')):.6f}, "
                        f"ray_ratio_inf_count={last_loss_dict.get('ray_ratio_inf_count', float('nan')):.6f}"
                    )
                    print(
                        "Train action | "
                        f"raw_action_saturation_rate={last_loss_dict.get('raw_action_saturation_rate', float('nan')):.6f}, "
                        f"ray_action_delta_mean={last_loss_dict.get('ray_action_delta_mean', float('nan')):.6f}, "
                        f"raw_action_norm={last_loss_dict.get('raw_action_norm', float('nan')):.6f}, "
                        f"safe_action_norm={last_loss_dict.get('safe_action_norm', float('nan')):.6f}, "
                        f"mean_abs_safe_raw={last_loss_dict.get('mean_abs_safe_raw', float('nan')):.6f}"
                    )
                    print(
                        "Train repair | "
                        f"repair_active_rate={last_loss_dict.get('repair_active_rate', float('nan')):.6f}, "
                        f"repair_action_norm={last_loss_dict.get('repair_action_norm', float('nan')):.6f}, "
                        f"active_bus_count={last_loss_dict.get('active_bus_count', float('nan')):.1f}/{last_loss_dict.get('total_buses', 34.0):.0f}, "
                        f"constraint_reduction={last_loss_dict.get('constraint_reduction_ratio', float('nan')):.4f}, "
                        f"base_over_v={last_loss_dict.get('base_over_voltage_count', float('nan')):.1f}, "
                        f"base_under_v={last_loss_dict.get('base_under_voltage_count', float('nan')):.1f}"
                    )

    if args.log_to_wandb:
        wandb.finish()

    policy.save(f'saved_models/{exp_prefix}/model.last')

    # if 'runs_logger.csv' exists and run_name is in the dataframe, update the completeion status

    # open as dataframe

    # runs_logger = pd.read_csv('runs_logger.csv', index_col=0)
    # runs_logger.index = runs_logger.index.astype(str)
    # # update field complete of row with index [run_name] to True

    # if exp_prefix in runs_logger.index:
    #     run_name = exp_prefix
    #     print(f'Updating run {run_name} to complete...')
    #     runs_logger.loc[runs_logger.index ==
    #                     run_name, 'finished_training'] = True

    #     already_done = runs_logger.loc[runs_logger.index ==
    #                                    run_name, 'train_hours_done'].values
    #     runs_logger.loc[runs_logger.index == run_name,
    #                     'train_hours_done'] = already_done + args.time_limit_hours
    # else:
    #     run_name = exp_prefix.split('-')[0]
    #     if run_name in runs_logger.index:

    #         print(f'Updating run {run_name} to complete...')
    #         runs_logger.loc[runs_logger.index ==
    #                         run_name, 'finished_training'] = True

    #         already_done = runs_logger.loc[runs_logger.index ==
    #                                        run_name, 'train_hours_done'].values
    #         runs_logger.loc[runs_logger.index == run_name,
    #                         'train_hours_done'] = already_done + args.time_limit_hours

    #         # create a new row with index name run_name and the other columns from the old row
    #         runs_logger.loc[exp_prefix] = runs_logger.loc[runs_logger.index ==
    #                                                       run_name].values[0]
    #         # drop the old row
    #         runs_logger.drop(
    #             runs_logger.index[runs_logger.index == run_name], inplace=True)

    # save the dataframe
    # runs_logger.to_csv('runs_logger.csv')

    # if args.save_replay_buffer:
    #     print("Saving replay buffer for future training...")
    #     if not os.path.exists(f'replay_buffers/{exp_prefix}'):
    #         os.makedirs(f'replay_buffers/{exp_prefix}')

    #     with open(f'replay_buffers/{exp_prefix}/replay_buffer.pkl', 'wb') as f:
    #         pickle.dump(replay_buffer, f)

    #     # save a yaml file with timestep size
    #     with open(f'replay_buffers/{exp_prefix}/params.yaml', 'w') as file:
    #         yaml.dump({'timestep': t,
    #                    'best_reward': float(best_reward),
    #                    'episode_num': episode_num}, file)

    # if args.delete_replay_buffer:
    #     print("Deleting replay buffer...")
    #     if os.path.exists(f'replay_buffers/{exp_prefix}'):
    #         os.system(f'rm -r replay_buffers/{exp_prefix}')

    # print(f'Best reward: {best_reward}')
    # print(
    #     f'Total run-time: {time.strftime("%H:%M:%S", time.gmtime(time.time() - run_timer))}')

    # # run the batch_runer_continue.py script through os.system
    # os.system('python batch_runer_continue.py')
