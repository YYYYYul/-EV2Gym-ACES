#!/usr/bin/env python3
import argparse
import math
import os
import sys

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ev2gym.models.ev2gym_env import EV2Gym
from agent.state import V2G_grid_state_ModelBasedRL
from agent.reward import V2G_profitmaxV2, Grid_V2G_profitmaxV2, V2G_costs_simple, pst_V2G_profitmaxV2
from algorithms.TD3 import TD3
from train_soh import get_ray_cbf_safety_layer


class DummyReplayBuffer:
    def __init__(self, state_dim, action_dim, device):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device
        self._ready = False

    def add(self, state, action, next_state, reward, done):
        self.state = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        self.action = torch.as_tensor(action, dtype=torch.float32, device=self.device).unsqueeze(0)
        self.next_state = torch.as_tensor(next_state, dtype=torch.float32, device=self.device).unsqueeze(0)
        self.reward = torch.as_tensor([reward], dtype=torch.float32, device=self.device).unsqueeze(0)
        self.not_done = torch.as_tensor([1.0 - float(done)], dtype=torch.float32, device=self.device).unsqueeze(0)
        self._ready = True

    def sample(self, batch_size):
        if not self._ready:
            raise RuntimeError("DummyReplayBuffer has no samples.")
        return (
            self.state.repeat(batch_size, 1),
            self.action.repeat(batch_size, 1),
            self.next_state.repeat(batch_size, 1),
            self.reward.repeat(batch_size, 1),
            self.not_done.repeat(batch_size, 1),
        )


class SafetyLayerWrapper(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.calls = 0
        self.calls_no_grad = 0

    def forward(self, state, action):
        self.calls += 1
        if not action.requires_grad:
            self.calls_no_grad += 1
        return self.inner(state, action)


def build_env(config_file, scenario):
    if not os.path.isfile(config_file):
        candidate = os.path.join(REPO_ROOT, "config_files", config_file)
        if os.path.isfile(candidate):
            config_file = candidate

    if scenario == "v2g":
        reward_function = V2G_costs_simple
    elif scenario == "v2g_profitmax":
        reward_function = V2G_profitmaxV2
    elif scenario == "grid_v2g_profitmax":
        reward_function = Grid_V2G_profitmaxV2
    elif scenario == "pst_v2g_profitmax":
        reward_function = pst_V2G_profitmaxV2
    else:
        raise ValueError(f"Scenario not recognized: {scenario}")

    return EV2Gym(
        config_file=config_file,
        reward_function=reward_function,
        state_function=V2G_grid_state_ModelBasedRL,
    )


def _safe_numpy(x):
    x = np.asarray(x)
    return x.reshape(-1)


def compute_linear_voltage_stats(layer, state, action):
    state_t = torch.as_tensor(state, dtype=torch.float32)
    action_t = torch.as_tensor(action, dtype=torch.float32)
    state_t = layer._ensure_batch(state_t)
    action_t = layer._ensure_batch(action_t)

    current_capacity = layer._parse_state(state_t)
    if current_capacity is None:
        return 0, 0.0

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

    bus_injection_kw = torch.matmul(p_dir_kw, layer.bus_action_matrix.t())
    voltage_dir = torch.matmul(bus_injection_kw, layer.voltage_sensitivity.t())
    base_voltage = layer.voltage_offset.unsqueeze(0).expand_as(voltage_dir)

    v_pred = base_voltage + voltage_dir
    v_max = layer.vmax
    v_min = layer.vmin

    upper_violation = torch.clamp(v_pred - v_max, min=0.0)
    lower_violation = torch.clamp(v_min - v_pred, min=0.0)
    violation = torch.maximum(upper_violation, lower_violation)

    violation_count = int((violation > layer.eps).sum().item())
    violation_max = float(violation.max().item()) if violation.numel() else 0.0
    return violation_count, violation_max


def single_batch_gradient_check(policy, layer, state, batch_size):
    state_batch = np.repeat(state[None, :], batch_size, axis=0)
    state_t = torch.as_tensor(state_batch, dtype=torch.float32, device=policy.device)

    raw = policy.actor(state_t)
    safe, cert = layer(state_t, raw)
    q = policy.critic.Q1(state_t, safe)
    loss = -q.mean()

    policy.actor_optimizer.zero_grad()
    loss.backward()

    grad_norm = 0.0
    for p in policy.actor.parameters():
        if p.grad is not None:
            grad_norm += p.grad.data.norm(2).item() ** 2
    grad_norm = math.sqrt(grad_norm)

    safe_nan = torch.isnan(safe).sum().item()
    safe_inf = torch.isinf(safe).sum().item()

    lambda_vals = cert.get("lambda", None) if isinstance(cert, dict) else None
    if lambda_vals is None:
        lambda_mean = float("nan")
        lambda_min = float("nan")
        lambda_max = float("nan")
        lambda_nan = float("nan")
        lambda_inf = float("nan")
    else:
        lambda_mean = lambda_vals.mean().item()
        lambda_min = lambda_vals.min().item()
        lambda_max = lambda_vals.max().item()
        lambda_nan = torch.isnan(lambda_vals).sum().item()
        lambda_inf = torch.isinf(lambda_vals).sum().item()

    backup_feasible = cert.get("backup_feasible", None) if isinstance(cert, dict) else None
    backup_feasible_rate = backup_feasible.float().mean().item() if backup_feasible is not None else float("nan")

    ratio_nan = cert.get("ratio_nan_count", None) if isinstance(cert, dict) else None
    ratio_inf = cert.get("ratio_inf_count", None) if isinstance(cert, dict) else None

    ratio_nan_mean = ratio_nan.float().mean().item() if ratio_nan is not None else float("nan")
    ratio_inf_mean = ratio_inf.float().mean().item() if ratio_inf is not None else float("nan")

    metrics = {
        "safe_grad_fn": str(safe.grad_fn),
        "actor_grad_norm": grad_norm,
        "lambda_mean": lambda_mean,
        "lambda_min": lambda_min,
        "lambda_max": lambda_max,
        "lambda_nan_count": lambda_nan,
        "lambda_inf_count": lambda_inf,
        "backup_feasible_rate": backup_feasible_rate,
        "ratio_nan_count": ratio_nan_mean,
        "ratio_inf_count": ratio_inf_mean,
        "safe_nan_count": float(safe_nan),
        "safe_inf_count": float(safe_inf),
        "raw_action_norm": raw.norm(dim=1).mean().item(),
        "safe_action_norm": safe.norm(dim=1).mean().item(),
        "mean_abs_action_delta": (safe - raw).abs().mean().item(),
    }

    passed = (
        safe.grad_fn is not None
        and grad_norm > 1e-8
        and lambda_nan == 0
        and lambda_inf == 0
        and safe_nan == 0
        and safe_inf == 0
        and backup_feasible_rate == 1.0
    )

    return passed, metrics


def ray_cbf_numerical_stress(layer, state, action_dim):
    tests = {
        "zeros": np.zeros((1, action_dim), dtype=np.float32),
        "ones": np.ones((1, action_dim), dtype=np.float32),
        "neg_ones": -np.ones((1, action_dim), dtype=np.float32),
        "rand_uniform": np.random.uniform(-1.0, 1.0, size=(1, action_dim)).astype(np.float32),
        "tanh_large": np.tanh(10.0 * np.random.randn(1, action_dim)).astype(np.float32),
    }

    results = {}
    all_ok = True

    for name, raw_action in tests.items():
        state_t = torch.as_tensor(state, dtype=torch.float32)
        action_t = torch.as_tensor(raw_action, dtype=torch.float32)
        safe, cert = layer(state_t, action_t)

        lambda_vals = cert.get("lambda", None) if isinstance(cert, dict) else None
        lambda_nan = torch.isnan(lambda_vals).sum().item() if lambda_vals is not None else float("nan")
        lambda_inf = torch.isinf(lambda_vals).sum().item() if lambda_vals is not None else float("nan")

        safe_nan = torch.isnan(safe).sum().item()
        safe_inf = torch.isinf(safe).sum().item()

        ratio_nan = cert.get("ratio_nan_count", None) if isinstance(cert, dict) else None
        ratio_inf = cert.get("ratio_inf_count", None) if isinstance(cert, dict) else None

        ratio_nan_mean = ratio_nan.float().mean().item() if ratio_nan is not None else float("nan")
        ratio_inf_mean = ratio_inf.float().mean().item() if ratio_inf is not None else float("nan")

        violation_count, violation_max = compute_linear_voltage_stats(layer, state_t, action_t)

        ok = (
            lambda_nan == 0
            and lambda_inf == 0
            and safe_nan == 0
            and safe_inf == 0
            and ratio_nan_mean == 0.0
            and ratio_inf_mean == 0.0
            and violation_count == 0
        )
        all_ok = all_ok and ok

        results[name] = {
            "lambda_mean": lambda_vals.mean().item() if lambda_vals is not None else float("nan"),
            "lambda_min": lambda_vals.min().item() if lambda_vals is not None else float("nan"),
            "lambda_max": lambda_vals.max().item() if lambda_vals is not None else float("nan"),
            "lambda_nan": lambda_nan,
            "lambda_inf": lambda_inf,
            "safe_nan": safe_nan,
            "safe_inf": safe_inf,
            "ratio_nan": ratio_nan_mean,
            "ratio_inf": ratio_inf_mean,
            "linear_violation_count": violation_count,
            "linear_violation_max": violation_max,
        }

    return all_ok, results


def td3_target_safety_check(policy, layer, state_dim, action_dim):
    wrapper = SafetyLayerWrapper(layer)
    policy.safety_layer = wrapper
    policy.safety_layer_requires_state = True

    state = torch.randn(state_dim)
    next_state = torch.randn(state_dim)
    action = torch.zeros(action_dim)
    reward = 0.0
    done = 0.0

    buffer = DummyReplayBuffer(state_dim, action_dim, policy.device)
    buffer.add(state.cpu().numpy(), action.cpu().numpy(), next_state.cpu().numpy(), reward, done)

    loss_dict = policy.train(buffer, batch_size=1)

    passed = wrapper.calls_no_grad > 0
    metrics = {
        "safety_layer_calls": wrapper.calls,
        "safety_layer_calls_no_grad": wrapper.calls_no_grad,
        "target_q_mean": loss_dict.get("target_q_mean", float("nan")),
    }
    return passed, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--scenario", default="grid_v2g_profitmax")
    parser.add_argument("--policy", default="td3")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--enable_ray_cbf", type=int, default=1)
    parser.add_argument("--ray_cbf_vmin", type=float, default=0.95)
    parser.add_argument("--ray_cbf_vmax", type=float, default=1.05)
    parser.add_argument("--ray_cbf_tau", type=float, default=0.99)
    parser.add_argument("--ray_cbf_allow_discharge", action="store_true")
    parser.add_argument("--ray_cbf_battery_capacity", type=float, default=50.0)
    parser.add_argument("--ray_cbf_min_battery_capacity", type=float, default=10.0)
    args = parser.parse_args()

    device = torch.device(args.device)
    env = build_env(args.config, args.scenario)

    state, _ = env.reset()
    state = _safe_numpy(state)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    policy = TD3(state_dim=state_dim, action_dim=action_dim, max_action=1.0, device=device)

    layer = get_ray_cbf_safety_layer(env, args)
    if layer is None:
        raise RuntimeError("Ray-CBF layer could not be built. Check env/grid configuration.")

    layer = layer.to(device)
    layer.train(True)

    single_ok, single_metrics = single_batch_gradient_check(policy, layer, state, args.batch_size)
    print("[PASS] single_batch_gradient_check" if single_ok else "[FAIL] single_batch_gradient_check")
    for k, v in single_metrics.items():
        print(f"  {k}: {v}")

    stress_ok, stress_results = ray_cbf_numerical_stress(layer, state, action_dim)
    print("[PASS] ray_cbf_numerical_check" if stress_ok else "[FAIL] ray_cbf_numerical_check")
    for name, metrics in stress_results.items():
        print(f"  [{name}]")
        for k, v in metrics.items():
            print(f"    {k}: {v}")

    td3_ok, td3_metrics = td3_target_safety_check(policy, layer, state_dim, action_dim)
    print("[PASS] td3_target_safety_check" if td3_ok else "[FAIL] td3_target_safety_check")
    for k, v in td3_metrics.items():
        print(f"  {k}: {v}")

    all_ok = single_ok and stress_ok and td3_ok
    if all_ok:
        print("[PASS] preflight_checks")
    else:
        print("[FAIL] preflight_checks")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
