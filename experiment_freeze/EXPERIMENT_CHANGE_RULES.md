# EXPERIMENT_CHANGE_RULES.md

> **Baseline**: `eval_150cs_-1tr_v2g_grid_150_300_1_algos_25_exp_2026_04_03_983938-base_A`
> **Principle**: All subsequent experiments MUST inherit from this frozen baseline. Only ONE variable may change per experiment.

---

## 1. Core Rule

```
Every experiment = Baseline + Δ(ONE variable)
```

If you need to change two variables → run two separate experiments.

---

## 2. Allowed Changes (CONTROLLED)

These variables MAY be modified, ONE per experiment.

### 2.1 Module Switches

| Variable | CLI Argument | Allowed Values | Baseline |
|----------|-------------|----------------|----------|
| M1 (DA-BHF) ON/OFF | `--enable_battery_health` + `--bh_enable_shield` | True/False | False |
| M2 (TADSP) ON/OFF | `--enable_ray_cbf` | 0/1 | 0 (OFF) |

### 2.2 DA-BHF Parameters (when M1=ON)

| Variable | CLI Argument | Allowed Range | Baseline |
|----------|-------------|---------------|----------|
| Degradation cost (EUR/kWh) | `--bh_deg_cost_per_kwh` | [0.01, 1.0] | N/A (M1 OFF) |
| SOC floor | `--bh_soc_floor` | [0.15, 0.50] | N/A |
| SOC risk coefficient | `--bh_soc_risk_coeff` | [0.5, 5.0] | N/A |
| Departure risk coefficient | `--bh_departure_risk_coeff` | [0.0, 3.0] | N/A |
| Departure guard steps | `--bh_departure_guard_steps` | [2, 16] | N/A |
| Profit margin | `--bh_profit_margin` | [0.0, 0.5] | N/A |

### 2.3 TADSP Parameters (when M2=ON)

| Variable | CLI Argument | Allowed Values | Baseline |
|----------|-------------|----------------|----------|
| **Top-k buses** | `--ray_cbf_topk_buses` | 5, 10, 15, 20, 25, 34 | N/A (M2 OFF) |
| UV rescue ON/OFF | `--enable_uv_rescue` | True/False | N/A |
| VSDG ON/OFF | `--enable_vsdg` | True/False | N/A |
| Repair strength | `--ray_cbf_repair_strength` | [0.0, 1.0] | N/A |

### 2.4 Reward Shaping

| Variable | CLI Argument | Allowed Range | Baseline |
|----------|-------------|---------------|----------|
| Voltage penalty weight | `--voltage_penalty_weight` | [1000, 50000] | UNKNOWN (likely 50000) |
| Satisfaction scale | `--reward_satisfaction_scale` | [0.5, 10.0] | N/A (train.py only) |
| Profit floor ON/OFF | `--enable_profit_floor` | True/False | N/A (train.py only) |

### 2.5 Seed

| Variable | Values | Baseline |
|----------|--------|----------|
| Seed | 0, 1, 42 (primary), any int | 0 |

### 2.6 Training Parameters

| Variable | CLI Argument | Allowed Range | Baseline |
|----------|-------------|---------------|----------|
| Training steps | `--max_timesteps` | [100000, 10000000] | 10,000,000 |
| Learning rate | `--lr` | [1e-5, 1e-3] | 0.0003 |
| Hidden dim | `--mlp_hidden_dim` | [64, 128, 256, 512] | 128 |

---

## 3. Forbidden Changes (FROZEN)

These MUST NOT change in any experiment that compares to baseline.

| Category | Frozen Items |
|----------|-------------|
| **Environment** | EV2Gym simulator, Laurent solver, IEEE 34-bus, 150 ports, 300 steps, 15-min timescale |
| **Scenario** | public, weekdays, spawn_multiplier=5, EV 70kWh, year=2022 |
| **Reward function** | `Grid_V2G_profitmaxV2` |
| **State function** | `V2G_grid_state_ModelBasedRL` |
| **Evaluation** | 25 episodes, same replay files, same evaluator script |
| **Base algorithm** | TD3 (not SAC, not PPO) |
| **Config file** | `config_files/v2g_grid_150_300.yaml` (or identical copy) |

---

## 4. Explicitly FORBIDDEN Multi-Variable Changes

```
❌ enable_ray_cbf=1 + enable_battery_health=1    → run as two experiments (C and B)
❌ topk=10 + reduce voltage_penalty_weight        → run as two experiments
❌ enable_ray_cbf=1 + change seed                 → run as two experiments
❌ M1=ON + change bh_soc_floor + change bh_deg_cost_per_kwh → three experiments
```

---

## 5. Valid Experiment Templates

### Template A: Ablation
```
Changed: --enable_battery_health True --bh_enable_shield True  (M1 ON)
Fixed:   seed=0, enable_ray_cbf=0, all other params = baseline
Maps to: Ablation B (M1 Only)
```

### Template B: Top-k Sweep
```
Changed: --ray_cbf_topk_buses 10
Fixed:   seed=0, enable_ray_cbf=1, enable_battery_health=1, bh_enable_shield=1
Maps to: EXP_TOPK_K10
```

### Template C: Seed Validation
```
Changed: --seed 42
Fixed:   Everything else = baseline config
Maps to: multi-seed validation
```

### Template D: Parameter Sensitivity
```
Changed: --bh_soc_risk_coeff 3.0
Fixed:   seed=0, enable_ray_cbf=1, enable_battery_health=1, bh_enable_shield=1
Maps to: EXP_SENS_SOC_RISK_HIGH
```

---

## 6. Experiment Inheritance Chain

```
Frozen Baseline (A: Pure TD3, seed=0)
  │
  ├── EXP_B: M1 ON (DA-BHF only)          ← Δ = enable M1
  ├── EXP_C: M2 ON (TADSP only)           ← Δ = enable M2
  ├── EXP_D: M1+M2 ON (Full DTMF)         ← Δ = both ON (vs A) [exception: this is the D config]
  │     │
  │     ├── EXP_D_seed1                    ← Δ = seed (vs D)
  │     ├── EXP_D_seed42                   ← Δ = seed (vs D)
  │     ├── EXP_TOPK_K5                    ← Δ = topk (vs D with k=34)
  │     ├── EXP_TOPK_K10                   ← Δ = topk
  │     ├── EXP_TOPK_K15                   ← Δ = topk
  │     ├── EXP_TOPK_K20                   ← Δ = topk
  │     ├── EXP_TOPK_K25                   ← Δ = topk
  │     ├── EXP_SENS_SOC_RISK_LOW          ← Δ = bh_soc_risk_coeff
  │     └── EXP_SENS_SOC_RISK_HIGH         ← Δ = bh_soc_risk_coeff
  │
  └── EXP_A_seed1 (Pure TD3, seed=1)      ← Δ = seed (vs A)
  └── EXP_A_seed42 (Pure TD3, seed=42)    ← Δ = seed (vs A)
```

---

## 7. Pre-Experiment Checklist

Before running ANY experiment:

```
[ ] This experiment changes ONE variable from baseline: _______________
[ ] All other variables are at baseline values
[ ] Baseline checkpoint is NOT being overwritten
[ ] Output directory is NEW (not reusing baseline dir)
[ ] Experiment is logged in docs/experiment-log.md
[ ] Git commit is recorded
[ ] Hypothesis is stated
```

---

## 8. Result Comparison Protocol

When reporting results:

```
Baseline (FROZEN):  deg=0.034, volt=114.0, sat=0.9286, profit=-2379.43
This experiment:    deg=_____, volt=_____, sat=_____, profit=_____
Δ vs baseline:      deg=±__%, volt=±__%, sat=±__%, profit=±__%
```
