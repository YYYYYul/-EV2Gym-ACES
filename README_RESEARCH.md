# README_RESEARCH.md — DTMF Project Research Documentation

> **Project**: Decoupled Two-Module Framework for Degradation-Aware and Safety-Constrained V2G Dispatch
> **Based on**: EV2Gym simulation environment (PI-TD3 from [arxiv:2510.12335](https://arxiv.org/abs/2510.12335))
> **Status**: Basic modules complete → entering formal experiment phase
> **Git tag**: `v0.1-basic-modules` (commit `efa16be`)

---

## 1. Research Problem

Vehicle-to-Grid (V2G) dispatch must balance three conflicting objectives:
1. **Economic return** — profit from energy arbitrage
2. **Battery health** — minimizing cumulative, irreversible capacity fade from discharge cycles
3. **Grid voltage safety** — maintaining bus voltages within [0.95, 1.05] p.u.

**Core insight**: Battery degradation (per-EV electrochemical process) and voltage stability (per-bus power-flow constraint) operate on **fundamentally different physical scales**. Compressing both into a scalar RL reward function loses per-action safety guarantees and prevents independent adjustment.

## 2. Proposed Method: DTMF

The **Decoupled Two-Module Framework (DTMF)** separates battery-side and grid-side protection:

### Module 1: DA-BHF (Degradation-Aware Battery Health Filter)
- **Where**: Battery side (per-EV)
- **What**: Explicit degradation cost model evaluates each discharge action
- **How**: Blocks discharge when `C_deg > Revenue × (1 + δ)`
  - `C_deg = E_disch × c_kWh × (1 + β_soc·R_soc + β_dep·I_dep)`
  - SOC-dependent risk + departure urgency protection
- **Key property**: Every blocked discharge is **traceable** to a specific physical cause (low SOC, high degradation risk, or departure urgency)
- **Key property**: Protection intensity **independently adjustable** without retraining

### Module 2: TADSP (Topology-Aware Differentiable Safety Projection)
- **Where**: Grid side (per-bus)
- **What**: Linearized voltage sensitivity model (K-matrix) + differentiable safety projection (Ray-CBF)
- **Core innovation**: **Topology-aware active constraint selection**
  - Bus risk score: `score_b = |v_b - v_bound| + α·Σ|K_bj|`
  - Dynamically selects top-k most critical buses for monitoring
  - Reduces safety projection complexity from **O(n²) → O(k·n)**
- **Key property**: Maintains voltage at **baseline-comparable** levels (not "dramatic improvement")

### Architecture
```
TD3 Actor → raw action a_raw
  → Module 1 (DA-BHF): per-EV degradation gating → a_health
  → Module 2 (TADSP): bus-level safety projection → a_safe
  → Environment execution
```

**Decoupling**: Two modules act on different physical domains, share no parameters or gradients, can be independently enabled/tuned/upgraded.

## 3. Code Architecture

```
EV2Gym_first_seconding/
├── train_soh.py          ← MAIN training script (DTMF, all ablation switches)
├── train.py              ← Original training script (baseline reference)
├── evaluator_soh.py      ← Enhanced evaluator (25-episode protocol)
├── evaluator.py          ← Original evaluator
├── agent/                ← RL agent components
│   ├── reward.py         ← Grid_V2G_profitmaxV2 (ACTIVE reward function)
│   ├── state.py          ← V2G_grid_state_ModelBasedRL
│   ├── transition_fn.py  ← State transition function
│   └── loss_fn.py        ← Loss function
├── algorithms/           ← RL algorithm implementations
│   ├── TD3.py            ← TD3 (PRIMARY algorithm)
│   ├── pi_TD3.py         ← Physics-Informed TD3
│   ├── SAC/              ← SAC variants
│   └── ...               ← PPO, DDPG, SAPO, SHAC, etc.
├── ev2gym/               ← V2G simulation environment
│   ├── models/           ← EV, Grid, Charger, Transformer models
│   ├── data/             ← Price/load/arrival datasets (~46MB)
│   ├── baselines/        ← Gurobi/MPC optimization baselines
│   └── visuals/          ← Plotting and rendering
├── config_files/         ← YAML experiment configurations
├── scripts/              ← Experiment scripts, debugging, feasibility tests
├── runners/              ← Batch experiment runners
├── results_analysis/     ← Post-processing, metrics, plotting
└── paper/                ← LaTeX paper source (5 chapters + main.tex)
```

## 4. Key Configuration

### 4.1 Environment Config (`config_files/v2g_grid_150_300.yaml`)
```yaml
timescale: 15             # minutes per step
simulation_length: 300    # steps per episode
number_of_charging_stations: 150
simulate_grid: True
network_info:
  bus_info_file: './ev2gym/data/network_data/node_34/Nodes_34.csv'
  branch_info_file: './ev2gym/data/network_data/node_34/Lines_34.csv'
pf_solver: 'Laurent'
```

### 4.2 Reward Function (`agent/reward.py` → `Grid_V2G_profitmaxV2`)
```python
reward = total_costs                          # system profit
       + user_costs                           # satisfaction penalty (× satisfaction_scale)
       + voltage_penalty_weight × loss_v      # voltage penalty
```
Key parameters (set via `train_soh.py` argparse → `configure_reward_satisfaction_scale()`):
- `reward_satisfaction_scale` (default 1.0)
- `voltage_penalty_weight` (default 5000)
- `enable_profit_floor` (default False)

### 4.3 Module Switches (all in `train_soh.py` argparse)

| Switch | Default | Effect |
|--------|---------|--------|
| `--enable_ray_cbf` | 1 | Module 2 (TADSP) ON/OFF |
| `--enable_battery_health` | False | Module 1 (DA-BHF) ON/OFF |
| `--bh_enable_shield` | False | DA-BHF discharge gating |
| `--ray_cbf_topk_buses` | None | k for active constraint selection (None=all 34) |
| `--enable_uv_rescue` | False | Under-voltage rescue mechanism |
| `--enable_vsdg` | False | Voltage-support discharge guidance |
| `--ray_cbf_repair_strength` | 0.0 | Topology-aware repair (0=disabled) |

## 5. Experiment Protocols

### 5.1 Evaluation Protocol (FROZEN)
- **Episodes**: 25 replay files
- **Steps per episode**: 300 (15-min timescale = 75 hours)
- **Metrics collected per episode**: degradation, voltage violations (under/over split), satisfaction, profit
- **Aggregation**: mean ± std across 25 episodes

### 5.2 Ablation Matrix (A/B/C/D)

| Config | Alias | DA-BHF | TADSP | Purpose |
|--------|-------|--------|-------|---------|
| A | Pure TD3 | OFF | OFF | Baseline |
| B | M1 Only | ON | OFF | Isolate DA-BHF effect |
| C | M2 Only | OFF | ON | Isolate TADSP effect |
| D | Full DTMF | ON | ON | Combined effect |

### 5.3 Training Protocol
- Algorithm: TD3
- Actor hidden dims: [512, 256] (configurable via `--td3_hidden_dim1`, `--td3_hidden_dim2`)
- Training steps: 500,000 (typical)
- Evaluation frequency: every 5,000 steps
- Seeds: 0, 1, 42 (for final multi-seed validation)

## 6. Paper Narrative Summary

| Chapter | Core Message |
|---------|-------------|
| **Ch1** (Introduction) | V2G needs decoupled battery+grid protection; existing RL lacks per-action guarantees |
| **Ch2** (Related Work) | Six sub-areas reviewed; three interconnected gaps identified |
| **Ch3** (Methodology) | DTMF = DA-BHF (per-EV degradation gating) + TADSP (per-bus topology-aware safety projection) |
| **Ch4** (Experiments) | A/B/C/D ablation + top-k sweep + convergence analysis |
| **Ch5** (Conclusion) | Decoupling enables independent tuning; degradation↓, voltage preserved, scalable via top-k |

**Narrative constraints** (DO NOT VIOLATE):
1. Voltage is **baseline-preserving** — NOT "significantly reduced"
2. Degradation is the **primary improvement** — but NOT "solved"
3. Satisfaction/profit are **constraints** — NOT maximization targets
4. Active constraint selection is the **key method innovation** (O(n²)→O(k·n))

## 7. Getting Started

### 7.1 Environment Setup
```bash
conda env create -f environment.yml
conda activate ev2gym
pip install -r requirements.txt
```

### 7.2 Run Baseline Training
```bash
python train.py --config v2g_grid_150_300.yaml --policy td3 --seed 0
```

### 7.3 Run DTMF Training (Full)
```bash
python train_soh.py \
    --config v2g_grid_150_300.yaml \
    --policy td3 \
    --seed 0 \
    --enable_battery_health \
    --bh_enable_shield \
    --enable_ray_cbf 1 \
    --ray_cbf_topk_buses 34 \
    --reward_satisfaction_scale 1.0 \
    --voltage_penalty_weight 5000
```

### 7.4 Run Ablation Configurations
```bash
# A: Pure TD3 baseline
python train_soh.py --enable_ray_cbf 0 --seed 0

# B: M1 Only (DA-BHF)
python train_soh.py --enable_ray_cbf 0 --enable_battery_health --bh_enable_shield --seed 0

# C: M2 Only (TADSP)
python train_soh.py --enable_ray_cbf 1 --ray_cbf_topk_buses 34 --seed 0

# D: Full DTMF
python train_soh.py --enable_ray_cbf 1 --ray_cbf_topk_buses 34 \
    --enable_battery_health --bh_enable_shield --seed 0
```

## 8. Key Results (Placeholder)

| Metric | Pure TD3 (A) | Full DTMF (D) | Direction |
|--------|-------------|---------------|-----------|
| Battery Degradation | [BASELINE] | [DEGRADATION_PLACEHOLDER]% lower | ↓ |
| Voltage Violations | [BASELINE] | within [VOLTAGE_PLACEHOLDER]% of baseline | ≈ |
| User Satisfaction | [BASELINE] | comparable | ≈ |
| System Profit | [BASELINE] | comparable | ≈ |
| CRR (k=XX) | 0% | [CRR_PLACEHOLDER]% | N/A |

> All results use 25-episode evaluation protocol. Final numbers pending top-k sweep experiment.

## 9. Documentation Index

| Document | Purpose |
|----------|---------|
| `CLAUDE.md` | AI behavior protocol + experiment specification |
| `GIT_MANAGEMENT_PLAN.md` | Git branch/tag/commit strategy |
| `EXPERIMENT_LOG_TEMPLATE.md` | Template for recording each experiment |
| `RESULT_FREEZE_CHECKLIST.md` | Pre-submission freeze verification |
| `paper/main.tex` | Compilable paper (5 chapters) |
| `paper/ABSTRACT_PLANNING_REPORT.md` | Abstract planning with literature study |
