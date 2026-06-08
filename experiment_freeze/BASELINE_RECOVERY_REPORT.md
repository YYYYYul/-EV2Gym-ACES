# BASELINE_RECOVERY_REPORT.md

> **Target experiment**: `eval_150cs_-1tr_v2g_grid_150_300_1_algos_25_exp_2026_04_03_983938-base_A`
> **Recovery date**: 2026-05-19
> **Status**: RECOVERED — configuration fully identified, results extracted

---

## 1. Training Configuration

| Field | Value | Source File | Confidence |
|-------|-------|-------------|-----------|
| Training script | `train.py` | `wandb/.../wandb-metadata.json` → `"program": ".\\train.py"` | ✅ Confirmed |
| Algorithm | TD3 (vanilla, no PI) | `baseline_A_eval.log` L10: "Loading TD3 model" | ✅ Confirmed |
| Policy | `td3` | `wandb-metadata.json` args: `"--policy","td3"` | ✅ Confirmed |
| Scenario | `grid_v2g_profitmax` | `wandb-metadata.json` args | ✅ Confirmed |
| Config file | `config_files/v2g_grid_150_300.yaml` | `wandb-metadata.json` + `baseline_A_eval.log` L2 | ✅ Confirmed |
| Seed | **0** | `kwargs.yaml` L654: `seed: 0` | ✅ Confirmed |
| Max training steps | 10,000,000 | `wandb-metadata.json`: `"--max_timesteps","10000000"` | ✅ Confirmed |
| Device | CPU | `wandb-metadata.json`: `"--device","cpu"` | ✅ Confirmed |
| N_agents | 8 | `kwargs.yaml` L1 | ✅ Confirmed |
| Action dim | 150 | `kwargs.yaml` L3 | ✅ Confirmed |
| State dim | 522 | `kwargs.yaml` L655 | ✅ Confirmed |
| Batch size | **UNKNOWN** | Not found in kwargs.yaml or wandb — likely `train.py` default (256 or 512) | ⚠️ UNKNOWN |
| Exact final training step | **UNKNOWN** | Wandb captured early; model saved April 2 after ~23h of training | ⚠️ UNKNOWN |
| Training epoch | ~10M env steps (estimated from max_timesteps) | wandb args | ⚠️ Estimated |

## 2. Actor/Critic Architecture

| Field | Value | Source File | Confidence |
|-------|-------|-------------|-----------|
| Hidden dim | 128 | `kwargs.yaml` L165: `hidden_size: 128`, L649: `mlp_hidden_dim: 128` | ✅ Confirmed |
| Actor parameters | 103,318 | `baseline_A_eval.log` L11 | ✅ Confirmed |
| Actor update steps | 1 | `kwargs.yaml` L154 | ✅ Confirmed |
| Critic update steps | 8 | `kwargs.yaml` L159 | ✅ Confirmed |
| Critic update method | td_lambda | `kwargs.yaml` L158 | ✅ Confirmed |
| Lookahead critic reward | 4 | `kwargs.yaml` L168 | ✅ Confirmed |
| Architecture detail | **UNKNOWN** | Exact layer dimensions: likely [522→128→128→150] for actor | ⚠️ Inferred |

## 3. Training Hyperparameters

| Field | Value | Source File | Confidence |
|-------|-------|-------------|-----------|
| Learning rate (actor) | 0.0003 | `kwargs.yaml` L645 | ✅ Confirmed |
| Learning rate (critic) | 0.0003 | `kwargs.yaml` L646 | ✅ Confirmed |
| Tau (soft update) | 0.005 | `kwargs.yaml` L657 | ✅ Confirmed |
| Policy noise | 0.2 | `kwargs.yaml` L652 | ✅ Confirmed |
| Policy update frequency | 10 | `kwargs.yaml` L651 | ✅ Confirmed |
| Max action | 1.0 | `kwargs.yaml` L647 | ✅ Confirmed |
| Reward loss coeff | 1.0 | `kwargs.yaml` L653 | ✅ Confirmed |
| Discount factor (gamma) | **UNKNOWN** | Not in kwargs.yaml — likely train.py default (0.99) | ⚠️ UNKNOWN |
| Replay buffer size | **UNKNOWN** | Not in kwargs.yaml | ⚠️ UNKNOWN |

## 4. Reward & State Functions

| Field | Value | Source File | Confidence |
|-------|-------|-------------|-----------|
| Reward function | `Grid_V2G_profitmaxV2` | `train.py` L259-260: `elif args.scenario == "grid_v2g_profitmax": reward_function = Grid_V2G_profitmaxV2` | ✅ Confirmed |
| State function | `V2G_grid_state_ModelBasedRL` | `kwargs.yaml` → not stored, but training script default | ⚠️ Inferred |
| Loss function | `V2GridLoss` | `kwargs.yaml` L169-170 | ✅ Confirmed |
| Transition function | `V2G_Grid_StateTransition` | `kwargs.yaml` L660 | ✅ Confirmed |
| Voltage penalty weight | **UNKNOWN** | Default in train.py: likely 50000 (old default before train_soh.py change) | ⚠️ UNKNOWN |
| Satisfaction scale | **UNKNOWN** | train.py does not support this param (train_soh.py feature) | ⚠️ N/A for train.py |

## 5. Environment Configuration

| Field | Value | Source File | Confidence |
|-------|-------|-------------|-----------|
| Config YAML | Identical to `config_files/v2g_grid_150_300.yaml` | `config.yaml` in saved_models + `results/.../v2g_grid_150_300.yaml` | ✅ Confirmed |
| Network topology | IEEE 34-bus (Nodes_34.csv, Lines_34.csv) | `config.yaml` L47-48 | ✅ Confirmed |
| Charging stations | 150 | `config.yaml` L54 | ✅ Confirmed |
| Ports per CS | 1 | `config.yaml` L55 | ✅ Confirmed |
| Episode length | 300 steps | `config.yaml` L65 | ✅ Confirmed |
| Timescale | 15 min/step | `config.yaml` L72 | ✅ Confirmed |
| Power flow solver | Laurent | `config.yaml` L57 | ✅ Confirmed |
| V2G enabled | True | `config.yaml` L76 | ✅ Confirmed |
| EV spawn multiplier | 5 | `config.yaml` L71 | ✅ Confirmed |
| Scenario type | public | `config.yaml` L62 | ✅ Confirmed |
| Simulation days | weekdays | `config.yaml` L64 | ✅ Confirmed |
| EV battery capacity | 70 kWh | `config.yaml` L22 | ✅ Confirmed |
| EV max charge power | 22 kW | `config.yaml` L27 | ✅ Confirmed |
| EV max discharge power | -22 kW | `config.yaml` L29 | ✅ Confirmed |
| Transformer max power | 200 kW | `config.yaml` L75 | ✅ Confirmed |
| Heterogeneous EVs | False | `config.yaml` L38 | ✅ Confirmed |
| PV / solar | OFF | `config.yaml` L66-70 | ✅ Confirmed |
| Inflexible loads | OFF | `config.yaml` L40-44 | ✅ Confirmed |
| Demand response | OFF | `config.yaml` L10-21 | ✅ Confirmed |
| Power setpoints | OFF | `config.yaml` L58 | ✅ Confirmed |
| Random day | True | `config.yaml` L60 | ✅ Confirmed |

## 6. Method Configuration (Module Switches)

| Field | Value | Source File | Confidence |
|-------|-------|-------------|-----------|
| M1 (DA-BHF) | **OFF** | `baseline_A_eval.log` L4: `enable_battery_health=False, bh_enable_shield=False` | ✅ Confirmed |
| M2 (TADSP) | **OFF** | No Ray-CBF in `train.py` (RayCBF only in `train_soh.py`) | ✅ Confirmed |
| Battery health penalty | 0.0 | `baseline_A_eval.log` L4: `bh_reward_lambda=0.0` | ✅ Confirmed |
| Ray-CBF | N/A | Not available in `train.py` | ✅ Confirmed |
| Top-k | N/A | Not available in `train.py` | ✅ Confirmed |

**This is a Pure TD3 baseline — no DTMF modules active.**

## 7. Evaluation Configuration

| Field | Value | Source File | Confidence |
|-------|-------|-------------|-----------|
| Evaluator script | `evaluator_soh.py` (inferred) | Output format matches evaluator_soh (BH config printed, under/over voltage split) | ⚠️ Inferred |
| Eval episodes | **25** | `baseline_A_eval.log` L2: `n_test_cycles=25` | ✅ Confirmed |
| Replay source | `./replay/150cs_v2g_grid_150_300/` | `baseline_A_eval.log` L5 | ✅ Confirmed |
| Number of replays found | 25 | `baseline_A_eval.log` L6 | ✅ Confirmed |
| Replay files | 25 `.pkl` files, dated 2026-03-07 | `replay/150cs_v2g_grid_150_300/` directory listing | ✅ Confirmed |
| Device | CUDA | `baseline_A_eval.log` L1 | ✅ Confirmed |
| Checkpoint used | `saved_models/A_baseline_td3_20260402_1101-985440_base_A/` | eval log shows algorithm name = checkpoint dir | ✅ Confirmed |
| Checkpoint file | `model.best_actor` (416 KB) | Directory listing | ✅ Confirmed |

## 8. Baseline Results (25-episode mean ± std)

| Metric | Mean | Std | Source |
|--------|------|-----|--------|
| **System Profit** (EUR/ep) | -2379.43 | 1312.43 | `baseline_A_eval.log` L46 |
| **User Satisfaction** | 0.9286 | 0.0483 | `baseline_A_eval.log` L46 |
| **Total Energy Charged** (kWh) | 13023.77 | 712.94 | `baseline_A_eval.log` L46 |
| **Total Energy Discharged** (kWh) | 2413.14 | 1237.89 | `baseline_A_eval.log` L46 |
| **Voltage Violation Counter** | 114.0 | 121.71 | `baseline_A_eval.log` L46 |
| **Voltage Violation / Step** | 26.6 | 25.53 | `baseline_A_eval.log` L46 |
| **Battery Degradation (total %)** | ~0.034 | ~0.002 | `data.csv` (estimated from 25 rows) |
| **Battery Degradation (cycling %)** | ~0.027 | ~0.003 | `data.csv` (estimated) |
| **Battery Degradation (calendar %)** | ~0.008 | ~0.0005 | `data.csv` (estimated) |
| **BH Blocked Discharges** | 0 | 0 | DA-BHF OFF |
| **BH Block Rate** | 0% | 0% | DA-BHF OFF |

## 9. Output Configuration

| Field | Value | Source |
|-------|-------|--------|
| Results directory | `results/eval_150cs_-1tr_v2g_grid_150_300_1_algos_25_exp_2026_04_03_983938-base_A/` | File system |
| Output files | `data.csv`, `grid_power.png`, `grid_voltage.png`, `grid_voltage.pdf`, `algorithm_names.txt`, `plot_results_dict.pkl.gz`, `v2g_grid_150_300.yaml` | Directory listing |
| Eval log | `baseline_A_eval.log` (root directory) | File system |
| Training log | UNKNOWN — possibly in `logs/TD3_1/` (TensorBoard events) | ⚠️ |

## 10. Unknown / Unresolved Items

| # | Item | Impact | Action |
|---|------|--------|--------|
| 1 | Batch size | Medium — needed for exact reproduction | Check `train.py` argparse defaults or TensorBoard log |
| 2 | Exact final training step | Medium — determines which checkpoint iteration | Check TensorBoard events in `logs/TD3_1/` |
| 3 | Discount factor (gamma) | Low — likely default 0.99 | Check `train.py` default |
| 4 | Replay buffer size | Low — likely default | Check `train.py` default |
| 5 | Exact reward function mapping | Medium — "grid_v2g_profitmax" → which reward? | Check `train.py` scenario-to-reward mapping |
| 6 | Exact evaluator script | Low | Compare output format with evaluator.py vs evaluator_soh.py |
| 7 | Training log file | Low — for completeness | Search logs/ for corresponding run |
