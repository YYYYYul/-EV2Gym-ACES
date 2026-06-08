# BASELINE_CONFIG.md — Frozen Baseline Experiment Configuration

> **Baseline experiment**: `eval_150cs_-1tr_v2g_grid_150_300_1_algos_25_exp_2026_04_03_983938-base_A`
> **Checkpoint**: `saved_models/A_baseline_td3_20260402_1101-985440_base_A/`
> **Freeze date**: 2026-05-19
> **Frozen by**: Recovery analysis

---

## Legend

| Tag | Meaning |
|-----|---------|
| **FROZEN** | Must NEVER change. Changing invalidates comparison to baseline. |
| **CONTROLLED** | May change, but MUST be recorded in experiment-log.md with justification. |
| **OPTIONAL** | Free to change without baseline comparison concerns. |

---

## 1. Environment

| Field | Value | Tag |
|-------|-------|-----|
| Simulator | EV2Gym | **FROZEN** |
| Power flow solver | Laurent | **FROZEN** |
| Network topology | IEEE 34-bus (`Nodes_34.csv`, `Lines_34.csv`) | **FROZEN** |
| Network base power | 1000 kVA | **FROZEN** |
| Charging stations | 150 | **FROZEN** |
| Ports per CS | 1 | **FROZEN** |
| Transformer max power | 200 kW | **FROZEN** |
| V2G enabled | True | **FROZEN** |
| EV spawn multiplier | 5 | **FROZEN** |
| Scenario type | public | **FROZEN** |
| Simulation days | weekdays | **FROZEN** |
| Heterogeneous EVs | False | **FROZEN** |
| EV battery capacity | 70 kWh | **FROZEN** |
| EV max charge power | 22 kW | **FROZEN** |
| EV max discharge power | -22 kW | **FROZEN** |
| Charge/discharge efficiency | 1.0 | **FROZEN** |
| Desired capacity | 1.0 (100%) | **FROZEN** |
| Min battery capacity | 15 kWh | **FROZEN** |
| Min time of stay | 200 minutes | **FROZEN** |
| PV / solar | OFF | **FROZEN** |
| Inflexible loads | OFF | **FROZEN** |
| Demand response | OFF | **FROZEN** |
| Power setpoints | OFF | **FROZEN** |

---

## 2. Scenario

| Field | Value | Tag |
|-------|-------|-----|
| Year | 2022 | **FROZEN** |
| Month | 1 (January) | **FROZEN** |
| Day | 17 | **FROZEN** |
| Random day | True | **FROZEN** |
| Random hour | False | **FROZEN** |
| Start hour | 5 | **FROZEN** |
| Start minute | 0 | **FROZEN** |
| EV arrival distribution | `distribution-of-arrival.csv` | **FROZEN** |
| EV departure distribution | `distribution-of-connection-time.csv` | **FROZEN** |
| Electricity prices | `Netherlands_day-ahead-2015-2024.csv` | **FROZEN** |
| Discharge price factor | 1 | **FROZEN** |
| Load profile | From network config | **FROZEN** |

---

## 3. Training

| Field | Value | Tag |
|-------|-------|-----|
| Algorithm | TD3 (vanilla) | **FROZEN** |
| Training script | `train.py` | **FROZEN** |
| Seed | 0 | **FROZEN** |
| State dim | 522 | **FROZEN** |
| Action dim | 150 | **FROZEN** |
| Actor hidden dim | 128 | **CONTROLLED** |
| Critic hidden dim | 128 | **CONTROLLED** |
| Actor LR | 0.0003 | **CONTROLLED** |
| Critic LR | 0.0003 | **CONTROLLED** |
| Tau (soft update) | 0.005 | **CONTROLLED** |
| Policy noise | 0.2 | **CONTROLLED** |
| Policy update freq | 10 | **CONTROLLED** |
| Discount factor (gamma) | 0.99 (default, unverified) | **CONTROLLED** |
| Batch size | UNKNOWN (256 or 512) | **CONTROLLED** |
| Replay buffer size | UNKNOWN | **CONTROLLED** |
| Max training steps | 10,000,000 | **CONTROLLED** |
| N_agents | 8 | **CONTROLLED** |
| Device | CPU | **OPTIONAL** |
| Loss function | `V2GridLoss` | **FROZEN** |
| Transition function | `V2G_Grid_StateTransition` | **FROZEN** |

---

## 4. Evaluation

| Field | Value | Tag |
|-------|-------|-----|
| Evaluator script | `evaluator_soh.py` | **FROZEN** |
| Number of episodes | 25 | **FROZEN** |
| Replay directory | `./replay/150cs_v2g_grid_150_300/` | **FROZEN** |
| Replay files | 25 `.pkl` files (dated 2026-03-07) | **FROZEN** |
| Checkpoint used | `model.best_actor` | **FROZEN** |
| Device (eval) | CUDA | **OPTIONAL** |
| BH config during eval | `enable_battery_health=False, bh_enable_shield=False, bh_reward_lambda=0.0` | **FROZEN** |

---

## 5. Method

| Field | Value | Tag |
|-------|-------|-----|
| M1 (DA-BHF) | **OFF** | **FROZEN** — this IS the baseline |
| M2 (TADSP) | **OFF** | **FROZEN** — this IS the baseline |
| Battery health | Not used | **FROZEN** |
| Ray-CBF | Not used | **FROZEN** |
| Top-k constraint sel. | N/A | **FROZEN** |
| UV rescue | Not used | **FROZEN** |
| VSDG | Not used | **FROZEN** |

---

## 6. Metrics

| Field | Value | Tag |
|-------|-------|-----|
| Battery degradation (total %) | 0.034 | **FROZEN** |
| Battery degradation (cycling %) | 0.027 | **FROZEN** |
| Battery degradation (calendar %) | 0.008 | **FROZEN** |
| Voltage violation counter | 114.0 | **FROZEN** |
| Voltage violation / step | 26.6 | **FROZEN** |
| System profit (EUR/ep) | -2379.43 | **FROZEN** |
| User satisfaction | 0.9286 | **FROZEN** |
| Energy charged (kWh) | 13023.77 | **FROZEN** |
| Energy discharged (kWh) | 2413.14 | **FROZEN** |

**All subsequent experiments MUST be compared against these frozen baseline numbers.**

---

## 7. Output

| Field | Value | Tag |
|-------|-------|-----|
| Results directory | `results/eval_*_base_A/` | **FROZEN** — NEVER overwrite |
| Results CSV | `data.csv` (25 rows) | **FROZEN** |
| Grid voltage plot | `grid_voltage.png/.pdf` | **OPTIONAL** |
| Grid power plot | `grid_power.png` | **OPTIONAL** |
| Eval log | `baseline_A_eval.log` | **FROZEN** |
| Checkpoint directory | `saved_models/A_baseline_td3_20260402_1101-985440_base_A/` | **FROZEN** — NEVER delete |
