# Experiment Log

> **Project**: DTMF — Degradation-Aware V2G Dispatch
> **Evaluation Protocol**: 25 episodes × 300 steps (FROZEN)
> **Config**: `config_files/v2g_grid_150_300.yaml`
> **Started**: 2026-05-19

---

## Log Index

| EXP-ID | Date | Branch | Commit | Config | Seed | Status |
|--------|------|--------|--------|--------|------|--------|
| [EXP-001](#exp-001) | [DATE] | [BRANCH] | [COMMIT] | A (Pure TD3) | 0 | ⬜ pending |
| — | — | — | — | — | — | — |

---

## EXP-001: Pure TD3 Baseline (Seed 0)

### Metadata
- **Date**: [YYYY-MM-DD]
- **Git commit**: `_______` (branch: `exp/baseline-rerun`)
- **Training script**: `train_soh.py`
- **Config file**: `config_files/v2g_grid_150_300.yaml`

### Module Switches
```
--enable_ray_cbf 0
--enable_battery_health 0 (default)
--bh_enable_shield 0 (default)
--enable_uv_rescue 0 (default)
--enable_vsdg 0 (default)
--enable_profit_floor 0 (default)
```

### Key Parameters
```
--policy td3
--seed 0
--reward_satisfaction_scale 1.0
--voltage_penalty_weight 5000
--td3_hidden_dim1 512
--td3_hidden_dim2 256
--training_steps 500000
```

### Output Paths
- **Training log**: `logs/formal_runs/EXP-001_A_baseline_seed0_[TIMESTAMP].out`
- **Checkpoint dir**: `saved_models/EXP-001_A_baseline_seed0/`
- **Eval output**: `results/eval_EXP-001_A_baseline_seed0/`

### Results Summary (25-episode mean ± std)

| Metric | Value |
|--------|-------|
| Battery Degradation (total %) | `[VALUE]` ± `[STD]` |
| Voltage Violation Count | `[VALUE]` ± `[STD]` |
| — Under-Voltage Count | `[VALUE]` ± `[STD]` |
| — Over-Voltage Count | `[VALUE]` ± `[STD]` |
| User Satisfaction (mean) | `[VALUE]` ± `[STD]` |
| System Profit (EUR/episode) | `[VALUE]` ± `[STD]` |
| Blocked Discharges (by DA-BHF) | N/A (module OFF) |
| Repair Active Rate | N/A (module OFF) |
| Active Bus Count | N/A |

### Notes
- Pure TD3 baseline for ablation comparison.
- Used as reference point for all A/B/C/D ablation results.

---

## EXP-002: M1 Only — DA-BHF (Seed 0)

### Metadata
- **Date**: [YYYY-MM-DD]
- **Git commit**: `_______` (branch: `exp/ablation-experiments`)
- **Training script**: `train_soh.py`
- **Config file**: `config_files/v2g_grid_150_300.yaml`

### Module Switches
```
--enable_ray_cbf 0
--enable_battery_health 1
--bh_enable_shield 1
--bh_deg_cost_per_kwh [VALUE]
--bh_soc_floor 0.30
--bh_soc_risk_coeff 2.0
--bh_departure_guard_steps 8
--bh_departure_risk_coeff 1.0
--bh_profit_margin 0.0
--enable_uv_rescue 0 (default)
--enable_vsdg 0 (default)
```

### Key Parameters
```
--policy td3
--seed 0
--reward_satisfaction_scale 1.0
--voltage_penalty_weight 5000
--training_steps 500000
```

### Output Paths
- **Training log**: `logs/formal_runs/EXP-002_B_M1Only_seed0_[TIMESTAMP].out`
- **Checkpoint dir**: `saved_models/EXP-002_B_M1Only_seed0/`
- **Eval output**: `results/eval_EXP-002_B_M1Only_seed0/`

### Results Summary (25-episode mean ± std)

| Metric | Value | vs. Baseline (A) |
|--------|-------|-------------------|
| Battery Degradation (total %) | `[VALUE]` ± `[STD]` | `[Δ%]` |
| Voltage Violation Count | `[VALUE]` ± `[STD]` | `[Δ%]` |
| — Under-Voltage Count | `[VALUE]` ± `[STD]` | `[Δ%]` |
| — Over-Voltage Count | `[VALUE]` ± `[STD]` | `[Δ%]` |
| User Satisfaction (mean) | `[VALUE]` ± `[STD]` | `[Δ%]` |
| System Profit (EUR/episode) | `[VALUE]` ± `[STD]` | `[Δ%]` |
| Blocked Discharges (by DA-BHF) | `[VALUE]` | N/A |
| Repair Active Rate | N/A | N/A |

### Notes
- M1 (DA-BHF) only; M2 (TADSP) OFF.
- **Expected**: degradation ↓ vs. baseline (A); voltage may worsen due to reduced discharge support.
- This config isolates the degradation protection effect of DA-BHF.

---

## EXP-003: M2 Only — TADSP (Seed 0)

### Metadata
- **Date**: [YYYY-MM-DD]
- **Git commit**: `_______` (branch: `exp/ablation-experiments`)

### Module Switches
```
--enable_ray_cbf 1
--ray_cbf_topk_buses 34 (all buses, no constraint reduction)
--ray_cbf_repair_strength 0.0
--enable_uv_rescue 0 (default)
--enable_vsdg 0 (default)
--enable_battery_health 0 (default)
```

### Key Parameters
```
--policy td3
--seed 0
--reward_satisfaction_scale 1.0
--voltage_penalty_weight 5000
--training_steps 500000
```

### Output Paths
- **Training log**: `logs/formal_runs/EXP-003_C_M2Only_seed0_[TIMESTAMP].out`
- **Checkpoint dir**: `saved_models/EXP-003_C_M2Only_seed0/`
- **Eval output**: `results/eval_EXP-003_C_M2Only_seed0/`

### Results Summary (25-episode mean ± std)

| Metric | Value | vs. Baseline (A) |
|--------|-------|-------------------|
| Battery Degradation (total %) | `[VALUE]` ± `[STD]` | `[Δ%]` |
| Voltage Violation Count | `[VALUE]` ± `[STD]` | `[Δ%]` |
| — Under-Voltage Count | `[VALUE]` ± `[STD]` | `[Δ%]` |
| — Over-Voltage Count | `[VALUE]` ± `[STD]` | `[Δ%]` |
| User Satisfaction (mean) | `[VALUE]` ± `[STD]` | `[Δ%]` |
| System Profit (EUR/episode) | `[VALUE]` ± `[STD]` | `[Δ%]` |
| Blocked Discharges (by DA-BHF) | N/A | N/A |
| Repair Active Rate | `[VALUE]` | N/A |

### Notes
- M2 (TADSP) only; M1 (DA-BHF) OFF.
- **Expected**: voltage maintained near baseline; degradation similar to baseline.
- This config isolates the baseline-preserving voltage effect of TADSP.

---

## EXP-004: Full DTMF — M1 + M2 (Seed 0)

### Metadata
- **Date**: [YYYY-MM-DD]
- **Git commit**: `_______` (branch: `exp/ablation-experiments`)

### Module Switches
```
--enable_ray_cbf 1
--ray_cbf_topk_buses 34
--enable_battery_health 1
--bh_enable_shield 1
--bh_deg_cost_per_kwh [VALUE]
--bh_soc_floor 0.30
--bh_soc_risk_coeff 2.0
--bh_departure_guard_steps 8
--bh_departure_risk_coeff 1.0
--bh_profit_margin 0.0
```

### Key Parameters
```
--policy td3
--seed 0
--reward_satisfaction_scale 1.0
--voltage_penalty_weight 5000
--training_steps 500000
```

### Results Summary (25-episode mean ± std)

| Metric | Value | vs. Baseline (A) |
|--------|-------|-------------------|
| Battery Degradation (total %) | `[VALUE]` ± `[STD]` | `[Δ%]` |
| Voltage Violation Count | `[VALUE]` ± `[STD]` | `[Δ%]` |
| — Under-Voltage Count | `[VALUE]` ± `[STD]` | `[Δ%]` |
| — Over-Voltage Count | `[VALUE]` ± `[STD]` | `[Δ%]` |
| User Satisfaction (mean) | `[VALUE]` ± `[STD]` | `[Δ%]` |
| System Profit (EUR/episode) | `[VALUE]` ± `[STD]` | `[Δ%]` |
| Blocked Discharges (by DA-BHF) | `[VALUE]` | N/A |
| Repair Active Rate | `[VALUE]` | N/A |

### Notes
- Full DTMF (both modules active).
- **Expected**: best trade-off — degradation significantly reduced, voltage maintained near baseline.
- This is the flagship configuration for the paper.

---

## EXP-005: Top-k Constraint Selection Sweep

### Metadata
- **Date**: [YYYY-MM-DD]
- **Git commit**: `_______` (branch: `exp/ablation-experiments`)
- **Base config**: Full DTMF (D)

### Sweep Parameters
```
k ∈ {5, 10, 15, 20, 25, 34}
--ray_cbf_topk_buses {k}
--enable_ray_cbf 1
--enable_battery_health 1
--bh_enable_shield 1
```

### Results Summary

| k | CRR (%) | Voltage Violations | vs. k=34 (%) | Degradation | Runtime/step (ms) |
|---|---------|-------------------|--------------|-------------|-------------------|
| 5 | 85.3 | `[VALUE]` | `[VALUE]` | `[VALUE]` | `[VALUE]` |
| 10 | 70.6 | `[VALUE]` | `[VALUE]` | `[VALUE]` | `[VALUE]` |
| 15 | 55.9 | `[VALUE]` | `[VALUE]` | `[VALUE]` | `[VALUE]` |
| 20 | 41.2 | `[VALUE]` | `[VALUE]` | `[VALUE]` | `[VALUE]` |
| 25 | 26.5 | `[VALUE]` | `[VALUE]` | `[VALUE]` | `[VALUE]` |
| 34 | 0.0 | `[VALUE]` (baseline) | 0% | `[VALUE]` | `[VALUE]` |

### Notes
- CRR = 1 − k/34.
- **Expected**: voltage degrades gracefully as k decreases; runtime decreases linearly with k.
- Optimal k: the smallest k that maintains voltage within acceptable range of k=34.

---

## Multi-Seed Summary (for paper)

After running seeds 0, 1, 42 for each ablation config, compute:

| Config | Degradation (mean±std) | Voltage (mean±std) | Satisfaction (mean±std) |
|--------|------------------------|---------------------|------------------------|
| A (Pure TD3) | `[V]±[S]` | `[V]±[S]` | `[V]±[S]` |
| B (M1 Only) | `[V]±[S]` | `[V]±[S]` | `[V]±[S]` |
| C (M2 Only) | `[V]±[S]` | `[V]±[S]` | `[V]±[S]` |
| D (Full DTMF) | `[V]±[S]` | `[V]±[S]` | `[V]±[S]` |

---

## Template: New Experiment Entry

```markdown
## EXP-XXX: [TITLE]

### Metadata
- **Date**: [YYYY-MM-DD]
- **Git commit**: `_______` (branch: `_______`)
- **Training script**: `train_soh.py` / `train.py`
- **Config file**: `config_files/[FILE].yaml`

### Module Switches
```
(paste full CLI args)
```

### Key Parameters
```
--policy [td3/pi_td3/sac/...]
--seed [N]
--reward_satisfaction_scale [VALUE]
--voltage_penalty_weight [VALUE]
--training_steps [VALUE]
```

### Output Paths
- **Training log**: `logs/formal_runs/[NAME]_[TIMESTAMP].out`
- **Checkpoint dir**: `saved_models/[NAME]/`
- **Eval output**: `results/eval_[NAME]/`

### Results Summary (25-episode mean ± std)

| Metric | Value |
|--------|-------|
| Battery Degradation (total %) | `[VALUE]` ± `[STD]` |
| Voltage Violation Count | `[VALUE]` ± `[STD]` |
| — Under-Voltage Count | `[VALUE]` ± `[STD]` |
| — Over-Voltage Count | `[VALUE]` ± `[STD]` |
| User Satisfaction (mean) | `[VALUE]` ± `[STD]` |
| System Profit (EUR/episode) | `[VALUE]` ± `[STD]` |

### Notes
- [Free-text observations, anomalies, decisions]
```
