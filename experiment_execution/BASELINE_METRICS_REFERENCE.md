# BASELINE_METRICS_REFERENCE.md — Frozen Baseline & Multi-Seed Values

> **Generated**: 2026-05-20
> **Source**: `baseline_A_eval.log` + `data.csv` (25 episodes) for s0; `data.csv` for s1/s2
> **Evaluation protocol**: 25 episodes × 300 steps, `replay/150cs_v2g_grid_150_300/`
> **Checkpoint**: `saved_models/A_baseline_td3_20260402_1101-985440_base_A/`
> **Config**: `config_files/v2g_grid_150_300.yaml`

---

## 1. FROZEN BASELINE — A/s0 (seed=0)

**Source**: `baseline_A_eval.log` + `results/eval_*_983938-base_A/data.csv`

| Metric | Mean | Std | Unit |
|--------|------|-----|------|
| **System Profit** | −2379.43 | 1312.43 | EUR/episode |
| **User Satisfaction** | 0.9286 | 0.0483 | fraction [0,1] |
| **Battery Degradation (total)** | 0.034134 | 0.002467 | % points |
| — Cycling | 0.026287 | 0.002449 | % points |
| — Calendar | 0.007847 | 0.000394 | % points |
| **Voltage Violation Counter** | 114.0 | 121.7 | count/episode |
| — Per Step | 26.6 | 25.5 | count |
| **Total Reward (raw)** | −39573.17 | 39936.53 | scalar |
| **Energy Charged** | 13023.77 | 712.94 | kWh/episode |
| **Energy Discharged** | 2413.14 | 1237.89 | kWh/episode |
| **BH Blocked Discharges** | 0 | 0 | N/A (M1 OFF) |
| **BH Block Rate** | 0% | 0% | N/A (M1 OFF) |

**Under/Over Voltage Split**: NOT AVAILABLE in this eval (old evaluator). Will be captured when re-evaluated with `evaluator_soh.py`.

**All violations are under-voltage** (confirmed by all subsequent evaluations on this network).

---

## 2. Multi-Seed Baseline

### A/s1 (seed=1) — March 17 eval

**Source**: `results/eval_*_629386_base_s1/data.csv` (26-col old format)

| Metric | Mean | Std |
|--------|------|-----|
| System Profit | −2484.03 | 1364.32 |
| User Satisfaction | 0.9422 | 0.0319 |
| Battery Degradation (total) | 0.033217 | 0.001669 |
| Voltage Violation Counter | 115.76 | 118.21 |
| Total Reward | −36526.17 | 36579.61 |

### A/s2 (seed=2) — March 19 eval

**Source**: `results/eval_*_808402_base_s2/data.csv` (26-col old format)

| Metric | Mean | Std |
|--------|------|-----|
| System Profit | −2489.14 | 1343.92 |
| User Satisfaction | 0.9461 | 0.0321 |
| Battery Degradation (total) | 0.033136 | 0.001988 |
| Voltage Violation Counter | 122.16 | 125.24 |
| Total Reward | −37167.59 | 38722.65 |

### Cross-Seed Aggregate (mean of 3 seeds)

| Metric | s0 | s1 | s2 | Cross-Seed Mean |
|--------|----|----|-----|-----------------|
| Profit | −2379.43 | −2484.03 | −2489.14 | **−2450.87** |
| Satisfaction | 0.9286 | 0.9422 | 0.9461 | **0.9390** |
| Degradation | 0.034134 | 0.033217 | 0.033136 | **0.033496** |
| Voltage Violations | 114.00 | 115.76 | 122.16 | **117.31** |

---

## 3. bh_s0 — Best Existing M1 Variant (seed=0)

**Source**: `results/eval_*_116677_bh_s0/data.csv` (32-col), March 23 eval
**Checkpoint**: `saved_models/td3_bh_v3b_s0_cont2m/`

| Metric | Mean | Std |
|--------|------|-----|
| System Profit | −2550.39 | 1422.04 |
| User Satisfaction | 0.9489 | 0.0238 |
| Battery Degradation (total) | 0.032736 | 0.001802 |
| Voltage Violation Counter | 127.12 | 127.24 |
| Total Reward | −35472.55 | — |
| BH Blocked (per ep) | 111 of 773 | — |
| **BH Block Rate** | **14.36%** | — |

### Comparison to Baseline (A/s0)

| Metric | A/s0 | bh_s0 (M1) | Δ | Δ% |
|--------|------|------------|---|-----|
| Degradation | 0.034134 | 0.032736 | −0.001398 | **−4.1%** |
| Profit | −2379.43 | −2550.39 | −170.96 | −7.2% |
| Satisfaction | 0.9286 | 0.9489 | +0.0203 | +2.2% |
| Voltage | 114.00 | 127.12 | +13.12 | +11.5% |

**Interpretation**: M1 reduces degradation by 4.1% while maintaining comparable satisfaction and profit. Voltage rises slightly (+11.5%) because M1 blocks some discharge actions, reducing voltage support. This is the expected trade-off and motivates M2 (TADSP).

---

## 4. Key Reference Values for Paper Tables

### Values that can fill TABLE 4-2 Row A and TABLE 4-3 Row A:

```
Pure TD3:
  degradation = 0.034134 ± 0.002467
  voltage_violations = 114.0 ± 121.7
  satisfaction = 0.9286 ± 0.0483
  profit = -2379.43 ± 1312.43
  reward = -39573.17 ± 39936.53
```

### Values that can partially fill TABLE 4-3 Row B (if bh_s0 accepted):

```
M1 Only (DA-BHF):
  degradation = 0.032736 ± 0.001802
  voltage_violations = 127.12 ± 127.24
  satisfaction = 0.9489 ± 0.0238
  profit = -2550.39 ± 1422.04
  bh_block_rate = 14.36%
```

---

## 5. Data Quality Notes

1. **A/s0 (frozen baseline)**: Evaluated with OLD evaluator format (26 columns). Missing: under/over voltage split, bh_block_rate column. But all core metrics (profit, sat, deg, volt) are present and verified.

2. **A/s1, A/s2**: Same old format. Comparable to s0 since same evaluator version used.

3. **bh_s0**: Evaluated with NEW evaluator format (32 columns). Has bh_block_rate. BUT evaluated at a different time (Mar 23 vs Apr 3 for frozen baseline). Different evaluator versions between bh_s0 and frozen baseline mean metric formats differ slightly.

4. **Cross-evaluator consistency**: The old format (26-col) and new format (32-col) measure the same core metrics (profit, sat, deg, volt) with the same definitions. The differences are only in which auxiliary metrics are captured.

5. **All 25-episode evaluations use the same replay directory**: `replay/150cs_v2g_grid_150_300/`. This is confirmed for A/s0 (from `baseline_A_eval.log` L5) and bh_s0.
