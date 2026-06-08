# FIGURE_PRODUCTION_PLAN.md — Figure Generation Blueprint

---

## FIG 4-1: Battery Degradation & Discharge Behavior Analysis

| Attribute | Value |
|-----------|-------|
| **Paper reference** | `\ref{fig:degradation_analysis}`, Section 4.4 |
| **Type** | 2-subplot figure |
| **Status** | ❌ Not yet generated |

### Subplot (a): Degradation Total Bar Chart
| Attribute | Value |
|-----------|-------|
| **Purpose** | Compare total battery degradation across methods |
| **Data source** | EXP-A (baseline), EXP-B (M1 Only), EXP-D (Full DTMF) — 25-ep mean±std |
| **Data field** | `battery_degradation` from `data.csv` (total %) |
| **Data extraction** | `data.csv` column: `battery_degradation` |
| **Plot type** | Grouped bar chart with error bars (±1 std) |
| **X-axis** | Method: Pure TD3, M1 Only (DA-BHF), Full DTMF |
| **Y-axis** | Battery Degradation (total %, ↓ lower is better) |
| **Script** | `results_analysis/plots_all_avg.py` or new `fig_4_1_degradation.py` |

### Subplot (b): SOC-Range Discharge Distribution
| Attribute | Value |
|-----------|-------|
| **Purpose** | Show shift in discharge depth distribution with/without M1 |
| **Data source** | Per-step per-EV SOC and action data from EXP-A and EXP-B eval |
| **Data field** | Per-port action, per-port SOC (from env or eval detail) |
| **Plot type** | Side-by-side histogram (SOC bins on X, discharge count on Y) |
| **X-axis** | SOC bins: [0-0.15], [0.15-0.30], [0.30-0.45], [0.45-0.65], [0.65-1.0] |
| **Y-axis** | Discharge event count |
| **Groups** | With M1 (EXP-B), Without M1 (EXP-A) |
| **Script** | New: `results_analysis/fig_4_1_soc_histogram.py` |

---

## FIG 4-2: Voltage Safety & Grid Diagnostics

| Attribute | Value |
|-----------|-------|
| **Paper reference** | `\ref{fig:voltage_analysis}`, Section 4.5 |
| **Type** | 3-subplot figure |
| **Status** | ❌ Not yet generated |

### Subplot (a): Voltage Violation Comparison
| Attribute | Value |
|-----------|-------|
| **Data source** | EXP-A (Pure TD3), EXP-C (M2 Only), EXP-D (Full DTMF) |
| **Data field** | `voltage_violation_counter` from eval stats |
| **Plot type** | Grouped bar chart |
| **X-axis** | Method |
| **Y-axis** | Voltage Violation Count (↓) |

### Subplot (b): Under/Over Voltage Decomposition
| Attribute | Value |
|-----------|-------|
| **Data source** | `_under_voltage_count`, `_over_voltage_count` from evaluator_soh.py |
| **Plot type** | Stacked bar chart |
| **Stacks** | Under-voltage (blue), Over-voltage (red) |
| **Expected** | Over-voltage = 0 (all violations are under-voltage) |

### Subplot (c): Minimum Bus Voltage Distribution
| Attribute | Value |
|-----------|-------|
| **Data source** | Per-step per-bus voltage from eval (lowest voltage observed at each bus) |
| **Plot type** | Boxplot (one box per method) |
| **Y-axis** | V_min (p.u.) |

### Script
- Existing: `results_analysis/visualize_voltage.py`, `results_analysis/voltage_distr_per_bus.py`
- New wrapper: `results_analysis/fig_4_2_voltage_safety.py`

---

## FIG 4-3: Constraint Reduction — Safety-Efficiency Trade-off

| Attribute | Value |
|-----------|-------|
| **Paper reference** | `\ref{fig:topk_tradeoff}`, Section 4.6 |
| **Type** | 2-3 subplot figure |
| **Status** | ❌ Not yet generated |

### Subplot (a): CRR (or k) vs Voltage Violations
| Attribute | Value |
|-----------|-------|
| **Data source** | Table 4-4 (top-k sweep) |
| **Data fields** | `k`, `CRR`, `voltage_violation_counter` |
| **Plot type** | Line plot with markers at k={5,10,15,20,25,34} |
| **X-axis** | k (descending: 34, 25, 20, 15, 10, 5) or CRR (ascending) |
| **Y-axis** | Voltage Violation Count |
| **Key insight** | Voltage flat until ~k=10, then rises at k=5 |

### Subplot (b): CRR (or k) vs Inference Time
| Attribute | Value |
|-----------|-------|
| **Data source** | Table 4-4 runtime column |
| **Plot type** | Line plot |
| **X-axis** | k or CRR |
| **Y-axis** | Per-step inference time (ms) |
| **Key insight** | Runtime decreases linearly with k → validates O(k·n) |

### Subplot (c, optional): CRR vs Satisfaction/Profit
| Attribute | Value |
|-----------|-------|
| **Purpose** | Verify scheduling performance doesn't degrade with constraint reduction |
| **Data source** | Table 4-4 satisfaction, profit columns |

### Script
- New: `results_analysis/fig_4_3_topk_tradeoff.py`

---

## FIG 4-4: Training Convergence Curves

| Attribute | Value |
|-----------|-------|
| **Paper reference** | `\ref{fig:convergence}`, Section 4.7 |
| **Type** | 3-subplot figure |
| **Status** | ❌ Not yet generated |

### Subplot (a): Episode Reward Convergence
| Attribute | Value |
|-----------|-------|
| **Data source** | Training logs: reward at each evaluation checkpoint for A/B/C/D |
| **Plot type** | 4-line plot (one per variant) |
| **X-axis** | Training step |
| **Y-axis** | Mean episode reward |
| **Expected** | All converge, D may be slightly lower (degradation penalty) |

### Subplot (b): Degradation Rate over Training
| Attribute | Value |
|-----------|-------|
| **Data source** | Per-eval degradation values from training logs |
| **Expected** | B and D (M1 enabled) consistently below A and C |

### Subplot (c): Voltage Violations over Training
| Attribute | Value |
|-----------|-------|
| **Data source** | Per-eval voltage violation values |
| **Expected** | All stay within reasonable range, C and D (M2 enabled) more stable |

### Script
- New: `results_analysis/fig_4_4_convergence.py`
- Reads from: W&B CSVs or formal_runs logs → per-eval metrics

---

## Figure Status Summary

| Figure | Section | Data Ready? | Script Ready? | Priority | Blocked By |
|--------|---------|-------------|---------------|----------|------------|
| FIG 4-1 | 4.4 | ⚠️ A+B eval data exists | ❌ Need script | P1 | — |
| FIG 4-2 | 4.5 | ⚠️ A eval data exists; C missing | ❌ Need script + C data | P1 | EXP-C |
| FIG 4-3 | 4.6 | ❌ Needs top-k sweep | ❌ Need script | P0 | EXP-TOPK |
| FIG 4-4 | 4.7 | ⚠️ Partial training logs | ❌ Need script | P1 | Full training logs |

---

## Production Order

```
FIG 4-1 → FIG 4-2 → FIG 4-3 → FIG 4-4
(earliest)                                  (latest)
```

FIG 4-3 is P0 (core innovation claim). Others are P1.
