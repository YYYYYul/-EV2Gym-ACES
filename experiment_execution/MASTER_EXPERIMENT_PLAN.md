# MASTER EXPERIMENT PLAN — DTMF Paper Chapter 4 Completion

> **Generated**: 2026-05-19
> **Goal**: Complete all experiments needed for paper submission
> **Principle**: Never rerun what exists. Extract first. Run only what's missing.
> **Supporting docs**: `CH4_STRUCTURE_MAP.md`, `EXPERIMENT_INVENTORY.md`, `DATA_AVAILABILITY_REPORT.md`, `EXPERIMENT_EXECUTION_BOARD.md`, `FIGURE_PRODUCTION_PLAN.md`, `RESULT_NARRATIVE_PLAN.md`

---

## 0. Current State Summary

### What We Have (reliable, 25-episode protocol)

| Asset | Location | Quality |
|-------|----------|---------|
| **Frozen Baseline (A, s0)** | `results/eval_*_983938-base_A/` + `baseline_A_eval.log` | ✅ Verified 25-ep, all metrics known |
| **Baseline (A, s1)** | `results/eval_*_629386_base_s1/` | ✅ 25-ep, multi-seed |
| **Baseline (A, s2)** | `results/eval_*_808402_base_s2/` | ✅ 25-ep, multi-seed |
| **M1 Only (B)** | `results/eval_*_523444_bh_B/` | ✅ 25-ep, needs metric extraction |
| **Checkpoint A (s0)** | `saved_models/A_baseline_td3_20260402_1101-985440_base_A/` | ✅ FROZEN |
| **Checkpoint B** | `saved_models/B_proposed_td3_bh2p0_20260403_1322-985440_bh_B/` | ✅ |
| **Checkpoint A (s1,s2)** | `saved_models/td3_base_s1-240891/`, `saved_models/td3_base_s2-990298/` | ✅ |
| **25-ep replay set** | `replay/150cs_v2g_grid_150_300/` (25 pkl files) | ✅ FROZEN |
| **Recent B eval (s42, 200k)** | `logs/formal_runs/B_M1Only_200k_*.out` | ⚠️ seed=42, 200k only |

### What We DON'T Have

| Gap | Impact | Why missing |
|-----|--------|-------------|
| **EXP-C (M2 Only)** | 🔴 Critical | Never trained independently |
| **EXP-D (Full DTMF, reliable eval)** | 🔴 Critical | Recent runs used 5-ep or had M1=OFF |
| **Top-k sweep** | 🔴 Critical | Never run |
| **Runtime measurements** | 🟡 Needed for FIG 4-3 | Never collected |

### Critical Data Quality Issues Found

1. **`ImprovedTD3_Full_500k` runs used 5-episode evaluation** (unreliable, old protocol)
2. **`D_M1M2_Full_200k` had `bh_block_rate=0.0000`** — DA-BHF was NOT active despite the name
3. **Many runs crash on W&B API key** — need `wandb offline` mode or `--disable_wandb`
4. **"RayCBF backup infeasible"** warnings in some runs — zero action violates voltage bounds

---

## 1. Frozen Baseline Reference Values

From `baseline_A_eval.log` (Pure TD3, seed=0, 25 episodes, 34-bus):

| Metric | Mean | Std |
|--------|------|-----|
| System Profit (EUR/ep) | −2379.43 | 1312.43 |
| User Satisfaction | 0.9286 | 0.0483 |
| Voltage Violation Counter | 114.0 | 121.71 |
| Voltage Violation / Step | 26.6 | 25.53 |
| Battery Degradation (total %) | ~0.034 | ~0.002 |
| Battery Degradation (cycling %) | ~0.027 | ~0.003 |
| Battery Degradation (calendar %) | ~0.008 | ~0.0005 |
| Energy Charged (kWh) | 13023.77 | 712.94 |
| Energy Discharged (kWh) | 2413.14 | 1237.89 |

**ALL subsequent experiments compare against these numbers.**

---

## 2. Experiment Completion Roadmap

### Phase 0: Extract & Document Existing Data (30 min, NO GPU)

```
Step 0.1 — Compute EXP-A (s0) metrics mean±std from data.csv
  Input:  results/eval_*_983938-base_A/data.csv (25 rows)
  Output: Table 4-2 Row A, Table 4-3 Row A (all 5 metrics mean±std)
  Action: Python script to compute mean/std of columns: total_profits,
          average_user_satisfaction, battery_degradation,
          voltage_violation_counter, total_reward_raw

Step 0.2 — Compute EXP-A multi-seed (s0, s1, s2) aggregate
  Input:  3 eval dirs (base_s0, base_s1, base_s2)
  Output: Cross-seed mean±std for baseline
  Action: Extract and average across 3 seeds

Step 0.3 — Compute EXP-B (M1 Only) metrics from existing eval
  Input:  results/eval_*_523444_bh_B/data.csv
  Output: Table 4-3 Row B (all 6 metrics mean±std)
  Action: Same extraction script, add bh_block_rate column

Step 0.4 — Generate Table 4-1 (hyperparameter config)
  Input:  config_files/v2g_grid_150_300.yaml + train_soh.py defaults
  Output: Completed Table 4-1 (no data placeholders needed)
```

### Phase 1: EXP-C — M2 Only Training + Evaluation (P0, ~3-6 hours)

```
Goal:  Isolate TADSP contribution (Module 2 only, no DA-BHF)
Why:   Required for Table 4-3 Row C, FIG 4-2, ablation Δ_C-A

CLI:
  python train_soh.py \
    --policy td3 \
    --config v2g_grid_150_300.yaml \
    --seed 0 \
    --enable_ray_cbf 1 \
    --ray_cbf_topk_buses 34 \
    --enable_battery_health 0 \
    --enable_uv_rescue 0 \
    --enable_vsdg 0 \
    --voltage_penalty_weight 5000 \
    --reward_satisfaction_scale 1.0 \
    --max_timesteps 200000 \
    --eval_freq 5000 \
    --device cpu \
    --disable_wandb

  # After training, evaluate with 25-episode protocol:
  python evaluator_soh.py \
    --config v2g_grid_150_300.yaml \
    --n_test_cycles 25 \
    --load_model <checkpoint_name> \
    --disable_battery_health

Expected output:
  - Checkpoint: saved_models/EXP-C_M2Only_seed0/
  - Eval:       results/eval_EXP-C_M2Only_seed0/
  - Log:        logs/formal_runs/EXP-C_M2Only_seed0_*.out

Success criteria:
  - Voltage ≈ baseline (±10%)
  - Degradation ≈ baseline (±5%)
  - λ ≈ 1.0 most steps (baseline policy is grid-friendly)
  - ray_shield_rate near 0% (preventive role only)

DO NOT:
  - Enable DA-BHF (this is M2 ONLY)
  - Use seed other than 0 (baseline comparison consistency)
  - Use 5-episode evaluation
```

### Phase 2: EXP-D — Full DTMF Evaluation (P0, ~30 min, INFERENCE ONLY)

```
Goal:  Evaluate Full DTMF (M1+M2) from EXISTING checkpoint
Why:   Required for Table 4-2 Row D, Table 4-3 Row D

Step 2.1 — Verify best D checkpoint
  Candidates:
    A) saved_models/D_proposed_td3_shield_only-585498/ (legacy)
    B) saved_models/td3_bh_v3b_s0_cont2m/ (newer, 7.2MB)
  Test: Load each, run 25-ep eval, check bh_block_rate > 0

Step 2.2 — If bh_block_rate = 0, DA-BHF is not actually active
  → Must train new Full DTMF:
    python train_soh.py \
      --policy td3 \
      --config v2g_grid_150_300.yaml \
      --seed 0 \
      --enable_ray_cbf 1 \
      --ray_cbf_topk_buses 34 \
      --enable_battery_health 1 \
      --bh_enable_shield 1 \
      --bh_deg_cost_per_kwh 0.12 \
      --bh_soc_risk_coeff 2.0 \
      --bh_departure_risk_coeff 1.0 \
      --bh_profit_margin 0.0 \
      --voltage_penalty_weight 5000 \
      --reward_satisfaction_scale 1.0 \
      --max_timesteps 500000 \
      --device cpu \
      --disable_wandb

Success criteria:
  - bh_block_rate > 0 (DA-BHF is active)
  - Degradation ↓ vs baseline (20-40%)
  - Voltage ≈ baseline (±10%)
  - Satisfaction ≈ baseline
  - Profit ≈ baseline
```

### Phase 3: Top-K Constraint Selection Sweep (P0, ~4 hours, INFERENCE ONLY)

```
Goal:  Validate O(n²)→O(k·n) claim; produce Table 4-4 and FIG 4-3
Why:   Core method innovation — most important experimental evidence

Prerequisite: Phase 2 completed (have working Full DTMF checkpoint)

DO NOT RETRAIN for each k value. Change ONLY --ray_cbf_topk_buses.

For k in {34, 25, 20, 15, 10, 5}:

  python evaluator_soh.py \
    --config v2g_grid_150_300.yaml \
    --n_test_cycles 25 \
    --load_model <D_checkpoint_name> \
    --enable_ray_cbf 1 \
    --ray_cbf_topk_buses <k> \
    --enable_battery_health 1 \
    --bh_enable_shield 1 \
    --bh_deg_cost_per_kwh 0.12 \
    --bh_soc_risk_coeff 2.0 \
    --bh_departure_risk_coeff 1.0 \
    --disable_wandb

For EACH k value, record:
  - voltage_violation_counter, battery_degradation,
    average_user_satisfaction, total_profits
  - Per-step inference time (ms) — measure explicitly
  - CRR = 1 - k/34

Success criteria:
  - k=34→15: voltage flat (within 10% of k=34)
  - k=10: slight voltage rise (0-10%)
  - k=5: noticeable voltage rise (10-30%) — identifies practical limit
  - Runtime decreases linearly with k (validates O(k·n))

Output per k:
  results/eval_EXP-TOPK_K<k>/

DO NOT:
  - Retrain for each k (this is inference-only evaluation)
  - Skip k=34 (needed as the reference point)
  - Use 5-episode evaluation
```

### Phase 4: Compute Δ Values & Fill Tables (30 min)

```
Step 4.1 — Table 4-2 Δ row
  Δ_D-A for each metric = (D - A) / |A| × 100%

Step 4.2 — Table 4-3 Δ rows
  Δ_B-A, Δ_C-A, Δ_D-A for each metric

Step 4.3 — Replace all [DATA] placeholders in chapter4_experiments.tex
  with actual mean±std values

Step 4.4 — Compute cross-paper placeholders
  [DEGRADATION_PLACEHOLDER]% = Δ_D-A degradation from Table 4-3
  [VOLTAGE_PLACEHOLDER]%     = (D_volt - A_volt) / A_volt × 100%
  [CRR_PLACEHOLDER]%         = CRR at optimal k from Table 4-4
```

### Phase 5: Generate Figures (P1, ~5 hours)

```
FIG 4-1 (Battery):  A/B/D degradation bar + SOC discharge histogram
FIG 4-2 (Voltage):  A/C/D voltage bar + under/over stacked + Vmin boxplot
FIG 4-3 (Top-k):    CRR vs voltage + CRR vs runtime (from Phase 3 data)
FIG 4-4 (Converge): Reward/deg/volt curves from training logs

Script locations:
  results_analysis/plots_all_avg.py     → modify for FIG 4-1a
  results_analysis/visualize_voltage.py → modify for FIG 4-2
  New scripts needed: fig_4_1_soc_hist.py, fig_4_3_topk.py, fig_4_4_converge.py
```

### Phase 6: Multi-Seed Validation (P1, optional)

```
For B, C, D: repeat with seed=1 and seed=42
  → 8 additional training runs
  → Only needed if reviewer requests statistical significance
  → Can be deferred to revision
```

---

## 3. Critical Technical Notes

### 3.1 W&B Offline Mode

Many runs crash with `wandb: ERROR api_key not configured`. Fix:
```bash
export WANDB_MODE=offline
# or add to CLI:
--disable_wandb
```

### 3.2 25-Episode Protocol (MANDATORY)

The 5-episode evaluation is **unreliable** (confirmed by earlier investigation: 5-ep volt=250+ vs 25-ep volt=149.7). ALL experiments for paper MUST use:
- `replay/150cs_v2g_grid_150_300/` (25 replay files)
- `--n_test_cycles 25`

### 3.3 DA-BHF Verification

After training with `--enable_battery_health --bh_enable_shield`, verify:
```bash
grep "bh_block_rate" logs/formal_runs/EXP-*.out
```
If `bh_block_rate=0.0000`, DA-BHF is NOT actually filtering. Check:
- `--bh_deg_cost_per_kwh` > 0
- `--bh_soc_risk_coeff` > 0
- `--bh_enable_shield` is set

### 3.4 Seed Consistency

The frozen baseline uses seed=0. All ablation experiments (A/B/C/D) for Tables 4-2/4-3 MUST use seed=0 for fair comparison. Multi-seed validation (P1) can use 1, 42.

### 3.5 Under-Voltage Dominance

ALL existing evaluations show over-voltage = 0. All violations are under-voltage. This is a characteristic of this 34-bus network with EV charging-dominant loads. Report this honestly — don't hide it, don't "fix" it.

---

## 4. Command Templates

### Quick eval from checkpoint (no training)
```bash
python evaluator_soh.py \
    --config v2g_grid_150_300.yaml \
    --n_test_cycles 25 \
    --load_model <CHECKPOINT_DIR_NAME> \
    --disable_battery_health \
    2>&1 | tee logs/formal_runs/Eval_<NAME>_$(date +%Y%m%d_%H%M%S).out
```

### Train with DTMF features
```bash
python train_soh.py \
    --policy td3 \
    --config v2g_grid_150_300.yaml \
    --seed 0 \
    --device cpu \
    --max_timesteps 500000 \
    --eval_freq 5000 \
    --disable_wandb \
    --voltage_penalty_weight 5000 \
    --reward_satisfaction_scale 1.0 \
    <MODULE SWITCHES> \
    2>&1 | tee logs/formal_runs/EXP_<ID>_$(date +%Y%m%d_%H%M%S).out
```

---

## 5. Paper Placeholder Fill Sequence

When data is collected, fill placeholders in this exact order to ensure consistency:

```
1. Extract EXP-A s0 values from baseline_A_eval.log
2. Extract EXP-B values from bh_B eval
3. Run EXP-C → extract values
4. Run EXP-D eval → extract values
5. Compute Δ_B-A, Δ_C-A, Δ_D-A
6. Fill Table 4-2 (A/D + Δ)
7. Fill Table 4-3 (A/B/C/D + Δs)
8. Run top-k sweep → fill Table 4-4
9. Compute [DEGRADATION_PLACEHOLDER]% = Δ_D-A degradation
10. Compute [VOLTAGE_PLACEHOLDER]% = (D_volt - A_volt) / A_volt × 100%
11. Compute [CRR_PLACEHOLDER]% = optimal CRR from Table 4-4
12. Replace all 3 placeholders in: paper/main.tex, paper/chapter1_introduction.tex,
    paper/chapter1_introduction_cn.tex, paper/chapter5_conclusion.tex,
    paper/abstract.tex
13. Generate all 4 figures
14. Verify cross-chapter placeholder consistency (grep PLACEHOLDER paper/)
```

---

## 6. Risk Register

| # | Risk | Likelihood | Impact | Mitigation |
|---|------|-----------|--------|-----------|
| 1 | EXP-C training shows voltage degradation with M2 alone | Low | High | Investigate TADSP implementation; may need parameter tuning |
| 2 | D checkpoint has bh_block_rate=0 (DA-BHF not active) | Medium | High | Retrain D from scratch with explicit switch verification |
| 3 | Top-k sweep shows voltage degradation at k=15 (earlier than expected) | Medium | Medium | Report honestly; this IS a finding about constraint sparsity |
| 4 | 25-ep replay files are corrupted or inaccessible | Low | Critical | Backup exists in replay/; verify all 25 files loadable |
| 5 | Existing checkpoints incompatible with current code | Low | Medium | Use git tag to match code version; or retrain |
| 6 | Metrics change meaning between evaluator versions | Low | High | Use evaluator_soh.py consistently; verify metric names |

---

## 7. Execution Checklist

```
PHASE 0 (30 min, no training)
[ ] 0.1 Extract EXP-A (s0) metrics → Table 4-2 Row A
[ ] 0.2 Extract EXP-A multi-seed (s0,s1,s2) aggregate
[ ] 0.3 Extract EXP-B metrics → Table 4-3 Row B
[ ] 0.4 Generate Table 4-1 from code/config

PHASE 1 (3-6 hours, 1 training run)
[ ] 1.1 Train EXP-C (M2 Only, seed=0, 200k steps)
[ ] 1.2 Evaluate EXP-C (25 episodes)

PHASE 2 (1-6 hours, depending on checkpoint validity)
[ ] 2.1 Verify D checkpoint bh_block_rate > 0
[ ] 2.2 If bh_block_rate=0: train new Full DTMF (500k steps)
[ ] 2.3 Evaluate EXP-D (25 episodes)

PHASE 3 (4 hours, inference only)
[ ] 3.1 Eval D at k=34 → row 1
[ ] 3.2 Eval D at k=25 → row 2
[ ] 3.3 Eval D at k=20 → row 3
[ ] 3.4 Eval D at k=15 → row 4
[ ] 3.5 Eval D at k=10 → row 5
[ ] 3.6 Eval D at k=5  → row 6
[ ] 3.7 Record per-step runtime for each k

PHASE 4 (30 min)
[ ] 4.1 Compute all Δ rows
[ ] 4.2 Fill all paper placeholders
[ ] 4.3 Verify cross-chapter consistency

PHASE 5 (5 hours)
[ ] 5.1 Generate FIG 4-1
[ ] 5.2 Generate FIG 4-2
[ ] 5.3 Generate FIG 4-3
[ ] 5.4 Generate FIG 4-4

PHASE 6 (optional, 12-36 hours)
[ ] 6.1 Multi-seed B (seeds 1, 42)
[ ] 6.2 Multi-seed C (seeds 1, 42)
[ ] 6.3 Multi-seed D (seeds 1, 42)
```
