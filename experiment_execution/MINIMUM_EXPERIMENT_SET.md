# MINIMUM_EXPERIMENT_SET.md — What Must Be Run, What Can Be Skipped

> **Principle**: Maximize reuse of existing assets. Only run what's strictly necessary.
> **Based on**: EXPERIMENT_ACCEPTANCE_REPORT.md + TABLE_FILL_STATUS.md + DTMF_VERIFICATION_REPORT.md

---

## 1. Assets We Already Have (ZERO new training needed)

| Asset | Paper Use | Action Needed |
|-------|-----------|---------------|
| **FROZEN BASELINE** (A/s0, 983938-base_A) | TABLE 4-2 Row A, TABLE 4-3 Row A, all Δ calculations | Extract metrics from `baseline_A_eval.log` |
| **A/s1** (629386_base_s1) | Multi-seed validation (§4.8) | Extract metrics from data.csv |
| **A/s2** (808402_base_s2) | Multi-seed validation (§4.8) | Extract metrics from data.csv |
| **bh_s0** (116677_bh_s0, Mar 23) | Can serve as M1 evidence if re-evaluated | Re-eval with `evaluator_soh.py` |
| **TABLE 4-1** (Config) | §4.1 | Fill from code — DONE |

These require **zero training**. Only metric extraction from existing logs.

---

## 2. Must Run (P0 — Paper Cannot Be Submitted Without These)

### EXP-FULL: Full DTMF Training (M1 + M2 Both Active)

**Why necessary**: DTMF_VERIFICATION_REPORT.md proves NO existing checkpoint has both M1 and M2 working simultaneously. This is the flagship experiment.

**What to run**:
```bash
python train_soh.py \
    --policy td3 \
    --config v2g_grid_150_300.yaml \
    --seed 0 \
    --device cpu \
    --max_timesteps 500000 \
    --eval_freq 5000 \
    --disable_wandb \
    --enable_ray_cbf 1 \
    --ray_cbf_topk_buses 34 \
    --ray_cbf_repair_strength 0.0 \
    --enable_battery_health \
    --bh_enable_shield \
    --bh_deg_cost_per_kwh 0.12 \
    --bh_soc_risk_coeff 2.0 \
    --bh_departure_risk_coeff 1.0 \
    --bh_profit_margin 0.0 \
    --voltage_penalty_weight 5000 \
    --reward_satisfaction_scale 1.0
```

**Verification**: After training, check that `bh_block_rate > 0` AND `active_bus_count > 0` AND `sat > 0.85`.

**Estimated time**: 6-12 hours (CPU, 500k steps).

**Paper output**: TABLE 4-2 Row D, TABLE 4-3 Row D, baseline for top-k sweep.

---

### EXP-TOPK: Top-K Constraint Selection Sweep (Inference Only)

**Why necessary**: Core method innovation claim (O(n²)→O(k·n)). No data exists.

**Prerequisite**: EXP-FULL completed.

**What to run**: Evaluate the EXP-FULL checkpoint at k ∈ {34, 25, 20, 15, 10, 5}, changing only `--ray_cbf_topk_buses`. NO retraining.

**Estimated time**: 4 hours (6 evals × ~40 min each, inference only).

**Paper output**: TABLE 4-4 (all 6 rows), FIG 4-3.

---

### EXP-C: M2 Only (TADSP Without DA-BHF)

**Why necessary**: Without C, we cannot claim "M2 independently maintains voltage." The ablation Δ_C-A is required for TABLE 4-3.

**Counter-argument for skipping**: If time is extremely limited, the paper narrative can emphasize that "M2 is baseline-preserving by design" using evidence from D (where M2 prevents voltage degradation from M1's discharge suppression). The Δ_D-A voltage ≈ 0 is the critical claim. But this weakens the "independent contribution" argument.

**Recommendation**: Run it. 200k steps is enough (shorter than Full DTMF).

**Estimated time**: 3-4 hours (CPU, 200k steps).

**Paper output**: TABLE 4-3 Row C, FIG 4-2.

---

## 3. Recommended to Run (P1 — Strengthens Paper)

### Re-evaluate bh_s0 with evaluator_soh.py

**Why**: bh_s0 is the ONLY existing checkpoint with working M1 + normal satisfaction. Re-evaluating it with the current evaluator gives us:
- Under/over voltage split
- bh_block_rate in standardized format
- Matching metric columns with other experiments
- A partial fill for TABLE 4-3 Row B

**What**: `python evaluator_soh.py --load_model td3_bh_v3b_s0_cont2m --n_test_cycles 25 --enable_battery_health --bh_enable_shield --bh_deg_cost_per_kwh 0.12`

**Estimated time**: 30 minutes (inference only).

---

## 4. Do NOT Run (P2 — Skip for Now)

| Experiment | Reason to Skip |
|-----------|----------------|
| Multi-seed B/C/D (seeds 1, 42) | Seeds 0/1/2 already available for baseline. Multi-seed for B/C/D can go in "future work" or be deferred to revision. |
| IEEE 123-bus generalization | Explicitly listed as future work in §4.8. |
| Runtime measurement (separate) | Can be recorded during top-k sweep — no separate experiment needed. |
| Convergence curves (FIG 4-4) | Can be extracted from EXP-FULL training log. If full training logs from A/B/C/D aren't available, generate from the training runs we're already doing. |

---

## 5. Execution Plan (The Shortest Path to Paper)

```
STEP 0 (30 min, no training):
  Extract all baseline metrics → fill TABLE 4-2 Row A, TABLE 4-3 Row A
  Fill TABLE 4-1 from code
  Re-evaluate bh_s0 → partial TABLE 4-3 Row B

STEP 1 (6-12 hours, 1 training run):
  EXP-FULL: Train Full DTMF (M1+M2, seed=0, 500k steps)
  → TABLE 4-2 Row D, TABLE 4-3 Row D
  → Verify: bh_block_rate > 0, active_bus_count > 0, sat > 0.85

STEP 2 (3-4 hours, 1 training run):
  EXP-C: Train M2 Only (seed=0, 200k steps)
  → TABLE 4-3 Row C

STEP 3 (4 hours, inference only):
  EXP-TOPK: Evaluate Full DTMF at k=34,25,20,15,10,5
  → TABLE 4-4 complete

STEP 4 (2 hours, computation only):
  Compute all Δ rows
  Replace all [DATA] placeholders
  Compute [DEGRADATION_PLACEHOLDER]%, [VOLTAGE_PLACEHOLDER]%, [CRR_PLACEHOLDER]%
  Fill paper placeholders across all chapters

STEP 5 (5 hours, plotting):
  Generate FIG 4-1, 4-2, 4-3, 4-4
```

**Total new training**: 2 runs (EXP-FULL + EXP-C) = ~10-16 hours CPU
**Total new inference**: 7 evals (top-k sweep 6 + bh_s0 re-eval 1) = ~5 hours
**Total computation**: ~3 hours
**Grand total to paper-complete**: ~18-24 hours

---

## 6. What NOT to Do

- ❌ Do NOT retrain A (baseline) — frozen baseline is verified and complete
- ❌ Do NOT run multi-seed B/C/D before P0 is complete
- ❌ Do NOT run 1M-step training — 500k for Full DTMF, 200k for C is sufficient
- ❌ Do NOT run top-k sweep before verifying EXP-FULL has both M1 and M2 working
- ❌ Do NOT use the April checkpoints (B v1/v2, D) — satisfaction is broken
- ❌ Do NOT train EXP-C before verifying EXP-FULL works (Full DTMF is more important)

---

## 7. Immediate First Step (Today)

**Action**: Extract all existing baseline metrics into a single reference file.

```bash
# Compute baseline metrics from frozen eval:
# From baseline_A_eval.log: profit=-2379.43±1312.43, sat=0.9286±0.0483, volt=114.0±121.71
# From data.csv: deg mean±std (to be computed)
# From base_s1, base_s2: multi-seed values

# Fill into: experiment_execution/BASELINE_METRICS_REFERENCE.md
```

This requires ZERO training, takes 30 minutes, and gives us the reference values that all subsequent experiments compare against.
