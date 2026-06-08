# TABLE_FILL_STATUS.md — Paper Table Fill-ability Assessment

> **Question**: Which paper tables can be filled RIGHT NOW from existing data, without any new experiments?

---

## TABLE 4-1: Experiment Configuration & Hyperparameters

| Attribute | Value |
|-----------|-------|
| **Rows needed** | ~20 parameter rows across TD3, DA-BHF, TADSP |
| **Rows ready** | **ALL 20** |
| **Missing rows** | 0 |
| **Missing metrics** | 0 |
| **Need experiment** | NO |
| **Priority** | DONE |

**Fill from**: `config_files/v2g_grid_150_300.yaml` + `train_soh.py` argparse defaults + `saved_models/A_baseline_td3_.../kwargs.yaml`

**Status**: ✅ **READY NOW** — This table contains NO experimental results, only configuration values from code.

---

## TABLE 4-2: Overall Performance Comparison (A vs D)

| Attribute | Value |
|-----------|-------|
| **Rows needed** | 3 (Pure TD3, Full DTMF, Δ%) |
| **Rows ready** | 1 of 3 |
| **Missing rows** | Row D (Full DTMF), Row Δ |
| **Missing metrics** | All 5 metrics for D |
| **Need experiment** | YES — EXP-D with working M1+M2 |
| **Priority** | P0 |

| Row | Status | Source |
|-----|--------|--------|
| Pure TD3 | ✅ **Ready** | `baseline_A_eval.log`: profit=-2379.43±1312.43, sat=0.9286±0.0483, volt=114.0±121.71, deg=0.03413±?, reward=-39573.17±39936.53 |
| Full DTMF | ❌ Not ready | No D eval with working modules + normal satisfaction exists |
| Δ (%) | ❌ Blocked | Depends on D row |

---

## TABLE 4-3: Ablation Results (A/B/C/D + Δ rows)

| Attribute | Value |
|-----------|-------|
| **Rows needed** | 7 (A, B, C, D, Δ_B-A, Δ_C-A, Δ_D-A) |
| **Rows ready** | 1 of 7 fully; 1 partial |
| **Missing rows** | 5 |
| **Need experiment** | YES — B retrain, C train, D retrain |
| **Priority** | P0 |

| Row | Status | Source |
|-----|--------|--------|
| A (Pure TD3) | ✅ Ready | Same as Table 4-2 Row A |
| B (M1 Only) | ⚠️ **Partial** | bh_s0 (Mar 23): deg=0.03274, sat=0.9489 — but OLD evaluator format, no bh_block_rate in CSV. Need re-eval with evaluator_soh.py. |
| C (M2 Only) | ❌ Missing | Never trained/evaluated |
| D (Full DTMF) | ❌ Not usable | 935474 eval exists but sat=0.70 — rejected |
| Δ_B-A | ❌ Blocked | Needs verified B |
| Δ_C-A | ❌ Blocked | Needs C |
| Δ_D-A | ❌ Blocked | Needs verified D |

**Note on B (bh_s0)**: If we accept the bh_s0 checkpoint as "M1 Only", we can partially fill Row B. But it needs re-evaluation with `evaluator_soh.py` to get bh_block_rate, under/over voltage split, and matching metric format.

---

## TABLE 4-4: Top-K Constraint Selection Sensitivity

| Attribute | Value |
|-----------|-------|
| **Rows needed** | 6 (k=34,25,20,15,10,5) |
| **Rows ready** | **0 of 6** |
| **Missing rows** | All 6 |
| **Need experiment** | YES — entire top-k sweep |
| **Priority** | P0 |

This table requires a working Full DTMF checkpoint (M1+M2 both active) evaluated at 6 different k values. Since no working D checkpoint exists, this table is completely blocked until D is retrained.

---

## TABLE 4-5 through 4-7 (Checking)

| Table | Paper Section | Exists? | Status |
|-------|-------------|---------|--------|
| TABLE 4-5 | 4.5 (Grid safety) | ❌ Not in paper | Paper only has Tables 4-1 through 4-4 |
| TABLE 4-6 | 4.6 (Top-k) | ❌ Not in paper | This IS Table 4-4 |
| TABLE 4-7 | 4.7 (Convergence) | ❌ Not in paper | Paper has FIG 4-4, not a table |

**The paper has exactly 4 tables**: 4-1 (config), 4-2 (overall), 4-3 (ablation), 4-4 (top-k).

---

## Summary

| Table | % Complete | Can Fill Now? | Blocked By |
|-------|-----------|---------------|------------|
| **TABLE 4-1** (Config) | 100% | ✅ YES | Nothing |
| **TABLE 4-2** (Overall) | 33% | ⚠️ Row A only | EXP-D retrain |
| **TABLE 4-3** (Ablation) | 14% | ⚠️ Row A only; B partial | EXP-B re-eval, EXP-C train, EXP-D retrain |
| **TABLE 4-4** (Top-k) | 0% | ❌ NO | EXP-D retrain + top-k sweep |

### Immediate Actions (no training needed):

1. **Fill TABLE 4-1 completely** — all values from code/config
2. **Fill TABLE 4-2 Row A** and **TABLE 4-3 Row A** from `baseline_A_eval.log`
3. **Compute TABLE 4-3 Row A degradation mean±std** from `data.csv`

### Actions requiring experiments:

1. **Re-evaluate bh_s0** with `evaluator_soh.py` → can partially fill TABLE 4-3 Row B
2. **Train + eval EXP-C** (M2 Only) → TABLE 4-3 Row C
3. **Retrain + eval EXP-D** (Full DTMF) → TABLE 4-2 Row D, TABLE 4-3 Row D
4. **Top-k sweep** on D checkpoint → TABLE 4-4
