# EXPERIMENT_ACCEPTANCE_REPORT.md — Asset Audit Against Paper Requirements

> **Audit date**: 2026-05-20
> **Method**: Read-only scan of all results/, logs/, saved_models/, eval logs
> **Verdict**: 2 of 7 paper experiments fully covered by existing assets. 5 need new training.

---

## 1. Complete Asset Inventory

### 1.1 All Evaluation Results (11 directories, chronological)

| # | Directory (abbreviated) | Date | Algorithm | Format | N | profit | sat | deg | volt | bh_rate | Usable? |
|---|------------------------|------|-----------|--------|---|--------|-----|-----|------|---------|----------|
| 1 | `...0315_522784_base_s0` | Mar 15 | td3_base_s0-985440 | OLD (26c) | 25 | -2521.77 | 0.9448 | 0.03172 | 133.2 | N/A | ✅ A/s0 (old evaluator) |
| 2 | `...0317_629386_base_s1` | Mar 17 | td3_base_s1-240891 | OLD (26c) | 25 | -2484.03 | 0.9422 | 0.03322 | 115.8 | N/A | ✅ A/s1 (old evaluator) |
| 3 | `...0319_808402_base_s2` | Mar 19 | td3_base_s2-990298 | OLD (26c) | 25 | -2489.14 | 0.9461 | 0.03314 | 122.2 | N/A | ✅ A/s2 (old evaluator) |
| 4 | `...0323_116677_bh_s0` | Mar 23 | td3_bh_v3b_s0_cont2m | NEW (32c) | 25 | -2550.39 | 0.9489 | 0.03274 | 127.1 | 14.36% | ✅ **BEST M1 variant** |
| 5 | `...0323_621641_sb3_td3_s0` | Mar 23 | SB3 TD3 | NEW (32c) | 25 | — | — | — | — | — | ❌ SB3, not our TD3 |
| 6 | `...0403_101329` | Apr 3 | B (bh2p0 v1) | NEW (32c) | 25 | -589.01 | 0.6229 | 0.03974 | 99.1 | 0% | ❌ sat collapsed, M1 OFF |
| 7 | `...0403_983938-base_A` | Apr 3 | A (baseline) | NEW (32c) | 25 | -2379.43 | 0.9286 | 0.03413 | 114.0 | 0% | ✅ **FROZEN BASELINE** |
| 8 | `...0404_522943` | Apr 4 | — | EMPTY | 0 | — | — | — | — | — | ❌ No data |
| 9 | `...0404_523444_bh_B` | Apr 4 | B (bh2p0 v2) | NEW (32c) | 25 | -726.74 | 0.6504 | 0.04076 | 100.8 | 0% | ❌ sat collapsed, M1 OFF |
| 10 | `...0404_935474` | Apr 4 | D (shield_only) | NEW (32c) | 25 | -979.18 | 0.7029 | 0.03791 | 105.9 | 16.74% | ❌ sat collapsed |
| 11 | `...0407_781446` | Apr 7 | F (SOC Masking) | NEW (32c) | 25 | -1814.10 | 0.8228 | 0.02560 | 125.2 | 0.14% | ⚠️ Interesting deg, sat low |

### 1.2 All Checkpoints

| # | Path | Role | Status |
|---|------|------|--------|
| 1 | `saved_models/A_baseline_td3_20260402_1101-985440_base_A/` | FROZEN BASELINE (A, s0) | ✅ Verified |
| 2 | `saved_models/td3_base_s0-985440/` | A/s0 (alt, older) | ✅ Duplicate |
| 3 | `saved_models/td3_base_s1-240891/` | A/s1 | ✅ |
| 4 | `saved_models/td3_base_s2-990298/` | A/s2 | ✅ |
| 5 | `saved_models/B_proposed_td3_bh2p0_20260403_1322-985440_bh_B/` | B (M1) — **sat broken** | ❌ |
| 6 | `saved_models/D_proposed_td3_shield_only-585498/` | D — **sat broken** | ❌ |
| 7 | `saved_models/td3_bh_v3b_s0_cont2m/` | bh_s0 (M1 working!) | ✅ **Best M1** |
| 8 | `saved_models/E_proposed_td3_SPHS_final-585498/` | E (SPHS) — legacy | ❌ |
| 9 | `saved_models/F_proposed_td3_SOC_Masking-585498/` | F (SOC Mask) | ⚠️ |

### 1.3 Eval Logs (root directory)

| File | BH Config | Result |
|------|-----------|--------|
| `baseline_A_eval.log` | BH=OFF | ✅ A/s0 verified: sat=0.9286, deg=0.034, volt=114.0 |
| `eval_B_final.log` | BH=OFF | ❌ B eval: sat not printed but data.csv shows 0.65 |
| `eval_B_shield.log` | **BH=ON** (λ=2.0, cost=0.1) | ❌ B+shield: sat=0.6799, bh_rate=16.17% — M1 WORKS but sat BROKEN |
| `eval_D_final.log` | **BH=ON** (cost=0.1) | ❌ D: sat=0.7029, bh_rate=16.57% — M1 WORKS but sat BROKEN |
| `postmortem_B_eval.log` | BH=OFF | ❌ B v1 eval |

---

## 2. Acceptance Verdict by Paper Experiment

| EXP | Paper § | Eval Exists? | 25-ep? | Metrics OK? | BH Works? | Verdict | Need Rerun? |
|-----|---------|-------------|--------|-------------|-----------|---------|-------------|
| **A/s0** (Frozen Baseline) | 4.2, 4.3 | ✅ 983938-base_A | ✅ | ✅ sat=0.93 | N/A | **ACCEPTED** | NO |
| **A/s1** (Multi-seed) | 4.8 | ✅ 629386_base_s1 | ✅ | ✅ sat=0.94 | N/A | **ACCEPTED** (old format) | NO |
| **A/s2** (Multi-seed) | 4.8 | ✅ 808402_base_s2 | ✅ | ✅ sat=0.95 | N/A | **ACCEPTED** (old format) | NO |
| **B** (M1 Only) | 4.3 | ⚠️ bh_s0 (Mar 23) | ✅ | ✅ sat=0.95 | ✅ bh_rate=14.36% | **CONDITIONALLY ACCEPTED** | MAYBE — different checkpoint name, old eval |
| **C** (M2 Only) | 4.3 | ❌ | — | — | — | **MISSING** | YES |
| **D** (Full DTMF) | 4.2, 4.3 | ❌ (935474 sat broken) | ✅ (but sat=0.70) | ❌ sat collapsed | ⚠️ M1=16.7%, M2=unknown | **REJECTED** | YES |
| **Top-k Sweep** | 4.6 | ❌ | — | — | — | **MISSING** | YES |
| **Convergence** | 4.7 | ⚠️ Partial logs | ⚠️ | ⚠️ | ⚠️ | **PARTIAL** | YES (need full curves) |

---

## 3. The Satisfaction Collapse Problem (Critical Finding)

All B and D evaluations from April 3-7 show satisfaction=0.62-0.70, compared to baseline=0.93 and bh_s0 (March 23)=0.95.

| Checkpoint | Train date | Eval date | Satisfaction | Diagnosis |
|-----------|-----------|-----------|-------------|-----------|
| A (baseline) | Apr 2 | Apr 3 | **0.9286** | ✅ Normal — trained with original `train.py` |
| bh_s0 | ~Mar 23 | Mar 23 | **0.9489** | ✅ Normal — trained with `train_soh.py`, M1 active |
| B (bh2p0 v1) | ~Apr 3 | Apr 3 | 0.6229 | ❌ Collapsed |
| B (bh2p0 v2) | ~Apr 3-4 | Apr 4 | 0.6504 | ❌ Collapsed |
| D (shield_only) | ~Apr 4 | Apr 4 | 0.7029 | ❌ Collapsed |

**Root cause hypothesis**: A code change between March 23 and April 3 in train_soh.py or reward.py broke satisfaction during training. The April checkpoints produce agents that can't satisfy EV charging demand. The baseline checkpoint (trained with original train.py) is unaffected.

**Implication**: The April B and D checkpoints are UNUSABLE for the paper. They must be retrained with the fixed code.

---

## 4. The bh_s0 Exception — Our Best Existing M1 Asset

The March 23 evaluation (`bh_s0`, checkpoint `td3_bh_v3b_s0_cont2m`) is the ONLY evaluation showing:
- ✅ Normal satisfaction (0.9489 — actually BETTER than baseline 0.9286)
- ✅ Real DA-BHF filtering (bh_block_rate=14.36%, 111 blocks out of 773 candidates per episode)
- ✅ Degradation improvement (0.03274 vs baseline 0.03413 = **4.1% reduction**)
- ⚠️ Slightly worse voltage (127.1 vs 114.0 = +11.5%)
- ✅ Profit comparable (-2550.39 vs -2379.43)

**BUT**: This evaluation uses the OLD evaluator format (26 columns), which lacks:
- Under/over voltage split
- bh_block_rate column in CSV (computed from bh_blk/bh_cand in log)
- ray_lambda, ray_shield_rate (M2 was likely OFF)

The checkpoint itself is stored at `saved_models/td3_bh_v3b_s0_cont2m/` (7.2 MB).

---

## 5. Final Acceptance Summary

| Status | Count | Experiments |
|--------|-------|-------------|
| **ACCEPTED** — direct paper use | 4 | A/s0 (frozen baseline), A/s1, A/s2 (multi-seed) |
| **CONDITIONALLY ACCEPTED** | 1 | bh_s0 as M1 proxy (need re-eval with new evaluator) |
| **REJECTED** — must retrain | 3 | B (M1), D (Full DTMF), Top-k sweep |
| **MISSING** — never run | 2 | C (M2 Only), Top-k sweep |

**Bottom line**: 0 of 4 ablation variants (A/B/C/D) have complete, verified, paper-quality evaluations from the same code version. 3 of 4 need new training. The top-k sweep has never been run.
