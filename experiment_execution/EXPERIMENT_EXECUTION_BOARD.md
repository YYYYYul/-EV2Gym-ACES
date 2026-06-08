# EXPERIMENT_EXECUTION_BOARD.md — Ordered Execution Plan

> Rule: **Never rerun what already exists. Extract first, run only what's missing.**

---

## Phase 0: Metadata Extraction (NO TRAINING)

| Step | Action | Input | Expected Output | Est. Time | Risk |
|------|--------|-------|-----------------|-----------|------|
| **0.1** | Extract EXP-A (s0) all 5 metrics mean±std | `baseline_A_eval.log` + `results/eval_*_base_A/data.csv` | Table 4-2 Row A complete, Table 4-3 Row A complete | 15 min | None — data is verified |
| **0.2** | Extract EXP-B (s0) metrics | `results/eval_*_bh_B/data.csv` | Table 4-3 Row B complete | 10 min | None |
| **0.3** | Extract EXP-A multi-seed (s1, s2) | `results/eval_*_base_s1/data.csv`, `results/eval_*_base_s2/data.csv` | Mean±std across 3 seeds for baseline | 15 min | None |
| **0.4** | Verify EXP-D checkpoint validity | `saved_models/D_proposed_td3_shield_only-585498/` | Confirm checkpoint loads correctly | 5 min | Low |
| **0.5** | Generate Table 4-1 from code | `train_soh.py` defaults, `config_files/v2g_grid_150_300.yaml` | Finished Table 4-1 | 10 min | None |

**Phase 0 deliverables**: Table 4-2 Row A, Table 4-3 Rows A+B, seeds 0/1/2 baseline stats.

---

## Phase 1: Core Ablation Completion (P0)

| Step | Action | Input | Expected Output | Est. Time | Risk |
|------|--------|-------|-----------------|-----------|------|
| **1.1** | Evaluate EXP-D (Full DTMF) from checkpoint | D checkpoint, 25 replays, evaluator_soh.py | Table 4-2 Row D, Table 4-3 Row D | 30 min (eval only) | Low — checkpoint exists |
| **1.2** | **TRAIN + EVAL EXP-C** (M2 Only) | TD3 baseline policy + TADSP only, seed=0, 200k-500k steps | Table 4-3 Row C, Δ_C-A | 2-6 hours | Medium — needs training |
| **1.3** | Compute all Δ rows for Table 4-2 and 4-3 | Completed A/B/C/D metrics | Δ_B-A, Δ_C-A, Δ_D-A | 10 min | None |

**Phase 1 deliverables**: Tables 4-2 and 4-3 complete (all placeholder rows filled).

---

## Phase 2: Top-K Constraint Selection (P0 — KEY INNOVATION)

| Step | Action | Input | Expected Output | Est. Time | Risk |
|------|--------|-------|-----------------|-----------|------|
| **2.1** | Evaluate Full DTMF at k=34 (full) | D checkpoint, `--ray_cbf_topk_buses 34` | Table 4-4 Row 1 (baseline for top-k) | 30 min | Low |
| **2.2** | Evaluate Full DTMF at k=25 | D checkpoint, `--ray_cbf_topk_buses 25` | Table 4-4 Row 2 | 30 min | Low |
| **2.3** | Evaluate Full DTMF at k=20 | D checkpoint, `--ray_cbf_topk_buses 20` | Table 4-4 Row 3 | 30 min | Low |
| **2.4** | Evaluate Full DTMF at k=15 | D checkpoint, `--ray_cbf_topk_buses 15` | Table 4-4 Row 4 | 30 min | Low |
| **2.5** | Evaluate Full DTMF at k=10 | D checkpoint, `--ray_cbf_topk_buses 10` | Table 4-4 Row 5 | 30 min | Low |
| **2.6** | Evaluate Full DTMF at k=5 | D checkpoint, `--ray_cbf_topk_buses 5` | Table 4-4 Row 6 | 30 min | Medium — extreme constraint reduction |
| **2.7** | Measure per-step inference time for each k | D checkpoint, each k value, timer | Table 4-4 runtime column | 1 hour | Low — measure during eval |

**IMPORTANT**: Steps 2.1-2.6 are **inference only** (evaluation, NOT retraining). Use the same D checkpoint for all k values. Only change `--ray_cbf_topk_buses`.

**Phase 2 deliverables**: Table 4-4 complete (all 6 rows × 6 columns).

---

## Phase 3: Deep Analysis & Figures (P1)

| Step | Action | Input | Expected Output | Est. Time | Risk |
|------|--------|-------|-----------------|-----------|------|
| **3.1** | Generate FIG 4-1 (battery health) | A/B/D eval data with per-episode degradation, SOC distributions | FIG 4-1 PDF (2 subplots) | 1 hour | Low — data exists |
| **3.2** | Generate FIG 4-2 (voltage safety) | A/C/D eval data with per-bus voltage | FIG 4-2 PDF (3 subplots) | 1 hour | Medium — C data needed first |
| **3.3** | Generate FIG 4-3 (top-k trade-off) | Table 4-4 data | FIG 4-3 PDF (3 subplots) | 1 hour | Low — depends on Phase 2 |
| **3.4** | Generate FIG 4-4 (convergence) | Training logs from A/B/C/D | FIG 4-4 PDF (3 subplots) | 1.5 hours | Medium — needs full training curves |

**Phase 3 deliverables**: All 4 figures as PDF files.

---

## Phase 4: Multi-Seed Validation (P1)

| Step | Action | Input | Expected Output | Est. Time | Risk |
|------|--------|-------|-----------------|-----------|------|
| **4.1** | Train B (M1 Only) seed 1 | Same as EXP-B, seed=1 | 2nd seed for B | 2-6 hours | Low |
| **4.2** | Train B (M1 Only) seed 42 | Same as EXP-B, seed=42 | 3rd seed for B | 2-6 hours | Low |
| **4.3** | Repeat 4.1-4.2 for C, D | Same patterns | Multi-seed for all variants | 12-36 hours | Medium — time-consuming |

**Phase 4 deliverables**: Multi-seed mean±std for all variants. Can be deferred to post-paper revision.

---

## Phase 5: Future Work (P2)

| Step | Action | Purpose |
|------|--------|---------|
| 5.1 | IEEE 123-bus evaluation | Scalability evidence |
| 5.2 | Cross-scenario evaluation | Robustness evidence |
| 5.3 | Adaptive k dynamic selection | Future method improvement |

**Phase 5 is explicitly OUT OF SCOPE for current paper submission.**

---

## Execution Order Summary

```
Phase 0 (1 hour, no training)
  └─► Extract existing data, fill Table 4-2 Row A, Table 4-3 Rows A+B

Phase 1 (2-6 hours, 1 training run)
  └─► EXP-D eval (30 min) + EXP-C train+eval (2-6h)
  └─► Complete Tables 4-2, 4-3

Phase 2 (4 hours, inference only)
  └─► Top-k sweep: evaluate at 6 k values
  └─► Complete Table 4-4

Phase 3 (5 hours, plotting)
  └─► Generate all 4 figures from Phase 1+2 data

Phase 4 (12-36 hours, optional)
  └─► Multi-seed validation
```

## Critical Path (minimum for paper)

```
Phase 0 → Phase 1 → Phase 2 → Phase 3
  (1h)     (2-6h)    (4h)     (5h)

Total critical path: ~12-16 hours
```

## Risk Items

| Risk | Mitigation |
|------|-----------|
| EXP-C training diverges | Use same TD3 architecture and LR as baseline; TADSP is post-hoc so shouldn't affect convergence |
| Top-k sweep shows unexpected degradation at moderate k | Report honestly; this IS a finding (constraint sparsity upper bound) |
| D checkpoint doesn't load | Retrain D from scratch (adds 2-6 hours) |
| Existing evals used different protocol (5 vs 25 eps) | All existing evals verified as 25-episode |
