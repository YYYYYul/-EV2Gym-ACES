# DATA_AVAILABILITY_REPORT.md — What Exists vs What's Needed

> Scan date: 2026-05-19

---

## 1. Experiment Results (evaluation outputs)

| Experiment | Data Exists? | Location | Content | Confidence | Need Rerun? |
|-----------|-------------|----------|---------|------------|-------------|
| **EXP-A** (Pure TD3, s0) | ✅ Yes | `results/eval_*_983938-base_A/` | `data.csv` (25 rows), `algorithm_names.txt`, `v2g_grid_150_300.yaml`, `grid_voltage.png/pdf`, `grid_power.png`, `plot_results_dict.pkl.gz` | ✅ HIGH — 25-ep eval, eval log at `baseline_A_eval.log` | **NO** — data is complete and verified |
| **EXP-B** (M1 Only) | ✅ Yes | `results/eval_*_523444_bh_B/` | `data.csv`, `algorithm_names.txt`, config yaml | ⚠️ MEDIUM — eval exists but metrics not extracted to paper format | **NO** — data exists, needs extraction only |
| **EXP-C** (M2 Only) | ❌ No | — | No dedicated C eval directory found | — | **YES** — must run from checkpoint |
| **EXP-D** (Full DTMF) | ⚠️ Partial | `results/eval_*_523444_bh_B/` may contain D eval; `saved_models/D_proposed_td3_shield_only-585498/` has checkpoint | Checkpoint exists, eval unclear | ⚠️ LOW — eval results ambiguous | **MAYBE** — verify first |
| **EXP-TOPK** (k sweep) | ❌ No | — | No top-k sweep data anywhere | — | **YES** — highest priority gap |
| **EXP-SEED1/42** | ❌ No | — | No multi-seed eval | — | **YES** — after P0 complete |
| **EXP-RUNTIME** | ❌ No | — | No runtime measurements | — | **YES** — collect during top-k sweep |
| **EXP-A (s1)** | ⚠️ Partial | `results/eval_*_629386_base_s1/` | 25-ep eval, seed 1 | ✅ HIGH | **NO** |
| **EXP-A (s2)** | ⚠️ Partial | `results/eval_*_808402_base_s2/` | 25-ep eval, seed 2 | ✅ HIGH | **NO** |

---

## 2. Checkpoints (saved models)

| Model | Exists? | Path | Size | Status |
|-------|---------|------|------|--------|
| TD3 baseline (seed 0) | ✅ | `saved_models/A_baseline_td3_20260402_1101-985440_base_A/` | 3.7 MB | **FROZEN BASELINE** |
| TD3 baseline (seed 0, alt) | ✅ | `saved_models/td3_base_s0-985440/` | 3.7 MB | Duplicate |
| TD3 baseline (seed 1) | ✅ | `saved_models/td3_base_s1-240891/` | 3.7 MB | Multi-seed |
| TD3 baseline (seed 2) | ✅ | `saved_models/td3_base_s2-990298/` | 3.7 MB | Multi-seed |
| M1 Only (B) | ✅ | `saved_models/B_proposed_td3_bh2p0_20260403_1322-985440_bh_B/` | 3.7 MB | Existing |
| M2 Only (C) | ❌ | — | — | **MISSING** |
| Full DTMF (D) | ✅ | `saved_models/D_proposed_td3_shield_only-585498/` | 3.7 MB | Existing |
| base-585498 (recent) | ✅ | `saved_models/base-585498/` | 33 MB | Recent training |
| base-770487 (recent) | ✅ | `saved_models/base-770487/` | 33 MB | Recent training |
| BH v3b cont2m | ✅ | `saved_models/td3_bh_v3b_s0_cont2m/` | 7.2 MB | Legacy |

---

## 3. Training Logs

| Run | Exists? | Location | Content |
|-----|---------|----------|---------|
| A baseline training | ⚠️ | `logs/TD3_1/events.out.tfevents...` (TensorBoard) | Early training events only |
| A baseline (wandb) | ⚠️ | `wandb/offline-run-20260310_220148-td3_base_s0-985440/` | Early training snapshot (~24h runtime) |
| B M1Only recent | ✅ | `logs/formal_runs/B_M1Only_200k_*.out` (2 files) | 200k-step training logs |
| D Full recent | ✅ | `logs/formal_runs/D_M1M2_Full_200k_*.out` | 200k-step training log |
| Improved TD3 Full 500k | ✅ | `logs/formal_runs/ImprovedTD3_Full_500k_*.out` (2 files) | 500k-step training logs |
| VSDG experiments | ✅ | `logs/formal_runs/D2_VSDG_*.out` (2 files) | Auxiliary experiments |
| UV Rescue experiments | ✅ | `logs/formal_runs/UV_Rescue_*.out`, `UVC_*.out`, `VoltageRescue_*.out` | Auxiliary experiments |

---

## 4. Replay Files (evaluation data)

| Set | Exists? | Location | Count |
|-----|---------|----------|-------|
| 150cs 25-ep eval set | ✅ | `replay/150cs_v2g_grid_150_300/` | 25 `.pkl` files (~6.6 GB) |
| 150cs 25-ep (alt) | ✅ | `replay/v2g_grid_150_300_25evals/` | 25 `.pkl` files |
| Other replay sets | ✅ | `replay/` (various dirs) | Multiple sets for different configs |

---

## 5. Results Analysis (generated plots/CSVs)

| File | Exists? | Content |
|------|---------|---------|
| `results_analysis/bh_vs_baseline/group_summary_episode_level.csv` | ✅ | Aggregated eval metrics |
| `results_analysis/bh_vs_baseline/run_level_means.csv` | ✅ | Run-level means |
| `results_analysis/bh_vs_baseline/matched_episode_level.csv` | ✅ | Per-episode matched data |
| `results_analysis/bh_vs_baseline/baseline_vs_bh_episode_boxplots.png` | ✅ | Boxplot figure |
| `results_analysis/bh_vs_baseline/baseline_vs_bh_run_means.png` | ✅ | Run means figure |
| `results_analysis/base_vs_bh_s0_compare_curves.png` | ✅ | Comparison curves |
| `results_analysis/base_vs_bh_s0_compare_curves_rolling5.png` | ✅ | Rolling mean curves |
| `results_analysis/plots_all_avg.py` | ✅ | Plotting script |
| `results_analysis/visualize_voltage.py` | ✅ | Voltage visualization script |
| `results_analysis/process_wandbcsvs.py` | ✅ | W&B data processing |

---

## 6. Gap Analysis: What We CAN Fill from Existing Data

| Paper Element | Can Fill From Existing? | Source |
|--------------|------------------------|--------|
| Table 4-2, Row A (Pure TD3) | ✅ YES | `baseline_A_eval.log` — profit=-2379.43, sat=0.9286, volt=114.0; need deg from data.csv |
| Table 4-2, Row D (Full DTMF) | ⚠️ MAYBE | Need to run eval from D checkpoint |
| Table 4-3, Row A | ✅ YES | Same as above |
| Table 4-3, Row B | ⚠️ MAYBE | `results/eval_*_bh_B/data.csv` — needs extraction |
| Table 4-3, Row C | ❌ NO | Must train/evaluate C variant |
| Table 4-3, Row D | ⚠️ MAYBE | Same as Table 4-2 Row D |
| Table 4-4 (all rows) | ❌ NO | Must run top-k sweep |
| FIG 4-1 | ⚠️ PARTIAL | A+B eval data exists; need plot script |
| FIG 4-2 | ⚠️ PARTIAL | A eval data exists; need C+D for comparison |
| FIG 4-3 | ❌ NO | Requires top-k sweep data |
| FIG 4-4 | ⚠️ PARTIAL | Training logs exist for A (partial), B (200k), D (200k) |
| EXP-A multi-seed (s1, s2) | ✅ YES | `results/eval_*_base_s1/`, `results/eval_*_base_s2/` |

---

## 7. Priority Action Items

### Immediate (can do now without running anything)

1. **Extract EXP-A metrics** from `baseline_A_eval.log` + `data.csv` → fill Table 4-2 Row A, Table 4-3 Row A
2. **Extract EXP-B metrics** from `results/eval_*_bh_B/data.csv` → fill Table 4-3 Row B
3. **Extract EXP-A multi-seed** from s1/s2 eval dirs → compute mean±std across 3 seeds
4. **Extract EXP-A baseline metrics from s0 data.csv** (degradation mean±std)

### Requires Running (in priority order)

1. **EXP-C eval**: Train M2 Only (TD3 + TADSP, no DA-BHF) or evaluate from existing checkpoint
2. **EXP-D eval**: Verify D checkpoint produces results; run eval if needed
3. **EXP-TOPK**: Top-k sweep on Full DTMF checkpoint (k=5,10,15,20,25,34) — **highest priority new experiment**
4. **EXP-RUNTIME**: Collect per-step timing during top-k sweep
5. **EXP-CONV**: Extract training curves from logs or retrain with full logging
