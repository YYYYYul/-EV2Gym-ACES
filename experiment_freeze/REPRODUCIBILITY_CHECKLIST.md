# REPRODUCIBILITY_CHECKLIST.md

> **Target**: Reproduce baseline results from frozen checkpoint ONLY.
> **Principle**: Can a new researcher download checkpoint + config + eval script and get the same numbers?
> **Date**: 2026-05-19

---

## 1. Available Assets

| Asset | Path | Status |
|-------|------|--------|
| Checkpoint | `saved_models/A_baseline_td3_20260402_1101-985440_base_A/model.best_actor` | ✅ Present (416 KB) |
| Checkpoint (critic) | `saved_models/A_baseline_td3_20260402_1101-985440_base_A/model.best_critic` | ✅ Present (832 KB) |
| Optimizer state | `saved_models/.../model.best_actor_optimizer` (834 KB), `model.best_critic_optimizer` (1.7 MB) | ✅ Present |
| Config (training) | `saved_models/A_baseline_td3_20260402_1101-985440_base_A/config.yaml` | ✅ Present |
| Training kwargs | `saved_models/A_baseline_td3_20260402_1101-985440_base_A/kwargs.yaml` | ✅ Present |
| Config (eval) | `results/eval_*_base_A/v2g_grid_150_300.yaml` | ✅ Present |
| Replay files (25) | `replay/150cs_v2g_grid_150_300/*.pkl` | ✅ Present (6.6GB total) |
| Eval log | `baseline_A_eval.log` | ✅ Present |
| Eval results | `results/eval_*_base_A/data.csv` | ✅ Present |
| Eval plots | `results/eval_*_base_A/grid_voltage.png`, `grid_power.png` | ✅ Present |
| Training log | `logs/TD3_1/events.out.tfevents...` (TensorBoard) | ⚠️ Partial — only one file |
| W&B run data | `wandb/offline-run-20260310_220148-td3_base_s0-985440/` | ⚠️ Only early training snapshot |

---

## 2. Reproducibility Assessment

### 2.1 Eval-only reproduction (CHECKPOINT → RESULTS)

| Step | Required Asset | Status | Notes |
|------|---------------|--------|-------|
| Load checkpoint | `model.best_actor` | ✅ | Actor weights present |
| Load environment config | `v2g_grid_150_300.yaml` | ✅ | Config present and intact |
| Load replays | 25 `.pkl` files | ✅ | Replay files present |
| Run evaluator | `evaluator_soh.py` | ✅ | Script present |
| Get results | Same as baseline ± machine precision | ✅ | Expected to reproduce identically |

**Verdict**: ✅ **REPRODUCIBLE** — Evaluation can be reproduced from checkpoint alone.

### 2.2 Training reproduction (SCRATCH → CHECKPOINT)

| Step | Required Asset | Status | Notes |
|------|---------------|--------|-------|
| Training script | `train.py` | ✅ | Present |
| Config | `v2g_grid_150_300.yaml` | ✅ | Present |
| Seed | 0 | ✅ | Known |
| Max steps | 10,000,000 | ✅ | Known from wandb args |
| Batch size | UNKNOWN | ❌ | Not recorded in kwargs or config |
| Reward function mapping | UNKNOWN | ⚠️ | `grid_v2g_profitmax` → which reward.py function? |
| Training device | CPU | ✅ | Known |
| Full hyperparameters | Partially known | ⚠️ | Gamma, buffer size unknown |
| Training log (reference) | Missing | ❌ | Cannot verify training curve convergence |

**Verdict**: ⚠️ **PARTIALLY REPRODUCIBLE** — Training can be approximately reproduced but exact match not guaranteed due to unknown batch size and reward mapping.

---

## 3. Missing Assets

| # | Asset | Impact | Recovery Action |
|---|-------|--------|-----------------|
| 1 | **Batch size** | Medium | Check `train.py` argparse default; search TensorBoard events |
| 2 | **Discount factor (gamma)** | Low | Check `train.py` default (likely 0.99) |
| 3 | **Replay buffer size** | Low | Check `train.py` default |
| 4 | **Reward function mapping** | Medium | Trace scenario string `grid_v2g_profitmax` → reward function in `train.py` |
| 5 | **Training convergence curve** | Medium | Extract from `logs/TD3_1/` TensorBoard events |
| 6 | **Final training step number** | Low | Extract from wandb summary or checkpoint metadata |

---

## 4. Risk Configuration (Things That Could Break Reproduction)

| # | Risk | Severity | Mitigation |
|---|------|---------|-----------|
| 1 | **Replay files overwritten** | Critical | Replays are in `replay/` which is `.gitignore`d. Make external backup. |
| 2 | **Checkpoint deleted** | Critical | `saved_models/` is `.gitignore`d. Make external backup. |
| 3 | **Evaluator code changed** | High | Pin evaluator_soh.py with git commit. |
| 4 | **Python/CUDA version change** | Medium | Record environment.yml (present in wandb snapshot). |
| 5 | **Config file modified** | Medium | Config is committed to git. Use git tag to reference. |
| 6 | **Random seed in eval** | Low | Evaluator uses fixed seed=91 (hardcoded in evaluator_soh.py line 68). |
| 7 | **Replay generation logic changed** | Medium | Replay generation depends on ev2gym environment code. Freeze ev2gym version. |

---

## 5. What Cannot Be Recovered

| Item | Reason |
|------|--------|
| Exact training trajectory (per-step loss/reward) | Only early W&B snapshot; full training log may be in `logs/TD3_1/` |
| Training time breakdown | No timing log found |
| Exact epoch ↔ step mapping | Unknown batch size prevents calculation |

---

## 6. Items Requiring Manual Confirmation

- [ ] **Batch size**: Read `train.py` argparse `--batch_size` default value
- [ ] **Reward mapping**: Search `train.py` for `grid_v2g_profitmax` → reward function
- [ ] **Gamma**: Read `train.py` argparse `--gamma` default value
- [ ] **Evaluator identity**: Confirm whether `evaluator.py` or `evaluator_soh.py` was used (the BH config printed in eval log suggests evaluator_soh.py)
- [ ] **Replay backup**: Copy `replay/150cs_v2g_grid_150_300/` to external storage
- [ ] **Checkpoint backup**: Copy `saved_models/A_baseline_td3_20260402_1101-985440_base_A/` to external storage

---

## 7. Quick Reproduction Command

```bash
# Reproduce baseline evaluation (from project root):
python evaluator_soh.py \
    --config v2g_grid_150_300.yaml \
    --n_test_cycles 25 \
    --load_model A_baseline_td3_20260402_1101-985440 \
    --disable_battery_health

# Expected output matches baseline_A_eval.log:
#   total_profits: -2379.43 ± 1312.43
#   average_user_satisfaction: 0.9286 ± 0.0483
#   voltage_violation_counter: 114.0 ± 121.71
```
