# DTMF_VERIFICATION_REPORT.md — Does M1 and M2 Actually Work?

> **Question**: Do existing checkpoints labeled "B" (M1) and "D" (Full DTMF) actually have working modules, or is it just naming?
> **Method**: Read eval logs, check bh_block_rate, bh_penalty_total, ray_lambda, repair metrics.
> **Principle**: NEVER trust checkpoint names. Only trust logs.

---

## 1. Module 1 (DA-BHF) Verification

### Evidence Table

| Checkpoint | Eval Log | BH Config in Eval | bh_block_rate | bh_penalty/ep | bh_blocked/ep | bh_cand/ep | **M1 Working?** |
|-----------|----------|-------------------|---------------|---------------|---------------|------------|-----------------|
| A (baseline) | `baseline_A_eval.log` | BH=OFF | 0% | 0 | 0 | 0 | N/A (correct for baseline) |
| B v1 (bh2p0, Apr 3) | `postmortem_B_eval.log` | BH=OFF | 0% | 0 | 0 | 0 | ❌ Evaluated with BH=OFF |
| B v1 (bh2p0, Apr 3) | 101329 data.csv | — | 0% | 0 | 0 | 0 | ❌ M1 NOT filtering |
| B v2 (bh2p0, Apr 4) | `eval_B_final.log` | BH=OFF | 0% | 0 | 0 | 0 | ❌ Evaluated with BH=OFF |
| B v2 (bh2p0, Apr 4) | 523444_bh_B data.csv | — | 0% | 0 | 0 | 0 | ❌ M1 NOT filtering (checkpoint has no shield) |
| B v2 + shield | `eval_B_shield.log` | **BH=ON** (λ=2.0, c=0.1) | **16.17%** | 2256.82 | 826.32 | ~5110 | ✅ **M1 WORKS when eval enables it** |
| bh_s0 (Mar 23) | 116677_bh_s0 data.csv | — | **14.36%** | 359.22 | 111 | 773 | ✅ **M1 WORKS** |
| D (shield_only) | `eval_D_final.log` | **BH=ON** (c=0.1) | **16.57%** | 2000.21 | 781.76 | ~4718 | ✅ **M1 WORKS** |
| D (shield_only) | 935474 data.csv | — | **16.74%** | 2000.21 | 781 | 4670 | ✅ M1 WORKS |
| B_M1Only_200k (recent) | formal_runs log | seed=42 | **50.39%** | — | — | — | ✅ **M1 WORKS strongly** (recent code) |

### M1 Verdict

**M1 (DA-BHF) CAN work** — when the evaluator enables it with `--enable_battery_health --bh_enable_shield --bh_deg_cost_per_kwh 0.1`. But:

1. The April B checkpoints were **trained WITHOUT shield** (bh_block_rate=0 even when eval disables shield). The shield is an **evaluation-time** feature, not baked into the checkpoint. When eval enables BH, M1 filters 16-17%.
2. The recent `B_M1Only_200k` (seed=42, May 14) achieves 50.39% block rate — much stronger filtering with tuned parameters.
3. The March 23 bh_s0 achieves 14.36% with working satisfaction.

**Key insight**: M1 filtering rate depends on `--bh_deg_cost_per_kwh` and `--bh_soc_risk_coeff`. The April evals used c=0.1 which gives ~16% block rate. The May 14 run (with different parameters) gives 50%.

---

## 2. Module 2 (TADSP) Verification

### Evidence Table

| Checkpoint | Source | ray_lambda_mean | ray_shield_rate | repair_active_rate | active_bus_count | constraint_reduction | **M2 Working?** |
|-----------|--------|-----------------|-----------------|--------------------|--------------------|--------------------|-----------------|
| B_M1Only_200k (May 14, s42) | formal_runs | 1.000 | 0% | 0% | 0/33 | 1.000 | ❌ M2=OFF (correct for B) |
| D_M1M2_Full_200k (May 14, s42) | formal_runs | 1.000 | 0% | 25% | 33/33 | 0.000 | ✅ M2=ON (active_bus=33, repair active) |
| ImprovedTD3_Full_500k (May 11) | formal_runs | 1.000 | 0% | 100% | 33/33 | 0.000 | ✅ M2=ON (repair always active) |
| D (shield_only, Apr 4) | eval_D_final.log | NOT LOGGED | — | — | — | — | ⚠️ UNKNOWN (eval log doesn't capture M2 metrics) |

### M2 Verdict

**M2 (TADSP) CAN work** — but evidence is only from recent `formal_runs` logs (May 11-14, seed=42). Key observations:

1. `ray_lambda_mean = 1.0` in ALL runs — baseline policy actions are predicted safe by the linearized model. The safety projection is **preventive**, not active.
2. `ray_shield_rate = 0%` — λ never drops below 1.0. Safety projection doesn't actually modify actions because they're already safe.
3. `repair_active_rate = 25-100%` — topology-aware repair IS active, redistributing power. But `repair_action_norm = 0.0` in B_M1Only and very small in D_M1M2 (0.55 in ImprovedTD3).
4. `active_bus_count = 33/33` — full constraint checking (no top-k reduction in these runs).

**Critical gap**: NO evaluation of the D checkpoint (shield_only) captured M2 metrics (ray_lambda, repair_active_rate). The April 4 eval_log doesn't include these. We only know M2 works from the May formal_runs, which use different checkpoints.

---

## 3. Combined Assessment

### Does any EXISTING checkpoint have BOTH M1 and M2 working?

| Checkpoint | M1 Active? | M2 Active? | Satisfaction OK? | Paper-Usable? |
|-----------|-----------|-----------|------------------|---------------|
| A (baseline) | N/A | N/A | ✅ 0.93 | ✅ As baseline only |
| bh_s0 (Mar 23) | ✅ 14.36% | ❓ Unknown | ✅ 0.95 | ⚠️ M2 status unknown |
| B v2 (Apr 4) | ⚠️ Only if eval enables | N/A | ❌ 0.65 | ❌ |
| D (Apr 4) | ✅ 16.57% | ❓ Unknown | ❌ 0.70 | ❌ |
| D_M1M2_Full_200k (May 14) | ❌ 0% (bh_block=0) | ✅ active_bus=33 | ✅ 0.98 (but from log, check D) | ❌ M1 NOT active |
| ImprovedTD3_Full_500k (May) | ❌ 0% | ✅ repair=100% | ⚠️ 0.78 (5-ep only!) | ❌ 5-ep eval + M1 OFF |

**VERDICT: NO existing checkpoint has both M1 and M2 simultaneously working with normal satisfaction.**

The D_M1M2_Full_200k from May 14 has M2 working (active_bus=33/33, repair=25%) but M1 is NOT active (bh_block_rate=0%). The naming "M1M2_Full" is misleading — only M2 was actually active.

---

## 4. Root Cause: The "D" Confusion

There are TWO different "D" experiments in this project:

| Name | Date | M1 | M2 | Sat | Reality |
|------|------|----|----|-----|---------|
| `D_proposed_td3_shield_only` | Apr 4 | ✅ 16.57% | ❓ Unknown | ❌ 0.70 | "Shield only" — likely only M1, NOT full DTMF |
| `D_M1M2_Full_200k` | May 14 | ❌ 0% | ✅ 33/33 | ⚠️ 0.98 (in log) | "M1M2 Full" — actually only M2 |

**Neither is a true "Full DTMF" with both modules active.**

`D_proposed_td3_shield_only` was likely a shield-only experiment (M1 active, M2 off or minimal). The name "shield_only" suggests the author knew this.
`D_M1M2_Full_200k` tried to enable both but M1 didn't activate (bh_deg_cost_per_kwh may have been 0).

---

## 5. What We Actually Need for the Paper

A SINGLE checkpoint where:
- [ ] M1 (DA-BHF) is active → bh_block_rate > 0
- [ ] M2 (TADSP) is active → active_bus_count > 0
- [ ] Satisfaction is normal → sat > 0.85
- [ ] Evaluated with 25 episodes using evaluator_soh.py
- [ ] All metrics captured: deg, volt (under/over), sat, profit, bh_block_rate, ray_lambda, repair_active_rate, CRR

**This checkpoint does not currently exist.** Must be created by training with correct CLI arguments.

---

## 6. CLI Verification Template

Before accepting ANY future run as "Full DTMF", verify:

```bash
# In the training log:
grep "Eval focus" logs/formal_runs/EXP-*.out
# Must show: bh_block_rate > 0 (M1 working)
# Must show: active_bus_count > 0 or constraint_reduction < 1.0 (M2 working)

# In the eval log:
grep "Detailed Results" -A3 eval_*.log
# Must show: satisfaction > 0.85
# Must show: bh_block_rate > 0 (if M1 claimed)
```
