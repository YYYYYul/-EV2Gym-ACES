# RESULT_NARRATIVE_PLAN.md — Expected Results, Interpretation, & Boundaries

> **Principle**: Define what each experiment SHOULD answer, what outcomes are acceptable, and how to interpret anomalies. Never fabricate results.

---

## EXP-A: Pure TD3 Baseline

| Attribute | Value |
|-----------|-------|
| **Question** | What is the baseline performance of a vanilla TD3 policy on all 5 metrics? |
| **Expected trend** | Reasonable profit (-2000 to -3000), satisfaction ~0.90-0.95, voltage violations ~100-150 per episode |
| **Acceptable range** | Profit: [-4000, 0], Satisfaction: [0.85, 0.98], Voltage: [50, 300] |
| **Red flag if** | Satisfaction < 0.80 (policy not training), Voltage > 500 (grid unstable), Profit > 0 (overfitting to profit) |
| **Anomaly explanation** | If profit is unexpectedly high → check if reward function changed; if deg is zero → check if deg tracking is working |
| **Claim supported** | "Pure TD3 baseline represents state-of-the-practice RL for V2G without explicit degradation or safety modules" |

---

## EXP-B: M1 Only (DA-BHF)

| Attribute | Value |
|-----------|-------|
| **Question** | Does DA-BHF reduce battery degradation compared to baseline WITHOUT harming other metrics? |
| **Expected trend** | Degradation ↓ 20-40% vs A; bh_block_rate 5-30%; voltage may rise slightly (5-15%) due to reduced discharge support |
| **Acceptable range** | Deg reduction: [10%, 50%]; Satisfaction change: [-5%, 0%]; Voltage change: [0%, +20%] |
| **Red flag if** | Degradation INCREASES with M1 (indicates bug in cost model or gating), Satisfaction drops > 10% (too aggressive blocking), Profit collapses |
| **Anomaly explanation** | If no degradation change → check if bh_enable_shield is actually True, check if bh_deg_cost_per_kwh > 0 |
| **Claim supported** | "DA-BHF independently reduces battery degradation through interpretable per-action gating" |

---

## EXP-C: M2 Only (TADSP)

| Attribute | Value |
|-----------|-------|
| **Question** | Does TADSP maintain voltage at baseline level without affecting other metrics? |
| **Expected trend** | Voltage violations ≈ baseline (±10%); λ ≈ 1.0 most steps; ray_shield_rate ≈ 0-5% (preventive role); no change to degradation |
| **Acceptable range** | Voltage change vs A: [-15%, +10%]; Deg change: [-5%, +5%]; Satisfaction change: [-5%, +5%] |
| **Red flag if** | Voltage violations DROP dramatically (contradicts baseline-preserving narrative — TADSP is not supposed to "improve" voltage), or voltage SPIKES (TADSP broken) |
| **Anomaly explanation** | If voltage drops significantly → check if TADSP is actively modifying actions beyond baseline-preserving; this contradicts the method design |
| **Claim supported** | "TADSP independently maintains baseline-level voltage safety without affecting scheduling quality" |

**CRITICAL NARRATIVE NOTE**: If voltage with M2 is MUCH better than baseline, that's NOT a positive result — it contradicts the claim that TADSP is baseline-preserving. The method narrative requires voltage ≈ baseline, not << baseline.

---

## EXP-D: Full DTMF (M1+M2)

| Attribute | Value |
|-----------|-------|
| **Question** | Does the combined DTMF framework achieve degradation reduction + voltage preservation + maintained satisfaction/profit? |
| **Expected trend** | Degradation ↓ (from M1), Voltage ≈ baseline (from M2), Satisfaction ≈ baseline, Profit ≈ baseline |
| **Acceptable range** | Deg: ↓ 20-40% vs A; Volt: within [-10%, +10%] vs A; Sat: within [-5%, 0%] vs A; Profit: within [-10%, +10%] vs A |
| **Red flag if** | M1+M2 performs WORSE than M1 alone on degradation (interference), or WORSE than M2 alone on voltage (interference) |
| **Anomaly explanation** | If D is worse than B on degradation → indicates M2's power redistribution may counteract M1's gating; investigate interaction |
| **Claim supported** | "DTMF decouples battery and grid protection — each module independently contributes, no mutual interference" |

---

## EXP-TOPK: Top-k Constraint Selection Sweep

| Attribute | Value |
|-----------|-------|
| **Question** | How much constraint reduction is possible before voltage safety degrades? Does runtime decrease linearly with k? |
| **Expected trend** | k=34→15: voltage flat; k=10: slight rise; k=5: noticeable rise; runtime ∝ k (linear) |
| **Acceptable pattern** | k=34: baseline voltage; k=25: ~baseline; k=20: ~baseline; k=15: ~baseline; k=10: voltage +0-10%; k=5: voltage +10-30% |
| **Red flag if** | Voltage IMPROVES with smaller k (contradicts logic — fewer constraints cannot improve safety), Runtime does NOT decrease with smaller k (O(k·n) claim invalid) |
| **Anomaly explanation** | If runtime doesn't decrease → overhead dominates matrix multiply; use larger n to demonstrate scaling |
| **Claim supported** | "Active constraint selection reduces complexity from O(n²) to O(k·n) without compromising safety at moderate CRR (56-71%)" |

---

## Narrative Constraints — DO NOT VIOLATE

### Absolute Rules

| Rule | Rationale |
|------|-----------|
| **Voltage is "maintained" or "preserved" — NOT "significantly reduced"** | TADSP design goal is baseline-preserving. Better-than-baseline voltage contradicts the method narrative. |
| **Degradation is "reduced" — NOT "solved" or "eliminated"** | DA-BHF mitigates, not eliminates, battery degradation. |
| **Satisfaction is "comparable to baseline" — NOT "significantly improved"** | M1's departure protection preserves satisfaction, doesn't boost it. |
| **Profit is "comparable to baseline" — NOT "maximized"** | Profit is a floor constraint, not the optimization target. |
| **CRR range is 56-71% for safe operation — NOT "any k works"** | k=5 shows degradation; be honest about the limit. |
| **No "significantly outperforms" without statistical test** | Report mean±std, relative Δ%, not p-values unless computed. |
| **All violations are under-voltage — report this as a finding** | Don't hide the fact over-voltage=0; it's a characteristic of this network. |

### Result Interpretation Matrix

| If you see... | Interpret as... | NOT as... |
|---------------|-----------------|-----------|
| Voltage(Full DTMF) ≈ Voltage(Baseline) | TADSP successful: baseline-preserving | "No improvement" |
| Voltage(Full DTMF) << Voltage(Baseline) | **Anomaly** — investigate, don't celebrate | "Excellent result" |
| Deg(Full DTMF) << Deg(Baseline) | DA-BHF effective | "Degradation solved" |
| Satisfaction drop > 5% | DA-BHF too aggressive — recalibrate | "Acceptable trade-off" |
| CRR 70% with no voltage change | Constraint sparsity validated | "Any k works" |
| Runtime doesn't decrease with k | Matrix overhead dominates — need larger n | "O(k·n) claim fails" |

### Placeholder Fill Order

When data arrives, fill in this exact order:

```
1. Table 4-2 Row A (baseline)         ← EXP-A data
2. Table 4-3 Rows A, B                ← EXP-A, EXP-B data
3. Table 4-2 Row D                    ← EXP-D data
4. Table 4-3 Rows C, D                ← EXP-C, EXP-D data
5. Table 4-2 Δ row                    ← computed from above
6. Table 4-3 Δ rows                   ← computed from above
7. Table 4-4 (all rows)               ← EXP-TOPK data
8. [DEGRADATION_PLACEHOLDER]%         ← from Table 4-3 Δ_D-A degradation
9. [VOLTAGE_PLACEHOLDER]%             ← from Table 4-3 Δ_D-A voltage
10. [CRR_PLACEHOLDER]%                ← from Table 4-4 optimal k row
```
