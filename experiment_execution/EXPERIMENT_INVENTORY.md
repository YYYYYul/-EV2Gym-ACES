# EXPERIMENT_INVENTORY.md — Complete Experiment List for Chapter 4

> All experiments use: 25-episode eval protocol, `v2g_grid_150_300.yaml`, 34-bus network

---

## P0 — Must Complete (blocks paper)

| EXP-ID | Name | § | Purpose | Config | Output | Status |
|--------|------|-----|---------|--------|--------|--------|
| **EXP-A** | Pure TD3 Baseline (seed 0) | 4.2, 4.3 | Frozen baseline for all comparisons | A: M1=OFF, M2=OFF, seed=0 | Table 4-2 (row 1), Table 4-3 (row 1), all Δ rows | ⚠️ **PARTIAL** — eval exists (2026_04_03_983938), but needs 25-ep mean±std computed and recorded |
| **EXP-B** | M1 Only — DA-BHF (seed 0) | 4.3 | Isolate M1 degradation contribution | B: M1=ON, M2=OFF, seed=0 | Table 4-3 (row 2), Δ_B-A | ⚠️ **PARTIAL** — eval exists (2026_04_04_523444_bh_B), but needs metrics extraction |
| **EXP-C** | M2 Only — TADSP (seed 0) | 4.3 | Isolate M2 voltage contribution | C: M1=OFF, M2=ON, k=34, seed=0 | Table 4-3 (row 3), Δ_C-A | ❌ **MISSING** — no dedicated C eval found |
| **EXP-D** | Full DTMF (seed 0) | 4.2, 4.3 | Complete method | D: M1=ON, M2=ON, k=34, seed=0 | Table 4-2 (row 2), Table 4-3 (row 4), Δ_D-A | ⚠️ **PARTIAL** — checkpoint exists (D_proposed_td3_shield_only-585498), eval needs verification |
| **EXP-TOPK** | Top-k Constraint Selection Sweep | 4.6 | Validate active constraint selection; O(k·n) evidence | D config, sweep k ∈ {5,10,15,20,25,34} | Table 4-4 (all rows), FIG 4-3 | ❌ **MISSING** — no top-k sweep data found |

---

## P1 — Strengthens Paper (recommended, not blocking)

| EXP-ID | Name | § | Purpose | Config | Output | Status |
|--------|------|-----|---------|--------|--------|--------|
| **EXP-SEED1** | Multi-seed: A/B/C/D (seed 1) | 4.8 | Statistical robustness | A/B/C/D, seed=1 | Mean±std across seeds in discussion | ❌ **MISSING** |
| **EXP-SEED42** | Multi-seed: A/B/C/D (seed 42) | 4.8 | Statistical robustness | A/B/C/D, seed=42 | Mean±std across seeds in discussion | ❌ **MISSING** |
| **EXP-CONV** | Training convergence curves | 4.7 | All 4 variants training logs | A/B/C/D, full training | FIG 4-4 (reward/deg/volt curves) | ⚠️ **PARTIAL** — some training logs exist (B_M1Only_200k, D_M1M2_Full_200k) but not full-length |
| **EXP-BATT** | Battery health deep analysis | 4.4 | SOC distribution shift, per-EV degradation | A vs B vs D eval with per-EV SOC tracking | FIG 4-1 (a+b) | ⚠️ **PARTIAL** — eval data exists, plots not generated |
| **EXP-GRID** | Grid safety deep analysis | 4.5 | Under/over voltage split, per-bus diagnostics | A vs C vs D eval with per-bus voltage | FIG 4-2 (a+b+c) | ⚠️ **PARTIAL** — eval data exists, plots not generated |
| **EXP-RUNTIME** | Runtime measurement | 4.6 | Per-step inference time for different k | D config, sweep k, measure time per step | Table 4-4 (runtime column) | ❌ **MISSING** |

---

## P2 — Enhancement (future work / nice to have)

| EXP-ID | Name | § | Purpose | Config | Output | Status |
|--------|------|-----|---------|--------|--------|--------|
| **EXP-123** | IEEE 123-bus generalization | 4.8 | Validate scalability to larger networks | D config on 123-bus topology | Qualitative discussion in 4.8 | ❌ **MISSING** |
| **EXP-SCENARIO** | Cross-scenario robustness | 4.8 | Different EV penetration, PV penetration | Variant configs | Qualitative discussion | ❌ **MISSING** |
| **EXP-ADAPTIVE** | Adaptive k selection | 4.8 | Dynamic k based on real-time voltage | Future work mention only | Qualitative | ❌ **MISSING** |

---

## Experiment Dependency Graph

```
EXP-A (baseline) ──┬── EXP-B (M1 Only) ──┬── EXP-D (Full DTMF) ──┬── EXP-TOPK (k sweep)
                    │                      │                        │
                    └── EXP-C (M2 Only) ──┘                        ├── EXP-RUNTIME
                    │                                               │
                    └── EXP-SEED1/42 ──────────────────────────────┤
                                                                    │
                    EXP-CONV ← all 4 variants training logs         │
                    EXP-BATT ← A/B/D eval analysis                  │
                    EXP-GRID ← A/C/D eval analysis                  │
```

---

## Status Summary

| Status | Count | IDs |
|--------|-------|-----|
| ✅ Complete | 0 | — |
| ⚠️ Partial | 6 | EXP-A, EXP-B, EXP-D, EXP-CONV, EXP-BATT, EXP-GRID |
| ❌ Missing | 8 | EXP-C, EXP-TOPK, EXP-SEED1, EXP-SEED42, EXP-RUNTIME, EXP-123, EXP-SCENARIO, EXP-ADAPTIVE |

**Bottom line**: 0 experiments are fully complete. 6 have partial data. 8 are missing entirely. The P0 gap is EXP-C (M2 Only eval) and EXP-TOPK (top-k sweep). EXP-A, B, D have existing eval data that needs extraction and documentation.
