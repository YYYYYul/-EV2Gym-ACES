# CH4_STRUCTURE_MAP.md — Chapter 4 Anatomy & Dependency Graph

> Parsed from: `paper/chapter4_experiments.tex` (2026-05-19)

---

## Section Index

| § | Label | Title | Purpose | Primary Output |
|----|-------|-------|---------|---------------|
| 4.1 | `sec:exp_setup` | 实验设置 | Define environment, protocol, metrics, variants | Table 4-1 (exp_config) |
| 4.2 | `sec:exp_overall` | 整体性能对比 | Compare Full DTMF vs Pure TD3 on all 5 metrics | Table 4-2 (overall) |
| 4.3 | `sec:exp_ablation` | 消融实验 | Isolate M1 and M2 contributions via A/B/C/D | Table 4-3 (ablation) |
| 4.4 | `sec:exp_battery` | 电池健康分析 | Deep-dive into DA-BHF degradation suppression | FIG 4-1 (degradation_analysis) |
| 4.5 | `sec:exp_grid` | 电网安全与电压分析 | TADSP baseline-preserving voltage effect | FIG 4-2 (voltage_analysis) |
| 4.6 | `sec:exp_constraint` | 主动约束筛选 | Top-k sweep & scalability evidence | Table 4-4 (topk_sweep) + FIG 4-3 (topk_tradeoff) |
| 4.7 | `sec:exp_convergence` | 训练收敛性 | Training stability across A/B/C/D | FIG 4-4 (convergence) |
| 4.8 | `sec:exp_discussion` | 讨论与局限性 | Limitations, caveats, future work | (no new data) |

---

## Detailed Section Map

### 4.1 Experimental Setup

| Attribute | Value |
|-----------|-------|
| **Purpose** | Define the fixed experimental framework that all subsequent results depend on |
| **Required Inputs** | Environment config (v2g_grid_150_300.yaml), replay files (25), baseline TD3 checkpoint |
| **Required Outputs** | Table 4-1 (exp_config hyperparameter summary) |
| **Dependency** | None (foundation) |
| **Priority** | P0 — all other sections depend on this |

**Claims made in this section**:
1. 34-bus, 150 ports, ≤300 EVs, Laurent solver, 15-min steps, 300-step episodes
2. 25-episode evaluation protocol with mean±std
3. A/B/C/D four-variant ablation design
4. Primary + auxiliary metric definitions

---

### 4.2 Overall Performance Comparison

| Attribute | Value |
|-----------|-------|
| **Purpose** | Answer: Does Full DTMF improve over Pure TD3 across all dimensions? |
| **Required Inputs** | Full DTMF (D) evaluation results (25 eps), Pure TD3 (A) evaluation results (25 eps) |
| **Required Outputs** | Table 4-2 (5 metrics × 2 methods + Δ%) |
| **Dependency** | 4.1 (protocol), results from A + D |
| **Priority** | P0 — core headline result |

**Claims**:
1. DTMF reduces degradation without harming satisfaction/profit
2. Voltage stays at baseline level (baseline-preserving design)
3. TADSP prevents voltage degradation caused by M1 discharge suppression

---

### 4.3 Ablation Study

| Attribute | Value |
|-----------|-------|
| **Purpose** | Quantify independent contribution of M1 and M2 |
| **Required Inputs** | A, B, C, D evaluation results (all 4 variants × 25 eps) |
| **Required Outputs** | Table 4-3 (6 metrics × 4 variants + 3 Δ rows) |
| **Dependency** | 4.1, 4.2 |
| **Priority** | P0 — core evidence for decoupling claim |

**Claims**:
1. Δ_B-A: M1 alone reduces degradation (bh_block_rate shows filtering intensity)
2. Δ_C-A: M2 alone maintains voltage near baseline (ray_shield_rate ≈ 0, λ ≈ 1.0)
3. Δ_D-A: Full DTMF achieves best trade-off; no mutual interference

---

### 4.4 Battery Health Analysis

| Attribute | Value |
|-----------|-------|
| **Purpose** | Deep-dive into WHY DA-BHF works — SOC distribution shift |
| **Required Inputs** | A and D (or at minimum A vs B) evaluation with per-step SOC data |
| **Required Outputs** | FIG 4-1: (a) degradation bar chart, (b) SOC-range discharge histogram |
| **Dependency** | 4.3 (ablation) |
| **Priority** | P1 — strengthens narrative, but core claim already in 4.3 |

**Claims**:
1. Degradation reduction is from blocking low-SOC deep discharges
2. High-SOC voltage-support discharges are preserved
3. Every blocked discharge is traceable to physical cause

---

### 4.5 Grid Safety & Voltage Analysis

| Attribute | Value |
|-----------|-------|
| **Purpose** | Deep-dive into TADSP mechanism — under/over voltage split, λ statistics |
| **Required Inputs** | A, C, D evaluation with per-bus voltage time series |
| **Required Outputs** | FIG 4-2: (a) voltage violation bar, (b) under/over stacked bar, (c) Vmin boxplot |
| **Dependency** | 4.3 (ablation) |
| **Priority** | P1 — strengthens narrative |

**Claims**:
1. All violations are under-voltage (over-voltage = 0)
2. UV comes from EV charging concentration + M1 discharge suppression
3. TADSP compensates via UV Rescue + power redistribution
4. λ = 1.0 most of the time (baseline policy is already grid-friendly)

---

### 4.6 Active Constraint Selection & Scalability

| Attribute | Value |
|-----------|-------|
| **Purpose** | Validate the core method contribution: topology-aware active constraint selection |
| **Required Inputs** | Full DTMF (D) evaluated at k ∈ {5, 10, 15, 20, 25, 34} |
| **Required Outputs** | Table 4-4 (k sweep: 6 rows × 6 columns) + FIG 4-3 (trade-off: CRR vs volt, CRR vs runtime) |
| **Dependency** | 4.3 (abl), 3.4.3 (method) |
| **Priority** | P0 — core method innovation claim; paper's key differentiator |

**Claims**:
1. Voltage safety maintained at k ≥ 10 (CRR up to 70%)
2. Runtime decreases linearly with k (validates O(k·n) vs O(n²))
3. Optimal interval: k ∈ [10, 15], CRR ≈ 56-71%
4. k=5 (CRR > 85%) is the practical lower bound

---

### 4.7 Training Convergence

| Attribute | Value |
|-----------|-------|
| **Purpose** | Show training stability and long-term behavior |
| **Required Inputs** | Training logs from A/B/C/D runs (reward curves, deg curves, volt curves) |
| **Required Outputs** | FIG 4-4: (a) reward convergence, (b) degradation over steps, (c) voltage over steps |
| **Dependency** | 4.3 (ablation) |
| **Priority** | P1 — supports stability claim |

**Claims**:
1. All variants converge stably
2. M1 variants (B, D) have consistently lower degradation throughout training
3. No catastrophic forgetting or divergence in long training (>500k steps)

---

### 4.8 Discussion & Limitations

| Attribute | Value |
|-----------|-------|
| **Purpose** | Honest discussion of limitations and caveats |
| **Required Inputs** | None (interpretation only) |
| **Required Outputs** | None (text only) |
| **Dependency** | All above |
| **Priority** | P2 |

---

## Dependency Graph

```
4.1 (Setup)
  │
  ├──► 4.2 (Overall: A vs D) ────► 4.8 (Discussion)
  │
  ├──► 4.3 (Ablation: A/B/C/D) ──► 4.4 (Battery deep-dive)
  │                           ──► 4.5 (Grid deep-dive)
  │                           ──► 4.6 (Top-k sweep) ──► 4.8
  │                           ──► 4.7 (Convergence)
  │
  └──► Paper Claim: "DTMF decouples degradation from safety"
```

## Table & Figure Summary

| ID | Type | Section | Rows/Subplots | Data Source | Status |
|----|------|---------|---------------|-------------|--------|
| Table 4-1 | Table | 4.1 | Hyperparameter config | Code/config files | ✅ Ready (from code) |
| Table 4-2 | Table | 4.2 | 2 methods × 5 metrics + Δ | A + D eval results | ⚠️ [DATA] |
| Table 4-3 | Table | 4.3 | 4 variants × 6 metrics + 3 Δ | A/B/C/D eval results | ⚠️ [DATA] |
| Table 4-4 | Table | 4.6 | 6 k-values × 6 metrics | Top-k sweep results | ❌ [DATA] |
| FIG 4-1 | Figure | 4.4 | (a) degradation bar, (b) SOC histogram | A/B/D eval | ⚠️ Placeholder |
| FIG 4-2 | Figure | 4.5 | (a) volt bar, (b) under/over, (c) Vmin box | A/C/D eval | ⚠️ Placeholder |
| FIG 4-3 | Figure | 4.6 | (a) CRR vs volt, (b) CRR vs runtime | Top-k sweep | ❌ Placeholder |
| FIG 4-4 | Figure | 4.7 | (a) reward, (b) deg, (c) volt curves | Training logs A/B/C/D | ⚠️ Placeholder |
