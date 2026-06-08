# FIG X-X: DA-BHF Module Internal Structure — Specification for Nature-Figure

## Figure Contract

```
Core conclusion:  DA-BHF is a rule-based action-space filter. It intercepts high-cost
                   discharges before execution, altering the data distribution the policy
                   experiences — but it does NOT participate in gradient computation.
                   Every blocked discharge is traceable to a specific physical cause.

Figure archetype: schematic-led composite (main pipeline + side annotation of algorithm impact)
Final size:       7.0 x 4.5 inches (full page width)
Backend:          Python (matplotlib + nature-figure rcParams)

Panel map:
  main:    DA-BHF internal pipeline (per-EV evaluation → cost model → gating → a_health)
  right:   Algorithm impact annotation (what TD3 sees / doesn't see)

Evidence hierarchy:
  hero:     internal pipeline (70% area) — shows the computation
  support:  algorithm impact callout (30% area) — shows the consequence for TD3
```

---

## Layout — Left-to-Right Pipeline + Right Annotation Panel

```
┌──────────────────────────────────────────────────────┐
│  Module 1: DA-BHF  —  Degradation-Aware Battery     │
│  Health Filter  (Rule-Based · Per-EV · Interpretable)│
├──────────────────────────────────────────────────────┤
│                                                      │
│  a_raw (from TD3 Actor)                              │
│       │                                              │
│       ▼                                              │
│  ┌─────────────────────────────────────┐   ┌──────────────────────┐
│  │  Per-EV Discharge Evaluation        │   │  ⚠ ALGORITHM IMPACT │
│  │                                     │   │                      │
│  │  For each EV i with a_i < 0:        │   │  Gradient path:      │
│  │                                     │   │  ✗ BROKEN at gate   │
│  │  ┌──────────┐    ┌──────────┐      │   │  ∂G/∂a = 0 (binary) │
│  │  │ SOC Risk │    │ Depart.  │      │   │                      │
│  │  │ Factor   │    │ Urgency  │      │   │  Data distribution:  │
│  │  │ R_soc    │    │ I_dep    │      │   │  ✓ CHANGED           │
│  │  └────┬─────┘    └────┬─────┘      │   │  Blocked discharges  │
│  │       │               │            │   │  never enter replay  │
│  │       └───┬───────────┘            │   │  buffer              │
│  │           ▼                         │   │                      │
│  │  ┌──────────────────┐              │   │  TD3 learns:         │
│  │  │ Degradation Cost │              │   │  Q(s, a_health)      │
│  │  │ C_deg = E·c·(1+  │              │   │  NOT Q(s, a_raw)     │
│  │  │ β_soc·R + β_dep·I)│             │   │                      │
│  │  └────────┬─────────┘              │   │  Effect:              │
│  │           │                         │   │  Policy adapts to    │
│  │           ▼                         │   │  feasible discharge  │
│  │  ┌──────────────────┐              │   │  set without ever    │
│  │  │  Gating Decision  │              │   │  seeing blocked      │
│  │  │  C_deg > Revenue? │              │   │  actions             │
│  │  │  ├─ Yes → Block   │              │   │                      │
│  │  │  └─ No  → Pass    │              │   └──────────────────────┘
│  │  └────────┬─────────┘              │
│  │           ▼                         │
│  │  ┌──────────────────┐              │
│  │  │ a_health = a_raw  │              │
│  │  │ × G(a_raw)        │              │
│  │  └──────────────────┘              │
│  └─────────────────────────────────────┘
│       │
│       ▼
│  a_health (to Module 2 / Environment)
│
│  Bottom tags:
│  ◆ Per-EV Electrochemical Scale  ◆ Interpretable & Auditable
│  ◆ Independently Configurable — adjust β_soc/β_dep without retraining
│
│  Bottom bar (green):
│  ┌─────────────────────────────────────────────────────────────┐
│  │  Key property: Every blocked discharge is traceable to a    │
│  │  specific physical cause (low SOC, high degradation risk,   │
│  │  or departure urgency). No black box. No gradient required. │
│  └─────────────────────────────────────────────────────────────┘
└──────────────────────────────────────────────────────────────────┘
```

---

## Color Specification

Use the UNIFIED PALETTE from FIGURES_SPECIFICATION.md Section 0.2:

| Element | Fill | Border | Text |
|---------|------|--------|------|
| Module background | #D6E4F0 (m1_fill) | #0F4D92 (m1_main), 2pt | — |
| Title bar | #0F4D92 solid | — | #FFFFFF, 8pt bold |
| Sub-boxes (SOC, Departure, Cost, Gate) | #FFFFFF (white) | #0F4D92, 0.8pt | #272727, 6.5pt |
| Arrow: a_raw → module | #374151, 1.2pt solid | — | "a_raw" 7pt bold |
| Arrow: module → a_health | #374151, 1.2pt solid | — | "a_health" 7pt bold |
| Algorithm impact panel | #FEF2F2 (very light red) | #B64342 (red_strong), 1pt | #272727, 6pt |
| Impact panel header "⚠ ALGORITHM IMPACT" | — | — | #B64342, 7pt bold |
| "✗ BROKEN" / "✓ CHANGED" labels | — | — | #B64342 / #2E9E44, 6pt bold |
| Bottom property bar | #DDF3DE | #2E9E44, 1.5pt | #065F46, 6.5pt |

---

## Algorithm Impact Panel (Right Side, ~30% width)

This panel is the KEY DIFFERENTIATOR from a generic module diagram.
It must clearly show TWO things:

### 1. Gradient Path: BROKEN

```
  TD3 Actor ──── a_raw ────┬─── [DA-BHF Gate] ──── a_health ──── Env
       ▲                    │        │
       │                    │        │ ∂G/∂a = 0  (binary gate, not differentiable)
       │                    │        │
       └──── ∂L/∂θ ← Critic ┘        ✗ Gradient flow STOPS here
       
  Visual: A gradient arrow (blue dashed, 1.2pt) from Critic toward Actor.
          It reaches the DA-BHF gate and STOPS (marked with ✗).
          Label: "No gradient through binary gate"
```

### 2. Data Distribution: CHANGED

```
  Without DA-BHF:  replay buffer contains ALL actions
                   → policy experiences deep low-SOC discharges
  
  With DA-BHF:     replay buffer contains ONLY passed actions
                   → policy never sees blocked discharges
                   → policy learns Q(s, a_health) not Q(s, a_raw)
  
  Visual: Two small replay buffer icons side by side.
          Left (without):  full bar, label "all actions"
          Right (with):    bar with a chunk removed (strikethrough pattern), label "filtered"
          Arrow: "Policy adapts to feasible set"
```

---

## Key Design Rules for This Figure

1. The DA-BHF pipeline flows from TOP to BOTTOM (a_raw enters top, a_health exits bottom)
2. Four sub-boxes are arranged in a 2×2 grid, connected by arrows:
   [SOC Risk + Departure] → [Degradation Cost] → [Gating Decision] → [Output]
3. The algorithm impact panel sits to the RIGHT, separated by a dotted vertical line
4. The gradient arrow is BLUE DASHED — same color as the module border but dashed to indicate it's a different kind of flow (gradient vs data)
5. The red ✗ marks where gradient stops — this is the visual punchline
6. The bottom green bar reinforces the interpretability property (unique to M1)

---

## Sub-Box Internal Content

### Sub-box 1 (top-left): SOC Risk Factor
```
  Title: "SOC Risk Factor"  6.5pt bold
  Body:  "R_soc = max(0, (SOC_min - SOC) / SOC_min)"
         "Low SOC → increased aging rate (higher internal resistance)"
         6pt regular
  Small icon: battery with 1-2 segments filled (low SOC visual)
```

### Sub-box 2 (top-right): Departure Urgency
```
  Title: "Departure Urgency"  6.5pt bold
  Body:  "I_dep ∈ {0, 1}"
         "= 1 if T_dep − t ≤ N_dep AND SOC < SOC_des"
         "Protects user satisfaction near departure deadline"
         6pt regular
  Small icon: clock + car leaving
```

### Sub-box 3 (bottom-left): Degradation Cost Model
```
  Title: "Degradation Cost Model"  6.5pt bold
  Body:  "C_deg = E_disch × c_kWh × (1 + β_soc·R_soc + β_dep·I_dep)"
         "E_disch = |a_i| × P_max × η × Δt"
         6pt regular
```

### Sub-box 4 (bottom-right): Gating Decision
```
  Title: "SOC-Aware Gating"  6.5pt bold
  Body:  "G(a_i) = 0 (Block)  if a_i < 0 AND C_deg > Revenue × (1+δ)"
         "G(a_i) = 1 (Pass)   otherwise"
         "a_health = a_raw ⊙ G(a_raw)"
         6pt regular
  Small icon: gate/diverter symbol with Block/Pass paths
```
