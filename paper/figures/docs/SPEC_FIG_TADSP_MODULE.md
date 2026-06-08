# FIG X-X: TADSP Module Internal Structure — Specification for Nature-Figure

## Figure Contract

```
Core conclusion:  TADSP is a differentiable safety projection embedded in BOTH the
                   critic target computation AND the actor gradient path of TD3.
                   It converts infeasible actions into safe ones via K-matrix prediction,
                   Ray-CBF scaling, and topology-aware top-k acceleration — with all
                   operations fully differentiable, requiring no external solver.

Figure archetype: schematic-led composite (main pipeline + dual algorithm impact panels)
Final size:       7.0 x 5.2 inches (full page width)
Backend:          Python (matplotlib + nature-figure rcParams)

Panel map:
  main:      TADSP internal pipeline (K → Ray-CBF λ → Top-k → a_proj)
  bottom-L:  Algorithm impact — Critic target modification
  bottom-R:  Algorithm impact — Actor gradient modification

Evidence hierarchy:
  hero:      internal pipeline (55% area) — 4-stage computation
  support:   algorithm impact panels (35% area) — two TD3 modifications
```

---

## Layout — Pipeline + Two Algorithm Impact Panels

```
┌─────────────────────────────────────────────────────────────────────┐
│  Module 2: TADSP — Topology-Aware Differentiable Safety Projection │
│  (Differentiable · Per-Bus · Baseline-Preserving)                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  a_health (from DA-BHF)                                             │
│       │                                                             │
│       ▼                                                             │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────┐    ┌───────┐ │
│  │ Stage 1  │    │  Stage 2     │    │  Stage 3     │    │Stage 4│ │
│  │ K-Matrix │───→│  Ray-CBF     │───→│  Top-k       │───→│a_proj │ │
│  │ v̂=v0+K·P │    │  λ=min{r_b}  │    │  score → act │    │       │ │
│  └──────────┘    └──────────────┘    └──────────────┘    └───┬───┘ │
│       │               │                    │                  │     │
│       │          λ < 1: scale             │                  │     │
│       │          λ = 1: pass              │  O(n²)→O(kn)     │     │
│       │                                   │                  │     │
│       └───────────────┴────────────────────┴──────────────────┘     │
│                                │                                     │
│                                ▼                                     │
│                          a_proj = τλ · a_health                      │
│                                │                                     │
│  ┌─────────────────────────────┼─────────────────────────────────┐  │
│  │                         a_safe (to Environment)                │  │
│  └───────────────────────────────────────────────────────────────┘  │
│                                                                     │
│  ◆ Per-Bus Power-Flow Scale  ◆ Fully Differentiable                │
│  ◆ Baseline-Preserving  ◆ No External Solver                        │
│                                                                     │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌───────────────────────────────┐  ┌─────────────────────────────┐ │
│  │  IMPACT 1: CRITIC TARGET      │  │  IMPACT 2: ACTOR GRADIENT    │ │
│  │                               │  │                              │ │
│  │  Standard TD3:                │  │  Standard TD3:               │ │
│  │  y = r + γ·Q'(s', a' + noise)│  │  ∇J = ∇Q(s, μ(s)) · ∇μ(s)   │ │
│  │                               │  │                              │ │
│  │  SE-TD3 (ours):               │  │  SE-TD3 (ours):              │ │
│  │  y = r + γ·Q'(s',             │  │  raw = μ(s)                  │ │
│  │       layer(s', a'+noise))    │  │  safe = layer(s, raw)        │ │
│  │                               │  │  ∇J = ∇Q(s, safe) · ∇safe   │ │
│  │                               │  │        · ∇raw · ∇μ(s)        │ │
│  │  Effect:                       │  │                              │ │
│  │  Critic learns Q of SAFE      │  │  Effect:                      │ │
│  │  actions only — no value      │  │  Gradient propagates THROUGH  │ │
│  │  overestimation on actions    │  │  safety layer. Actor learns   │ │
│  │  that won't actually execute   │  │  which directions are safe.   │ │
│  │                               │  │                              │ │
│  │  + λ penalty: L += β·(1-λ)    │  │  All ops differentiable:      │ │
│  │    when λ<1                    │  │  clip, divide, min, sort     │ │
│  └───────────────────────────────┘  └─────────────────────────────┘ │
│                                                                     │
│  Bottom bar (green):                                                │
│  ┌────────────────────────────────────────────────────────────────┐ │
│  │  Key property: Safety layer is in the training computation     │ │
│  │  graph — not post-hoc correction. Gradient flows end-to-end    │ │
│  │  from critic → safety layer → actor. No external solver.       │ │
│  └────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Color Specification

| Element | Fill | Border | Text |
|---------|------|--------|------|
| Module background | #F6CFCB (m2_fill) | #B64342 (m2_main), 2pt | — |
| Title bar | #B64342 solid | — | #FFFFFF, 8pt bold |
| Stage sub-boxes (K, Ray-CBF, Top-k, Output) | #FFFFFF | #B64342, 0.8pt | #272727, 6.5pt |
| Data-flow arrows (a_health → stages → a_proj) | #374151, 1.2pt solid | — | — |
| Gradient arrows | #0F4D92, 1.2pt DASHED (5pt/3pt) | — | — |
| Impact panels | #FEF2F2 (light red) | #B64342, 1pt | #272727, 6pt |
| λ < 1 indicator | — | — | #B64342, 6pt bold |
| λ = 1 indicator | — | — | #2E9E44, 6pt bold |
| Innovation highlight (Top-k) | #DDF3DE | #2E9E44, 1.2pt | #065F46, 6pt bold |
| Stage label "O(n²)→O(kn)" | — | — | #2E9E44, 6pt bold |
| Bottom property bar | #DDF3DE | #2E9E44, 1.5pt | #065F46, 6.5pt |

---

## Stage Sub-Box Internal Content

### Stage 1: K-Matrix Linear Voltage Prediction
```
  Title: "K-Matrix Prediction"  6.5pt bold, #B64342
  Body:  "v̂ = v0 + K · P(a)"
         "One matrix multiply replaces iterative power flow"
         6pt
  Visual: Mini 4x4 matrix grid (diagonal-dominant fill pattern) × thin vector
```

### Stage 2: Ray-CBF Safety Ratio
```
  Title: "Ray-CBF Safety Projection"  6.5pt bold, #B64342
  Body:  "r_b^u = (V_max − v̂_b) / Δv_b     (upper bound)"
         "r_b^l = (v̂_b − V_min) / (−Δv_b)   (lower bound)"
         "λ = min{1, r_1^u, r_1^l, ..., r_n^u, r_n^l}"
         6pt
  Visual: Horizontal bar for each bus showing safety ratio, shortest one circled as λ
```

### Stage 3: Top-k Active Constraint Selection
```
  Title: "Top-k Constraint Selection"  6.5pt bold, #2E9E44
  Body:  "score_b = |V_b − V_bound| + α × Σ_j |K_bj|"
         "B_act = Top-k score_b   →   O(n²) → O(kn)"
         6pt
  Visual: 7 circles (buses), 2 highlighted green. Sort arrow. Keep top-k.
  Green innovation badge: ★ in corner
```

### Stage 4: Safety Projection Output
```
  Title: "Output"  6.5pt bold, #B64342
  Body:  "a_proj = τ · λ · a_health"
         "τ ∈ (0,1] provides additional safety margin"
         6pt
```

---

## Algorithm Impact Panel 1 — CRITIC TARGET (Bottom-Left, ~48% width)

This panel shows HOW TADSP changes the TD3 critic update.
The visual must make clear: without TADSP, critic sees unsafe actions; with TADSP, critic only sees safe actions.

```
  Layout: Two-column comparison

  Left column (greyed out, ✗):
    "Standard TD3"
    y = r + γ · Q'(s', a' + noise)
                     ↑
                 [raw action, may be unsafe]
    Small red ✗: "Critic may value infeasible actions"

  Right column (highlighted, ✓):
    "SE-TD3 (ours)"
    y = r + γ · Q'(s', layer(s', a'+noise))
                          ↑
                    [always safe]
    Small green ✓: "Critic only values feasible actions"

  Below both: a shared Q-value comparison sketch —
    Two horizontal bars labeled "Q(s, unsafe_a)" and "Q(s, safe_a)"
    The "unsafe" bar is artificially tall with a red warning stripe
    The "safe" bar is accurate — what would actually be executed
    Arrow: "Overestimation eliminated"
```

### Key visual element — the "safety layer as gatekeeper":
```
  a'+noise ──→ ┌──────────────┐ ──→ safe_a'
               │ safety_layer │
               │   = τλ × a   │
               └──────────────┘
  Show the arrow entering "wide" (full action vector) and exiting 
  "narrower" (scaled by λ). This is the geometric intuition for 
  "critic target computed with safe actions only."
```

---

## Algorithm Impact Panel 2 — ACTOR GRADIENT (Bottom-Right, ~48% width)

This panel shows HOW TADSP changes the actor update.
The visual must make clear: gradient flows THROUGH the safety layer, not around it.

```
  Layout: Gradient chain diagram

  ┌─────────┐     ┌──────────────┐     ┌─────────┐
  │  Critic  │────→│ Safety Layer │────→│  Actor  │
  │  ∂Q/∂a   │     │  ∂safe/∂raw  │     │  ∂μ/∂θ  │
  │          │     │     = τλ     │     │         │
  └─────────┘     └──────────────┘     └─────────┘
       ↑                                   │
       │                                   │
       └───────── ∂L/∂θ ←─────────────────┘
       
  End-to-end gradient: ∂L/∂θ = (∂Q/∂safe) × (τλ) × (∂μ/∂θ)
                              └─critic──┘  └safety┘  └─actor──┘

  When λ < 1:
    → τλ < 1 → gradient is SCALED DOWN
    → + β·(1-λ) penalty term added to loss
    → Actor is pushed AWAY from unsafe action directions
    → Over training, actor learns to propose inherently safe actions

  Small note box:
  "All operations in safety_layer are element-wise:
   clip, divide, min, sort → fully differentiable
   No external solver (cf. OSQP, CVXPY) → gradient can flow"
```

### Key visual element — the "gradient bottleneck":
```
  Show a thick blue gradient arrow entering a funnel (labeled "safety_layer")
  and emerging narrower on the other side.
  
  Label on entry side: "raw action gradient (may include unsafe directions)"
  Label on exit side:  "safe action gradient (unsafe components filtered)"
  
  This is the core geometric intuition — the safety layer acts as an 
  information bottleneck that removes gradient components pointing toward 
  constraint-violating actions.
```

---

## Key Design Rules for This Figure

1. Stages 1-4 flow LEFT to RIGHT in a pipeline (horizontal arrangement)
2. Each stage is a distinct rounded box with internal content
3. The two algorithm impact panels sit BELOW the pipeline, side-by-side
4. Gradient arrows are BLUE DASHED — distinct from data-flow arrows (grey solid)
5. The safety_layer must appear in BOTH impact panels (Critic AND Actor) to show it's embedded in TWO places
6. The green innovation badge (★) only appears on Stage 3 (Top-k)
7. The bottom green bar summarizes the key property: "in the computation graph"

---

## Common Rules (inherited from FIGURES_SPECIFICATION.md)

- All rcParams from Section 0.1 of FIGURES_SPECIFICATION.md
- All PALETTE colors from Section 0.2
- Export: SVG (primary) + PDF + PNG (400 DPI)
- No shadows, gradients, 3D effects, or grid lines
- Only left+bottom spines on any quantitative axes
- Box corners: 4px radius (FancyBboxPatch round,pad=4)
- Sans-serif font throughout, 6-9pt
