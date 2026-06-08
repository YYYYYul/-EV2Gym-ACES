# Chapter 3 Figures — Complete Specification for Nature-Figure Drawing

> Use this document as input to any AI drawing assistant equipped with the `nature-figure` skill.
> All four figures share a unified style, palette, and export pipeline.

---

## Section 0: Global Drawing Rules (Apply to ALL Figures)

### 0.1 Mandatory rcParams

```python
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",      # editable text in SVG — MANDATORY
    "pdf.fonttype": 42,          # editable TrueType text in PDF — MANDATORY
    "font.size": 7,
    "axes.spines.right": False,  # ALWAYS off
    "axes.spines.top": False,    # ALWAYS off
    "axes.linewidth": 0.8,
    "legend.frameon": False,     # frameless legends
})
```

### 0.2 Color Palette

```python
PALETTE = {
    # Module 1 — DA-BHF (battery side, blue family)
    "m1_main":      "#0F4D92",   # deep blue — borders, title bars, text
    "m1_fill":      "#D6E4F0",   # pale blue — module background fill
    "m1_sub":       "#E8F0F8",   # lighter blue — sub-box fill

    # Module 2 — TADSP (grid side, warm/red family)
    "m2_main":      "#B64342",   # deep red — borders, title bars, text
    "m2_fill":      "#F6CFCB",   # pale red — module background fill
    "m2_sub":       "#FDE8E8",   # lighter red — sub-box fill

    # Innovation highlight
    "innov_main":   "#2E9E44",   # green — innovation borders
    "innov_fill":   "#DDF3DE",   # pale green — innovation background

    # Actor / Environment (neutral)
    "actor_fill":   "#F3F4F6",
    "actor_edge":   "#767676",
    "env_fill":     "#FFF7ED",
    "env_edge":     "#D4A853",

    # Text and annotations
    "text_dark":    "#272727",
    "text_grey":    "#767676",
    "text_lgt":     "#CFCECE",

    # Arrows
    "arrow":        "#374151",
    "arrow_fb":     "#9CA3AF",   # feedback/dashed arrows
}
```

### 0.3 Typography Rules

- All text: sans-serif (Arial / Helvetica / DejaVu Sans fallback)
- Module titles: 8–9pt bold
- Body text: 6.5–7pt regular
- Formula text: 6–7pt regular or italic
- Annotations: 5–6pt regular
- Arrow labels (a_raw, a_health, a_safe): 7pt bold
- Panel labels (a, b, c): 8–9pt bold lowercase, top-left corner
- NEVER use `text.usetex = True` unless LaTeX is confirmed installed

### 0.4 Shape & Line Rules

- ALL boxes: `FancyBboxPatch` with `boxstyle="round,pad=4"` (4px corner radius)
- Data-flow arrows: solid, 1.2–1.5pt, charcoal (#374151), standard arrowhead
- Feedback/gradient arrows: dashed (6pt dash, 3pt gap), 0.8–1.0pt, grey (#9CA3AF)
- Module borders: 2.0pt solid
- Sub-box borders: 0.8–1.0pt solid
- Region dividers (in curves): 0.5pt dotted, grey (#CFCECE)
- NO shadows, NO gradients, NO 3D effects, NO decorative ornaments

### 0.5 Export Rules (MANDATORY — run after EVERY figure)

```python
def save_pub(fig, filename):
    fig.savefig(f"{filename}.svg", bbox_inches="tight")    # PRIMARY — editable vector
    fig.savefig(f"{filename}.pdf", bbox_inches="tight")    # for LaTeX embedding
    fig.savefig(f"{filename}.png", dpi=400, bbox_inches="tight")  # preview
    plt.close(fig)
```

### 0.6 What NEVER To Do

- Never use `svg.fonttype = 'path'` (destroys text editability)
- Never use `grid()` on any axis
- Never use shadows (`plt.rcParams['patch.shadow'] = False` is default — keep it)
- Never use 3D bar effects or gradient fills
- Never use more than 4 distinct hue families in one figure
- Never put a frame/box around legends
- Never leave top or right spines visible on quantitative axes
- Never use `set_xticks([])` on schematic diagrams (only on quantitative bar/line plots)
- Never use font size above 11pt for journal-final figures (reserve 15+ for slides only)

---

## Figure Contracts (One Per Figure)

### Figure Contract Template

```
Core conclusion:  [one sentence — what the figure must prove]
Figure archetype: [schematic-led composite | quantitative grid | asymmetric mixed-modality]
Target journal:   IEEE Transactions on Smart Grid
Backend:          Python (matplotlib)
Final size:       [width x height in inches]
Panel map:
  a: [purpose]
  b: [purpose]
  c: [purpose]
Evidence hierarchy:
  hero:     [which panel carries the main claim]
  support:  [validation / context panels]
Statistics:      [what n, error bars, tests are shown]
Source data:     [where data comes from]
Reviewer risk:   [what a skeptical reviewer would challenge]
```

---

## FIG 3-1: DTMF Architecture — Hero Schematic

```
Core conclusion:  DTMF decouples battery-side degradation gating (DA-BHF, blue)
                   from grid-side safety projection (TADSP, red/orange) through
                   two sequential, independently configurable modules with no
                   shared parameters or gradients. Topology-aware active constraint
                   selection reduces safety verification from O(n^2) to O(kn).

Figure archetype: schematic-led composite
Final size:       7.0 x 5.8 inches (full page width)
Panel map:        single panel — vertical flow schematic

Evidence hierarchy:
  hero:     complete architecture pipeline (100% of figure area)

Statistics:      none (pure schematic)
Source data:     none (design from method description)
Reviewer risk:   "Is this really decoupled or just two blocks drawn separately?"
                 → Right-side annotation "No shared parameters / No shared gradients"
```

### Layout Specification (top-to-bottom sandwich)

```
┌─ State Input ─────────────────────────────────────────────┐
│  "State s_t"   SOC · Price · Voltage · EV Status · Load   │  grey fill (#F3F4F6)
└───────────────────────────────────────────────────────────┘
                          ↓ arrow
┌─ TD3 Actor ───────────────────────────────────────────────┐
│  "TD3 Actor"  μ_φ: S → A                                 │  white fill, grey border
│  [522] → [128] → [128] → [150]  (SiLU + LayerNorm)       │  3 small connected rectangles
└───────────────────────────────────────────────────────────┘
              ↙ a_raw (curved arrow to left)
┌─ Module 1: DA-BHF ────────────────────────────────────────┐  blue border (#0F4D92) 2pt
│ ████████████████████████████████████████████████████████ │  solid blue title bar
│ █ "Module 1: DA-BHF — Degradation-Aware Battery Health  │  white text 8pt bold
│ ████████████████████████████████████████████████████████ │
│                                                           │  pale blue fill (#D6E4F0)
│  ┌─ Degradation Cost Model ─┐  ┌─ SOC-Aware Gating ───┐  │  white sub-boxes
│  │ C_deg = E · c_kWh · M    │  │ C_deg > Revenue?      │  │  thin blue border
│  │ M = 1 + β_soc·R + β_dep·I│  │  → Block discharge    │  │
│  │ R = max(0, (SOC_min-SOC) │  │  → Else pass          │  │
│  │          / SOC_min)       │  │ + Departure guard     │  │
│  └──────────────────────────┘  └───────────────────────┘  │
│                                                           │
│  ◆ Per-EV Electrochemical Scale  ·  Interpretable        │  bottom tag, 6pt
└───────────────────────────────────────────────────────────┘
              ↘ a_health (arrow to right)
┌─ Module 2: TADSP ─────────────────────────────────────────┐  red border (#B64342) 2pt
│ ████████████████████████████████████████████████████████ │  solid red title bar
│ █ "Module 2: TADSP — Topology-Aware Diff. Safety Proj."  │  white text 8pt bold
│ ████████████████████████████████████████████████████████ │
│                                                           │  pale red fill (#F6CFCB)
│  ┌─ K-Matrix + Ray-CBF ─────┐  ┌─ ★ Top-k Selection ──┐ │  white sub-boxes
│  │ v_hat = v0 + K·P(a)      │  │ score = |V-Vb|        │  │  thin red border
│  │ λ = min(1, {r_u}, {r_l})  │  │   + α·Σ|K_bj|         │  │  ★ in green (#2E9E44)
│  │ a_proj = τλ · a_health   │  │ Top-k → Active Set    │  │
│  │                           │  │ O(n²) → O(kn)         │  │
│  └───────────────────────────┘  └───────────────────────┘  │
│  ┌─ UV Rescue ──────────────────────────────────────────┐ │  amber sub-box
│  │ ↓ charging + allow moderate discharge on V<V_min     │ │
│  └──────────────────────────────────────────────────────┘ │
│                                                           │
│  ◆ Per-Bus Power-Flow Scale  ·  Baseline-Preserving      │  bottom tag, 6pt
└───────────────────────────────────────────────────────────┘
              ↘ a_safe (arrow to right)
┌─ V2G Environment ─────────────────────────────────────────┐  warm fill (#FFF7ED)
│  "V2G Environment"   Reward r_t  ·  Next state           │  amber border (#D4A853)
│  Battery degradation  ·  Voltage violation               │
│  User satisfaction  ·  System profit                     │
└───────────────────────────────────────────────────────────┘
         ↑ dashed feedback arrow (grey, 0.8pt)

Right-side annotation (between M1/M2 and Environment):
  │  Decoupled
  │  No shared parameters
  │  No shared gradients
  (thin grey dashed vertical line, italic grey text, 6pt)

Bottom green callout bar (full-width):
  ┌─ Key Methodological Contribution ────────────────────────┐  green (#DDF3DE fill, #2E9E44 border)
  │  Topology-aware active constraint selection → O(n²)→O(kn)│
  │  CRR = 1 − k/n   ·   Only top-k buses monitored per step│
  └──────────────────────────────────────────────────────────┘
```

### Key Visual Details

- Module 1 and Module 2 MUST use DIFFERENT colors (blue vs red/orange) to signal decoupling
- The "a_raw → a_health → a_safe" arrow labels must be bold and clearly visible
- Title bars must be solid-color strips spanning the full module width
- Sub-boxes inside modules must be white with thin colored borders
- The green innovation callout at bottom must span ~60% of figure width
- The "Decoupled" annotation on the right must be subtle (grey, italic, small)

---

## FIG 3-2: Degradation Cost Multiplier vs SOC Curve

```
Core conclusion:  DA-BHF produces a nonlinear degradation cost surge in low-SOC
                   regimes (Region I), creating three distinct protection zones
                   that physically justify the per-action gating mechanism.

Figure archetype: single quantitative function plot
Final size:       3.5 x 2.6 inches (single column width)
Panel map:        single panel

Evidence hierarchy:
  hero:     degradation multiplier curve with 3-zone annotation

Statistics:      none (deterministic function from Eq. 1-2)
Source data:     computed from: SOC_min=0.15, SOC_soft=0.30, β_soc=2.0, β_dep=1.0
Reviewer risk:   "Are these parameter values arbitrary?"
                 → They come from Table 4-1 and are labeled on the plot
```

### Layout Specification

```
Y-axis: "Degradation Cost Multiplier" (7pt, rotated)
    ↑
3.5 ┤          ╱
    │         ╱   - - - -  (I_dep = 1, orange dashed, 1.2pt)
3.0 ┤        ╱
    │       ╱
2.5 ┤      ╱
    │     ╱
2.0 ┤    ╱ _________  (I_dep = 0, blue solid, 1.8pt)
    │   ╱ ╱
1.5 ┤  ╱ ╱
    │ ╱ ╱
1.0 ┤─┴─┴────────────────────
    └──┬─────┬────────────────→ X-axis: "State-of-Charge (SOC)" (7pt)
      I区    II区     III区
   (浅红底) (浅黄底)  (浅绿底)

Region boundaries: thin dashed vertical lines at SOC=0.15 and SOC=0.30
SOC axis labels: "SOC_min" at x=0.15, "SOC_soft" at x=0.30 (5.5pt, below axis)
Horizontal reference: dotted line at y=1.0 (0.5pt, grey)
```

### Color Specification

- Region I fill (0 ≤ SOC < 0.15):   #FEE2E2 (very light red),   alpha 0.4
- Region II fill (0.15 ≤ SOC < 0.30): #FEF3C7 (very light yellow), alpha 0.35
- Region III fill (0.30 ≤ SOC ≤ 1.0): #D1FAE5 (very light green),  alpha 0.35
- I_dep=0 curve: #0F4D92 (blue_main), 1.8pt solid
- I_dep=1 curve: #B64342 (red_strong), 1.2pt dashed (6pt/3pt)
- Region labels: 6pt bold, placed at vertical center of each region
  - "Hard Protection"  in #991B1B
  - "Soft Constraint"  in #92400E
  - "Normal Operation" in #065F46
- Reference line y=1.0: #CFCECE dotted, 0.5pt
- Boundary markers: small filled dots on curve at SOC=0.15 and SOC=0.30

### Curve Computation

```python
import numpy as np
soc = np.linspace(0.0, 1.0, 500)
SOC_MIN, SOC_SOFT = 0.15, 0.30
BETA_SOC, BETA_DEP = 2.0, 1.0
R_soc = np.maximum(0, (SOC_MIN - soc) / SOC_MIN)
multiplier_normal = 1 + BETA_SOC * R_soc              # I_dep = 0
multiplier_depart = 1 + BETA_SOC * R_soc + BETA_DEP   # I_dep = 1
```

---

## FIG 3-3: Ray-CBF Safety Projection — 2D Geometry

```
Core conclusion:  Ray-CBF scales an unsafe action back to the feasible
                   boundary along the ray direction using a single
                   scalar λ computed from the most critical bus constraint.

Figure archetype: schematic (single geometric illustration)
Final size:       3.5 x 3.2 inches (single column width, near-square)
Panel map:        single panel

Evidence hierarchy:
  hero:     2D voltage-space geometry

Statistics:      none (geometric construction)
Source data:     none (illustrative)
Reviewer risk:   "Why 2D when there are 34 buses?"
                 → Caption explains this is a conceptual illustration;
                   real computation scales to n buses via Eq. λ = min(r_1...r_n)
```

### Layout Specification

```
v2 (p.u.)
  ↑
1.12 ┤
     │
1.10 ┤  ┌──────────────────────┐
     │  │                      │    Safe region: [0.95,1.05]×[0.95,1.05]
1.05 ┤  │     Feasible         │    Green-tinted fill (#F0FDF4)
     │  │     Region           │    Dark border (#272727) 1.2pt
1.00 ┤  │        ● v0          │    v0 = (1.0, 1.0) — current state
     │  │       ↗  (λ=1)      │
0.95 ┤  │      ╱               │    Green arrow: safe action, stays inside
     │  │     ╱← (λ<1)        │    Red arrow: unsafe, exits through bottom
0.93 ┤  │    ╱                 │    Blue dashed: projected back to boundary
     │  │   × (unsafe)         │
0.90 ┤  └──────────────────────┘
     └─────────────────────────────→ v1 (p.u.)
     0.90   0.95   1.00   1.05   1.10
```

### Color Specification

- Safe region fill:   #F0FDF4 (barely-there green)
- Safe region border: #272727 (dark), 1.2pt solid
- Origin v0:          #272727 filled circle, radius 3pt
- Safe arrow (λ=1):   #8BCF8B (green_3), 2.0pt solid
- Unsafe arrow:       #B64342 (red_strong), 1.5pt solid, alpha 0.45
- Projected arrow:    #0F4D92 (blue_main), 2.0pt dashed (5pt/3pt)
- Unsafe endpoint:    #B64342 × marker, size 8pt
- Boundary guides:    #CFCECE dotted, 0.5pt, at V=0.95 and V=1.05
- Axis labels:        7pt, #4D4D4D
- Annotations:        6pt

### Geometric Construction

The unsafe arrow starts at v0(1.0,1.0) and extends to approximately (1.04, 0.93).
This crosses below V_min=0.95 at the intersection point (1.029, 0.95).
The intersection is computed by:
  t_intersect = (V_min - v0_y) / Δv_y = (0.95 - 1.0) / (-0.07) ≈ 0.714
  tip_projected = v0 + t_intersect × (Δv_x, Δv_y)

The projected arrow follows the exact same direction but stops at the boundary.
This is the "ray" concept — scaling along a fixed direction.

### Annotation Points

- "λ = 1" label near green arrow tip, bold green (#065F46), 6.5pt
- "(Safe)" annotation below, 5.5pt grey
- "λ < 1" label near blue dashed arrow, bold blue (#0F4D92), 6.5pt
- "(Projected)" annotation below, 5.5pt grey
- "v0" label at origin, 6.5pt, right-aligned
- "Feasible Region" centered above rectangle, 6pt italic grey
- "[V_min, V_max]" centered below, 5.5pt grey

---

## FIG 3-4: Topology-Aware Active Constraint Selection

```
Core conclusion:  Bus risk scoring combines voltage proximity and topology
                   sensitivity to select top-k critical constraints, reducing
                   online safety projection complexity from O(n^2) to O(kn)
                   without compromising safety margins.

Figure archetype: asymmetric mixed-modality (3-panel)
Final size:       7.0 x 3.0 inches (full page width, 3-panel)
Panel map:
  a: 34-Bus Distribution Network Topology (hero — shows spatial selection)
  b: Risk Scoring Formula (support — explains the computation)
  c: |K| Sensitivity Matrix Heatmap (evidence — validates topology patterns)

Evidence hierarchy:
  hero:     panel a (topology map — most visually distinctive)
  support:  panel b (formula explanation)
  evidence: panel c (heatmap with real K-matrix data)

Statistics:      none (topology visualization + formula + heatmap)
Source data:     K-matrix extracted from EV2Gym environment (33×33, excl slack bus)
                 Bus topology from Nodes_34.csv + Lines_34.csv
Reviewer risk:   "Is the top-k selection stable across different operating points?"
                 → Not shown here; this is a method illustration. Stability is
                   demonstrated in Chapter 4 top-k sweep experiments.
```

### Panel Layout (GridSpec: width ratios 1.3 : 0.7 : 1.1)

```
┌──────────────────────┐  ┌──────────────┐  ┌──────────────────────┐
│         (a)          │  │     (b)      │  │         (c)          │
│  34-Bus Topology Map │  │  Risk Score  │  │  |K| Matrix Heatmap  │
│                      │  │              │  │                      │
│    ○ ○    ○ ○       │  │ score_b =    │  │ ░░░░░░░░░▓▓▓▓       │
│     ╲│╱   ╲│╱       │  │ |V_b-V_bound|│  │ ░░░░░░░░▓▓▓▓▓       │
│      ○─────○         │  │              │  │ ░░░░░░░░░░▓▓▓       │
│     ╱│╲   ╱│╲       │  │ + α·Σ|K_bj|  │  │ ░░░░░░░░░░░▓▓       │
│    ○ ○    ○ ○       │  │              │  │ ░▓▓▓▓▓▓▓▓▓▓▓▓ ██ ← │
│                      │  │ Top-k → Act. │  │   selected rows      │
│                      │  │ O(n²)→O(kn) │  │                      │
│  ● = Top-k selected  │  │ CRR = 1-k/n │  │  cold → hot         │
│  ○ = Inactive        │  │              │  │                      │
└──────────────────────┘  └──────────────┘  └──────────────────────┘
```

### Panel A — Network Topology (hero, 1.3× width)

- Read `Nodes_34.csv` and `Lines_34.csv` from `ev2gym/data/network_data/node_34/`
- Build adjacency graph from Lines (col1=from_bus, col2=to_bus)
- Layout: radial/tree layout — bus 1 (slack) at center, others arranged by electrical distance
- Edges: light grey lines (#CFCECE), 0.8pt
- Nodes: circles
  - Top-k selected: blue filled (#0F4D92), radius 6pt, white edge 1pt → prominent
  - Inactive: light grey outline (#CFCECE), radius 3pt, grey edge 0.4pt → recede
- Bus 1 (slack) label: "1" in bold, 5.5pt, centered in node
- Title: "34-Bus Distribution Network", 8pt bold, top
- Legend (bottom-right): two circle markers with labels "Top-k selected" / "Inactive"

### Panel B — Risk Scoring Formula (support, 0.7× width)

- White background, no axes
- Top formula box (grey fill #F8F8F8, grey border #767676):
  - "score_b = |V_b - V_bound|" in 7.5pt dark
  - "(voltage proximity)" in 5.5pt grey italic
  - "+ α · Σ_j |K_bj|" in 7.5pt dark
  - "(topology sensitivity)" in 5.5pt grey italic
- Down arrow (green, 1.8pt) → transition indicator
- Bottom box (green fill #D1FAE5, green border #2E9E44, 1.3pt):
  - "Top-k → Active Set" in 7.5pt green bold
  - "CRR = 1 − k/n" in 6.5pt dark
  - "O(n²) → O(kn)" in 6.5pt green bold
- Title: "Risk Scoring", 8pt bold, top

### Panel C — |K| Matrix Heatmap (evidence, 1.1× width)

- Load K_abs = |K_matrix| from `paper/_k_matrix.npy` (33×33, float32)
- Display with `imshow(cmap="YlOrRd", aspect="auto")`
- Color range: vmin=0, vmax=95th percentile (avoids single outlier dominating)
- Top-k rows: highlight with green horizontal bands (alpha 0.3)
- Axis labels: "Bus j (power injection)" x-axis, "Bus b (voltage response)" y-axis, 6.5pt
- Colorbar: vertical, right side, label "|K_bj|", 6.5pt
- Title: "|K| Sensitivity Matrix", 8pt bold, top

### Panel Labels

Each panel gets a small bold lowercase letter ("a", "b", "c") at top-left:
```python
ax.text(-0.08, 1.02, "a", transform=ax.transAxes, fontsize=9, fontweight="bold", color="#272727")
```

---

## Section: Pre-Flight Checklist (Run Before Every Save)

```python
# [ ] font.family = 'sans-serif', font.sans-serif starts with 'Arial'
# [ ] svg.fonttype = 'none' (MANDATORY)
# [ ] pdf.fonttype = 42 (MANDATORY)
# [ ] axes.spines.right = False, axes.spines.top = False
# [ ] legend.frameon = False
# [ ] NO grid on any axis
# [ ] NO shadows, NO gradients, NO 3D effects
# [ ] Colors from the unified PALETTE defined above
# [ ] Module 1 = blue family, Module 2 = warm/red family (consistent across ALL figures)
# [ ] Innovation highlight = green family
# [ ] All text is sans-serif, readable at 6-9pt
# [ ] SVG saved FIRST, then PDF, then PNG
# [ ] plt.close(fig) after save
```
