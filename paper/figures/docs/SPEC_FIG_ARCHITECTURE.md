# FIG 3-1: ACES / DTMF Overall Architecture — Drawing Specification

> Hand this complete document to any AI assistant with the `nature-figure` skill loaded.
> All Python code, palettes, layout dimensions, and export rules are included.

---

## 0. Global Setup (Run Before Drawing)

### 0.1 rcParams

```python
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",       # MANDATORY — editable text in SVG
    "pdf.fonttype": 42,           # MANDATORY — editable text in PDF
    "font.size": 7,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
})
```

### 0.2 Palette

```python
PALETTE = {
    # Module 1 — DA-BHF (battery side, blue family)
    "m1_main":      "#0F4D92",   # deep blue — borders, title bars, text
    "m1_fill":      "#D6E4F0",   # pale blue — module background fill

    # Module 2 — TADSP (grid side, warm red family)
    "m2_main":      "#B64342",   # deep red — borders, title bars, text
    "m2_fill":      "#F6CFCB",   # pale red — module background fill

    # Actor / Environment (neutral)
    "actor_fill":   "#F3F4F6",
    "actor_edge":   "#767676",
    "env_fill":     "#FFF7ED",
    "env_edge":     "#D4A853",

    # Innovation callout (green — use sparingly)
    "innov_main":   "#2E9E44",
    "innov_fill":   "#DDF3DE",

    # Text
    "text_dark":    "#272727",
    "text_grey":    "#767676",

    # Arrows
    "arrow":        "#374151",
    "arrow_fb":     "#9CA3AF",   # feedback dashed arrows

    # White
    "white":        "#FFFFFF",
}
```

### 0.3 Helper Functions

```python
from matplotlib.patches import FancyBboxPatch

def draw_box(ax, x, y, w, h, fill, edge, lw=1.2, z=2):
    """Draw a rounded rectangle."""
    ax.add_patch(FancyBboxPatch((x, y), w, h,
        boxstyle="round,pad=4", facecolor=fill,
        edgecolor=edge, linewidth=lw, zorder=z))

def draw_arrow(ax, x1, y1, x2, y2, color="#374151", lw=1.3, style="-", rad=0):
    """Draw a directional arrow."""
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->", color=color, lw=lw,
                        linestyle=style,
                        connectionstyle=f"arc3,rad={rad}"))

def draw_text(ax, x, y, text, size=7, color="#272727", bold=False, italic=False, ha="center"):
    """Place text at a position."""
    ax.text(x, y, text, ha=ha, va="center", fontsize=size, color=color,
            fontweight="bold" if bold else "normal",
            style="italic" if italic else "normal")
```

### 0.4 Export Function

```python
def save_figure(fig, name):
    fig.savefig(f"{name}.svg", bbox_inches="tight")    # PRIMARY
    fig.savefig(f"{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{name}.png", dpi=400, bbox_inches="tight")
    plt.close(fig)
```

---

## 1. Figure Contract

```
Core conclusion:  ACES decouples battery-side degradation gating (DA-BHF, blue)
                   from grid-side safety projection (TADSP, red) through two
                   sequential modules sharing no parameters or gradients.
                   Topology-aware active constraint selection reduces online
                   safety verification from O(n^2) to O(kn).

Archetype:        schematic-led composite — one dominant vertical pipeline

Target journal:   IEEE Transactions on Smart Grid

Backend:          Python (matplotlib)

Final size:       7.0 x 5.8 inches (180 x 148 mm, full page width)

Canvas setup:     fig, ax = plt.subplots(1, 1, figsize=(7.0, 5.8))
                  ax.set_xlim(0, 10); ax.set_ylim(0, 8.2); ax.axis("off")
```

---

## 2. Layout — Top-to-Bottom Sandwich

```
┌─ Row 1: State Input ───────────────────────────────────────┐  grey (#F3F4F6)
│  "State s_t"                                                │  arrow down
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─ Row 2: TD3 Actor ─────────────────────────────────────────┐  white (#FFFFFF)
│  "TD3 Actor  μ_φ: S → A"                                   │  grey border (#767676)
│  Three small connected blocks: [522]→[128]→[150]           │
│  Small text: "SiLU + LayerNorm"                            │
└─────────────────────────────────────────────────────────────┘
              ↙ a_raw (curved arrow to left)
┌─ Row 3: Module 1 — DA-BHF ─────────────────────────────────┐  blue fill (#D6E4F0)
│ ████████████████████████████████████████████████████████████│  solid blue title bar (#0F4D92)
│ █ "Module 1: DA-BHF"                      white text 8pt  │
│ ████████████████████████████████████████████████████████████│
│                                                             │
│  ┌─ Degradation Cost Model ─┐  ┌─ SOC-Aware Gating ──────┐ │  white sub-boxes
│  │ C_deg = E × c_kWh × M    │  │ C_deg > Revenue?         │ │  thin blue border
│  │ M = 1+β_soc·R+β_dep·I    │  │  → Block discharge       │ │  6.5pt text
│  └──────────────────────────┘  │  → Else pass              │ │
│                                 │  + Departure guard        │ │
│                                 └──────────────────────────┘ │
│  ◆ Per-EV Electrochemical Scale · Interpretable             │  bottom tag 6pt
└─────────────────────────────────────────────────────────────┘
              ↘ a_health (arrow to right)
┌─ Row 4: Module 2 — TADSP ──────────────────────────────────┐  red fill (#F6CFCB)
│ ████████████████████████████████████████████████████████████│  solid red title bar (#B64342)
│ █ "Module 2: TADSP"                      white text 8pt   │
│ ████████████████████████████████████████████████████████████│
│                                                             │
│  ┌─ K-Matrix + Ray-CBF ───────┐ ┌─ Top-k Selection ──────┐ │  white sub-boxes
│  │ v̂ = v0 + K·P(a)             │ │ score = |V-Vb|          │ │  thin red border
│  │ λ = min(1,{r_u},{r_l})      │ │   + α·Σ|K_bj|           │ │  6.5pt text
│  │ a_proj = τλ·a_health        │ │ Top-k → Active Set      │ │
│  │                             │ │ O(n²) → O(kn)           │ │  green accent on top-k
│  └─────────────────────────────┘ └─────────────────────────┘ │
│  ┌─ UV Rescue ────────────────────────────────────────────┐ │  amber sub-box
│  │ ↓ charging + allow moderate discharge on V < V_min     │ │  6pt text
│  └─────────────────────────────────────────────────────────┘ │
│  ◆ Per-Bus Power-Flow Scale · Baseline-Preserving           │  bottom tag 6pt
└─────────────────────────────────────────────────────────────┘
              ↘ a_safe (arrow to right)
┌─ Row 5: V2G Environment ───────────────────────────────────┐  warm fill (#FFF7ED)
│  "V2G Environment"                                          │  amber border (#D4A853)
│  Reward r_t · Next state                                    │
│  Metrics: degradation · voltage · satisfaction · profit     │
│  Small note: "EV2Gym — high-fidelity V2G simulator"         │
└─────────────────────────────────────────────────────────────┘
         ↑ dashed feedback arrow (grey, 0.8pt)

Right-side annotation:
  │  Decoupled
  │  No shared parameters
  │  No shared gradients
  (vertical dashed grey line, italic 6pt grey text)

Bottom green bar:
  ┌─ Key Contribution ────────────────────────────────────────┐  green (#DDF3DE)
  │  Topology-aware active constraint selection               │  green border (#2E9E44)
  │  O(n²) → O(kn)    CRR = 1 − k/n                          │  7pt bold
  └───────────────────────────────────────────────────────────┘
```

---

## 3. Detailed Box Coordinates

All coordinates in figure units (ax.set_xlim(0,10), ax.set_ylim(0,8.2)).

### Row 1: State Input
```
draw_box(ax, 3.5, 7.35, 3.0, 0.45, PALETTE["actor_fill"], PALETTE["actor_edge"], 1.0)
draw_text(ax, 5.0, 7.57, "State  s_t", 8, bold=True)
arrow: (5.0, 7.35) → (5.0, 6.95)
```

### Row 2: TD3 Actor
```
draw_box(ax, 3.5, 6.38, 3.0, 0.57, PALETTE["white"], PALETTE["actor_edge"], 1.3)
draw_text(ax, 5.0, 6.75, "TD3 Actor", 8, bold=True)
draw_text(ax, 5.0, 6.52, "SiLU+LN → SiLU+LN → tanh", 6, grey, italic=True)
# Three small connected rectangles for NN layers:
# [522] at x=3.8, [128] at x=4.4, [150] at x=5.0, width=0.5 each, height=0.18
# Connect with tiny arrows between them
arrow (3.2, 6.65) → (2.0, 5.85)  # curved to left, label "a_raw", rad=-0.35
```

### Row 3: Module 1 — DA-BHF
```
# Main box
draw_box(ax, 0.4, 3.55, 5.8, 2.2, PALETTE["m1_fill"], PALETTE["m1_main"], 2.0)
# Title bar (solid blue strip at top)
draw_box(ax, 0.4, 5.45, 5.8, 0.3, PALETTE["m1_main"], PALETTE["m1_main"], 0)
draw_text(ax, 3.3, 5.60, "Module 1: DA-BHF — Degradation-Aware Battery Health Filter", 7.5, white, bold=True)

# Sub-box left — Degradation Cost Model
draw_box(ax, 0.7, 4.20, 2.6, 1.05, PALETTE["white"], PALETTE["m1_main"], 0.8)
draw_text(ax, 2.0, 5.00, "Degradation Cost Model", 6.5, PALETTE["m1_main"], bold=True)
draw_text(ax, 2.0, 4.70, "C_deg = E × c_kWh × (1+β_soc·R+β_dep·I)", 6, dark)
draw_text(ax, 2.0, 4.42, "R = max(0, (SOC_min−SOC)/SOC_min)", 5.5, grey, italic=True)

# Sub-box right — SOC-Aware Gating
draw_box(ax, 3.6, 4.20, 2.4, 1.05, PALETTE["white"], PALETTE["m1_main"], 0.8)
draw_text(ax, 4.8, 5.00, "SOC-Aware Gating", 6.5, PALETTE["m1_main"], bold=True)
draw_text(ax, 4.8, 4.72, "C_deg > Revenue × (1+δ) ?", 6, dark)
draw_text(ax, 4.8, 4.48, "→ Block discharge", 6, PALETTE["m1_main"], bold=True)
draw_text(ax, 4.8, 4.28, "+ Departure guard: I_dep indicator", 5.5, grey, italic=True)

# Bottom tag
draw_text(ax, 3.3, 3.78, "◆ Per-EV Electrochemical Scale    ◆ Interpretable & Auditable    ◆ Rule-Based", 5.8, PALETTE["m1_main"])

# Arrow: a_raw enters module from left
draw_arrow(ax, 2.0, 5.85, 2.0, 5.75)  # down from actor arrow
# Arrow: a_health exits to right
draw_arrow(ax, 6.2, 4.65, 6.8, 4.65)
draw_text(ax, 6.5, 4.90, "a_health", 7, dark, bold=True)
```

### Row 4: Module 2 — TADSP
```
# Main box
draw_box(ax, 0.4, 0.85, 5.8, 2.55, PALETTE["m2_fill"], PALETTE["m2_main"], 2.0)
# Title bar
draw_box(ax, 0.4, 3.10, 5.8, 0.3, PALETTE["m2_main"], PALETTE["m2_main"], 0)
draw_text(ax, 3.3, 3.25, "Module 2: TADSP — Topology-Aware Differentiable Safety Projection", 7.5, white, bold=True)

# Sub-box left — K-Matrix + Ray-CBF
draw_box(ax, 0.7, 1.55, 2.6, 1.35, PALETTE["white"], PALETTE["m2_main"], 0.8)
draw_text(ax, 2.0, 2.68, "K-Matrix Prediction", 6.5, PALETTE["m2_main"], bold=True)
draw_text(ax, 2.0, 2.42, "v̂ = v0 + K·P(a)", 6, dark)
draw_text(ax, 2.0, 2.18, "Ray-CBF Safety Projection", 6.5, PALETTE["m2_main"], bold=True)
draw_text(ax, 2.0, 1.94, "λ = min(1, {r_u}, {r_l})", 6, dark)
draw_text(ax, 2.0, 1.72, "a_proj = τλ · a_health", 6, dark)

# Sub-box right — Top-k Selection + UV Rescue
draw_box(ax, 3.6, 1.55, 2.4, 1.35, PALETTE["white"], PALETTE["m2_main"], 0.8)
draw_text(ax, 4.8, 2.68, "Active Constraint Selection", 6.5, PALETTE["innov_main"], bold=True)
draw_text(ax, 4.8, 2.42, "score_b = |V-Vb| + α·Σ|K_bj|", 6, dark)
draw_text(ax, 4.8, 2.20, "Top-k → Active Set B_act", 6, PALETTE["innov_main"], bold=True)
draw_text(ax, 4.8, 1.98, "O(n²) → O(kn)", 6, PALETTE["innov_main"], bold=True)
draw_text(ax, 4.8, 1.78, "UV Rescue: ↓charge on V<V_min", 5.5, PALETTE["m2_main"])

# Innovation badge (small green star marker inside top-k sub-box corner)
draw_text(ax, 5.7, 2.78, "★", 9, PALETTE["innov_main"], bold=True)

# Bottom tag
draw_text(ax, 3.3, 1.02, "◆ Per-Bus Power-Flow Scale    ◆ Baseline-Preserving    ◆ Fully Differentiable", 5.8, PALETTE["m2_main"])

# Arrow: a_health enters from top-left (curved from Row 3)
draw_arrow(ax, 6.8, 4.65, 3.0, 3.40, rad=-0.35)
# Arrow: a_safe exits to right
draw_arrow(ax, 6.2, 2.15, 6.8, 2.15)
draw_text(ax, 6.5, 2.40, "a_safe", 7, dark, bold=True)
```

### Row 5: V2G Environment
```
draw_box(ax, 7.2, 2.3, 2.3, 3.4, PALETTE["env_fill"], PALETTE["env_edge"], 1.5)
draw_text(ax, 8.35, 5.2, "V2G Environment", 7.5, dark, bold=True)
draw_text(ax, 8.35, 4.6, "Execute a_safe", 6.5, grey)
draw_text(ax, 8.35, 4.1, "Return: r_t, s_{t+1}", 6.5, grey)
draw_text(ax, 8.35, 3.5, "Battery degradation", 6, PALETTE["m1_main"])
draw_text(ax, 8.35, 3.15, "Voltage violation", 6, PALETTE["m2_main"])
draw_text(ax, 8.35, 2.8, "User satisfaction", 6, grey)
draw_text(ax, 8.35, 2.5, "System profit", 6, grey)

# Arrow: a_safe → Env
draw_arrow(ax, 6.8, 3.9, 7.2, 3.9)

# Dashed feedback arrow (Env → State)
draw_arrow(ax, 9.5, 2.3, 6.5, 7.57, color="#9CA3AF", lw=0.8, style="dashed", rad=0.55)
draw_text(ax, 8.5, 5.8, "Feedback", 5.5, "#9CA3AF")
```

### Side Annotation — Decoupling
```
# Vertical dashed line between modules and env
ax.plot([7.05, 7.05], [3.7, 5.3], color="#767676", lw=0.7, linestyle="--")
draw_text(ax, 7.25, 4.8, "Decoupled", 6, grey, italic=True, ha="left")
draw_text(ax, 7.25, 4.5, "No shared", 5.5, grey, ha="left")
draw_text(ax, 7.25, 4.25, "parameters", 5.5, grey, ha="left")
draw_text(ax, 7.25, 4.0, "No shared", 5.5, grey, ha="left")
draw_text(ax, 7.25, 3.8, "gradients", 5.5, grey, ha="left")
```

### Bottom Bar — Innovation Callout
```
draw_box(ax, 0.6, 0.05, 6.4, 0.62, PALETTE["innov_fill"], PALETTE["innov_main"], 2.0)
draw_text(ax, 3.8, 0.48, "★ Key Methodological Contribution", 7, "#065F46", bold=True, ha="left")
draw_text(ax, 3.8, 0.28, "Topology-aware active constraint selection  →  O(n²) → O(kn),  CRR = 1 − k/n", 6.5, dark, bold=True, ha="left")
draw_text(ax, 3.8, 0.12, "Only top-k most critical buses monitored per step; voltage safety maintained at baseline level", 5.5, grey, ha="left")

# Dashed arrow from M2 to innovation bar
draw_arrow(ax, 3.0, 0.87, 3.0, 0.67, color=PALETTE["innov_main"], lw=1.8, style="dashed")
```

---

## 4. Design Rules

### Colors
- Module 1 (DA-BHF): blue family (#0F4D92 / #D6E4F0) — consistent across ALL figures
- Module 2 (TADSP): warm red family (#B64342 / #F6CFCB) — consistent across ALL figures
- Innovation: green (#2E9E44 / #DDF3DE) — used ONLY for callouts, badges, key contributions
- Actor/State/Env: neutral greys and warm cream
- Arrows: dark charcoal (#374151) for data flow, light grey (#9CA3AF) for feedback

### Typography
- Module titles in title bars: 7.5pt bold white
- Box body text: 6–6.5pt
- Arrow labels (a_raw, a_health, a_safe): 7pt bold dark
- Bottom tags: 5.8pt module color
- Side annotations: 5.5–6pt grey italic

### Lines and Borders
- Module borders: 2.0pt solid
- Sub-box borders: 0.8pt solid
- Arrows: 1.3pt solid for data flow, 0.8pt dashed for feedback
- Vertical decoupling line: 0.7pt dashed grey
- All boxes: 4px corner radius

### What NEVER to do
- No shadows, no gradients, no 3D effects
- No grid lines
- No top or right spines on any axis
- No more than 4 hue families
- No frames around text annotations
- No font size above 9pt for journal-final figures

---

## 5. Pre-Flight Checklist

Before calling `save_figure()`, verify:

```
[ ] font.family = 'sans-serif', font.sans-serif starts with 'Arial'
[ ] svg.fonttype = 'none' (MANDATORY)
[ ] pdf.fonttype = 42 (MANDATORY)
[ ] axes.spines.right = False, axes.spines.top = False
[ ] legend.frameon = False (if any legends)
[ ] NO grid on any axis
[ ] NO shadows, gradients, or 3D effects
[ ] Colors from PALETTE defined above
[ ] Module 1 = blue, Module 2 = warm red (consistent)
[ ] Innovation highlights = green only
[ ] All text sans-serif, readable at 5.5–8pt
[ ] SVG saved first, then PDF, then PNG
[ ] plt.close(fig) after save
```
