#!/usr/bin/env bash
set -euo pipefail

# One-click sweep for BH variants (v3a/v3b/v3c) on grid_v2g_profitmax.
# It trains each variant to 28800 steps, extracts the final Eval focus metrics,
# and prints a winner based on threshold + ranking rules.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
GPU_ID="${GPU_ID:-0}"
SEED="${SEED:-0}"

LOG_DIR="results/bh_v3_sweep_logs_$(date +%Y%m%d_%H%M%S)"
SUMMARY_CSV="$LOG_DIR/summary.csv"
mkdir -p "$LOG_DIR"

COMMON_ARGS=(
  --policy td3
  --device cuda
  --scenario grid_v2g_profitmax
  --config v2g_grid_150_300.yaml
  --seed "$SEED"
  --max_timesteps 28800
  --eval_episodes 25
  --eval_freq 9600
  --batch_size 256
  --start_timesteps 5000
  --disable_development_mode
  --enable_battery_health
  --bh_enable_shield
  --deg_terminal_lambda 0.0
  --score_w_reward 0.2
  --score_w_profit 1.0
  --score_w_satisfaction 500.0
  --score_w_voltage_counter 20.0
  --score_w_deg_total 4000.0
)

# name|extra_args
VARIANTS=(
  "td3_bh_v3a_s${SEED}|--bh_deg_cost_per_kwh 0.07 --bh_reward_lambda 0.025 --bh_soc_floor 0.23 --bh_departure_guard_steps 4 --bh_soc_risk_coeff 1.0 --bh_departure_risk_coeff 1.8 --bh_profit_margin 0.03 --deg_throughput_lambda 0.0008"
  "td3_bh_v3b_s${SEED}|--bh_deg_cost_per_kwh 0.06 --bh_reward_lambda 0.020 --bh_soc_floor 0.22 --bh_departure_guard_steps 3 --bh_soc_risk_coeff 1.0 --bh_departure_risk_coeff 1.5 --bh_profit_margin 0.08 --deg_throughput_lambda 0.0006"
  "td3_bh_v3c_s${SEED}|--bh_deg_cost_per_kwh 0.09 --bh_reward_lambda 0.040 --bh_soc_floor 0.25 --bh_departure_guard_steps 5 --bh_soc_risk_coeff 1.0 --bh_departure_risk_coeff 2.0 --bh_profit_margin 0.00 --deg_throughput_lambda 0.0012"
)

printf "variant,eval_reward,profit,sat,volt_cnt,deg,bh_block_rate,score,log_file\n" > "$SUMMARY_CSV"

echo "[INFO] Logs directory: $LOG_DIR"
echo "[INFO] Summary CSV: $SUMMARY_CSV"

for item in "${VARIANTS[@]}"; do
  name="${item%%|*}"
  extra="${item#*|}"
  log_file="$LOG_DIR/${name}.log"

  echo ""
  echo "[RUN] $name"
  echo "[CMD] CUDA_VISIBLE_DEVICES=$GPU_ID $PYTHON_BIN train_soh.py --name $name ..."

  # shellcheck disable=SC2086
  WANDB_DISABLED=true WANDB_MODE=disabled CUDA_VISIBLE_DEVICES="$GPU_ID" \
    "$PYTHON_BIN" train_soh.py \
    --name "$name" \
    "${COMMON_ARGS[@]}" \
    $extra | tee "$log_file"

  metrics="$($PYTHON_BIN - "$log_file" <<'PY'
import re
import sys

log_path = sys.argv[1]
text = open(log_path, 'r', encoding='utf-8', errors='ignore').read()

# Last occurrences in the log
m_eval = list(re.finditer(r"Evaluation over\s+\d+\s+episodes:\s+([-+]?\d*\.?\d+)", text))
m_focus = list(re.finditer(
    r"Eval focus \|\s*profit=([-+]?\d*\.?\d+)\s*,\s*sat=([-+]?\d*\.?\d+)\s*,\s*volt_cnt=([-+]?\d*\.?\d+)\s*,\s*deg=([-+]?\d*\.?\d+)\s*,\s*bh_block_rate=([-+]?\d*\.?\d+)\s*,\s*score=([-+]?\d*\.?\d+)",
    text
))

if not m_eval or not m_focus:
    print("NA,NA,NA,NA,NA,NA,NA")
    sys.exit(0)

eval_reward = m_eval[-1].group(1)
p, s, v, d, b, c = m_focus[-1].groups()
print(",".join([eval_reward, p, s, v, d, b, c]))
PY
)"

  printf "%s,%s,%s\n" "$name" "$metrics" "$log_file" >> "$SUMMARY_CSV"
  echo "[DONE] $name -> $metrics"
done

echo ""
echo "[INFO] Sweep finished. Ranking variants..."

"$PYTHON_BIN" - "$SUMMARY_CSV" <<'PY'
import csv
import sys
from math import inf

summary_csv = sys.argv[1]
rows = []
with open(summary_csv, newline='') as f:
    for r in csv.DictReader(f):
        def to_float(x):
            try:
                return float(x)
            except Exception:
                return inf
        rows.append({
            'variant': r['variant'],
            'eval_reward': to_float(r['eval_reward']),
            'profit': to_float(r['profit']),
            'sat': to_float(r['sat']),
            'volt_cnt': to_float(r['volt_cnt']),
            'deg': to_float(r['deg']),
            'bh_block_rate': to_float(r['bh_block_rate']),
            'score': to_float(r['score']),
            'log_file': r['log_file'],
        })

print("\n=== Sweep Summary ===")
for r in rows:
    print(
        f"{r['variant']:16s} "
        f"reward={r['eval_reward']:10.3f} "
        f"profit={r['profit']:9.3f} "
        f"sat={r['sat']:.4f} "
        f"volt={r['volt_cnt']:.2f} "
        f"deg={r['deg']:.6f} "
        f"block={r['bh_block_rate']:.4f}"
    )

# Feasibility thresholds (can be tuned)
sat_min = 0.85
deg_max = 0.0345
volt_max = 118.0

feasible = [
    r for r in rows
    if r['sat'] >= sat_min and r['deg'] <= deg_max and r['volt_cnt'] <= volt_max
]

if feasible:
    # Among feasible configs: prioritize higher profit (less negative), then better reward.
    winner = sorted(feasible, key=lambda r: (-r['profit'], -r['eval_reward']))[0]
    reason = "feasible-set winner (profit first, reward tiebreak)"
else:
    # If no feasible variant: use weighted fallback ranking.
    # Larger is better for score_fn.
    def score_fn(r):
        return (
            1.0 * r['eval_reward']
            + 0.5 * r['profit']
            + 20000.0 * r['sat']
            - 200.0 * r['volt_cnt']
            - 200000.0 * r['deg']
        )
    winner = sorted(rows, key=score_fn, reverse=True)[0]
    reason = "fallback winner (weighted multi-objective)"

print("\n=== Recommended Winner ===")
print(f"variant: {winner['variant']}")
print(f"reason : {reason}")
print(
    "metrics: "
    f"reward={winner['eval_reward']:.3f}, profit={winner['profit']:.3f}, "
    f"sat={winner['sat']:.4f}, volt_cnt={winner['volt_cnt']:.2f}, "
    f"deg={winner['deg']:.6f}, bh_block_rate={winner['bh_block_rate']:.4f}"
)
print(f"log    : {winner['log_file']}")
PY

echo ""
echo "[OK] Full summary: $SUMMARY_CSV"
