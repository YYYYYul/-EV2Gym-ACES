#!/usr/bin/env bash
# ============================================================
# Satisfaction Reward Sweep Script
# Target: push average_user_satisfaction >= 0.92
#         while keeping profit/deg/voltage within thresholds
# ============================================================
set -euo pipefail

PYTHON="/home/dell/miniconda3/envs/ev2gym/bin/python"
TRAIN_SCRIPT="train_soh.py"
LOG_DIR="logs/sweep_satisfaction_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"

# Fixed base parameters
BASE_ARGS=(
  --policy td3
  --device cuda
  --seed 42
  --config config_files/v2g_grid_150_300.yaml
  --scenario grid_v2g_profitmax
  --max_timesteps 5000
  --start_timesteps 1000
  --eval_freq 1000
  --eval_episodes 5
  --enable_ray_cbf 1
  --enable_qp_guard 0
  --ray_cbf_vmin 0.95
  --ray_cbf_vmax 1.05
  --ray_cbf_tau 0.99
  --enable_baseline_voltage_gate 0
  --disable_development_mode
)

# ============================================================
# Go/No-Go thresholds
# ============================================================
check_go_conditions() {
    local log_file="$1"
    local exp_name="$2"

    # Extract last eval snapshot from log
    local last_eval
    last_eval=$(grep "Eval focus" "$log_file" | tail -1) || true

    if [ -z "$last_eval" ]; then
        echo "[NO-GO] $exp_name: No eval snapshot found"
        return 1
    fi

    # Parse metrics from eval line
    local sat profit deg volt_cnt
    sat=$(echo "$last_eval" | grep -oP 'sat=\K[0-9.]+') || sat="0"
    profit=$(echo "$last_eval" | grep -oP 'profit=\K[-0-9.]+') || profit="0"
    deg=$(echo "$last_eval" | grep -oP 'deg=\K[0-9.]+') || deg="0"
    volt_cnt=$(echo "$last_eval" | grep -oP 'volt_cnt=\K[0-9.]+') || volt_cnt="0"

    # Check SAT_DIAG for additional info
    local last_sat_diag
    last_sat_diag=$(grep "SAT_DIAG" "$log_file" | tail -1) || true

    echo ""
    echo "=========================================="
    echo "[$exp_name] Eval Snapshot:"
    echo "  satisfaction     = $sat"
    echo "  total_profits    = $profit"
    echo "  battery_deg      = $deg"
    echo "  voltage_viol_cnt = $volt_cnt"
    echo "  SAT_DIAG: $last_sat_diag"

    # Go conditions
    local go=true

    # satisfaction >= 0.92
    local sat_ok
    sat_ok=$(python3 -c "print(1 if $sat >= 0.92 else 0)")
    if [ "$sat_ok" != "1" ]; then
        echo "  [FAIL] satisfaction $sat < 0.92"
        go=false
    fi

    # total_profits >= -3000
    local profit_ok
    profit_ok=$(python3 -c "print(1 if $profit >= -3000 else 0)")
    if [ "$profit_ok" != "1" ]; then
        echo "  [FAIL] profit $profit < -3000"
        go=false
    fi

    # battery_degradation <= 0.0305
    local deg_ok
    deg_ok=$(python3 -c "print(1 if $deg <= 0.0305 else 0)")
    if [ "$deg_ok" != "1" ]; then
        echo "  [FAIL] degradation $deg > 0.0305"
        go=false
    fi

    # voltage_violation_counter <= 120
    local volt_ok
    volt_ok=$(python3 -c "print(1 if $volt_cnt <= 120 else 0)")
    if [ "$volt_ok" != "1" ]; then
        echo "  [FAIL] voltage_violation_counter $volt_cnt > 120"
        go=false
    fi

    # Check actor/critic loss in train snapshot
    local last_train_snap
    last_train_snap=$(grep "Train snapshot" "$log_file" | tail -1) || true
    if [ -n "$last_train_snap" ]; then
        local actor_loss
        actor_loss=$(echo "$last_train_snap" | grep -oP 'actor_loss=\K[-0-9.e+]+') || actor_loss="nan"
        local actor_grad
        actor_grad=$(echo "$last_train_snap" | grep -oP 'actor_grad_norm=\K[-0-9.e+]+') || actor_grad="nan"
        local critic_loss
        critic_loss=$(echo "$last_train_snap" | grep -oP 'critic_loss=\K[-0-9.e+]+') || critic_loss="nan"

        echo "  actor_loss=$actor_loss, actor_grad_norm=$actor_grad, critic_loss=$critic_loss"

        # actor_grad_norm > 1e-8
        local grad_ok
        grad_ok=$(python3 -c "print(1 if $actor_grad > 1e-8 else 0)" 2>/dev/null) || grad_ok="0"
        if [ "$grad_ok" != "1" ]; then
            echo "  [FAIL] actor_grad_norm $actor_grad <= 1e-8"
            go=false
        fi
    fi

    # Check for NaN/Inf
    if grep -qi "nan\|inf" "$log_file" 2>/dev/null; then
        echo "  [WARN] Possible NaN/Inf in log - manual review needed"
    fi

    if [ "$go" = true ]; then
        echo "  [GO] All conditions met!"
        return 0
    else
        echo "  [NO-GO] One or more conditions failed"
        return 1
    fi
}

# ============================================================
# Sweep: satisfaction_reward_weight_multiplier
# We use reward_satisfaction_scale which already exists in the codebase
# ============================================================

declare -a RESULTS
BEST_CONFIG=""
BEST_SAT="0"
GO_FOUND=false

for SCALE in 1.0 1.5 2.0 3.0; do
    EXP_NAME="sweep_sat_scale_${SCALE}_$(date +%H%M%S)"
    LOG_FILE="$LOG_DIR/${EXP_NAME}.log"

    echo ""
    echo "============================================"
    echo "Running: $EXP_NAME (satisfaction_scale=$SCALE)"
    echo "============================================"

    $PYTHON -u "$TRAIN_SCRIPT" \
        "${BASE_ARGS[@]}" \
        --reward_satisfaction_scale "$SCALE" \
        --exp_prefix "$EXP_NAME" \
        > "$LOG_FILE" 2>&1 || true

    if check_go_conditions "$LOG_FILE" "$EXP_NAME"; then
        GO_FOUND=true
        if [ -z "$BEST_CONFIG" ]; then
            BEST_CONFIG="--reward_satisfaction_scale $SCALE"
            BEST_SAT=$(grep "Eval focus" "$LOG_FILE" | tail -1 | grep -oP 'sat=\K[0-9.]+')
        fi
        echo ""
        echo "[GO FOUND] Best config so far: $BEST_CONFIG (sat=$BEST_SAT)"
    fi

    # Record summary
    local_sat=$(grep "Eval focus" "$LOG_FILE" | tail -1 | grep -oP 'sat=\K[0-9.]+') || local_sat="N/A"
    local_profit=$(grep "Eval focus" "$LOG_FILE" | tail -1 | grep -oP 'profit=\K[-0-9.]+') || local_profit="N/A"
    RESULTS+=("$EXP_NAME | scale=$SCALE | sat=$local_sat | profit=$local_profit")
done

# ============================================================
# Sweep summary
# ============================================================
echo ""
echo "============================================"
echo "SWEEP SUMMARY"
echo "============================================"
for r in "${RESULTS[@]}"; do
    echo "  $r"
done
echo ""

if [ "$GO_FOUND" = true ]; then
    echo "[GO] At least one configuration passed all thresholds."
    echo "Best config: $BEST_CONFIG"
    echo ""
    echo "Proceeding to formal 500k training..."

    FORMAL_EXP="PlanD_RayCBF_SatisfactionBalanced_Formal500k_$(date +%Y%m%d_%H%M%S)"
    FORMAL_LOG="$LOG_DIR/${FORMAL_EXP}.log"

    mkdir -p logs/formal_runs

    WANDB_MODE=online nohup $PYTHON -u "$TRAIN_SCRIPT" \
        --policy td3 \
        --device cuda \
        --seed 42 \
        --config config_files/v2g_grid_150_300.yaml \
        --scenario grid_v2g_profitmax \
        --max_timesteps 500000 \
        --eval_freq 10000 \
        --eval_episodes 5 \
        --enable_ray_cbf 1 \
        --enable_qp_guard 0 \
        --ray_cbf_vmin 0.95 \
        --ray_cbf_vmax 1.05 \
        --ray_cbf_tau 0.99 \
        --enable_baseline_voltage_gate 0 \
        --disable_development_mode \
        $BEST_CONFIG \
        --exp_prefix "$FORMAL_EXP" \
        > "$FORMAL_LOG" 2>&1 &

    FORMAL_PID=$!
    echo "$FORMAL_PID" > "$LOG_DIR/${FORMAL_EXP}.pid"
    echo "[FORMAL] Started PID=$FORMAL_PID"
    echo "[FORMAL] Log: $FORMAL_LOG"
    ps -p "$FORMAL_PID" -o pid,cmd || true
else
    echo "[NO-GO] No configuration passed all thresholds."
    echo ""
    echo "=================================================="
    echo "[NO-GO] Formal 500k training not started."
    echo ""
    echo "Module-1 status: untouched (no modifications made)"
    echo ""
    echo "Sweep results:"
    for r in "${RESULTS[@]}"; do
        echo "  $r"
    done
    echo ""
    echo "Recommended next fix:"
    echo "  1. Try even higher reward_satisfaction_scale (5.0, 10.0)"
    echo "  2. Check if Grid_V2G_profitmaxV2 reward function properly reads reward_satisfaction_scale"
    echo "  3. Consider adding a dedicated unmet_energy_penalty_weight parameter"
    echo "  4. Verify that satisfaction reward signal is strong enough relative to profit signal"
    echo "=================================================="
fi
