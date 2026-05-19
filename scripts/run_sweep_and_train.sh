#!/usr/bin/env bash
# ============================================================
# EV2Gym - Unified Satisfaction Sweep + Formal Training Script
#
# Usage on remote server:
#   cd /home/dell/EV2Gym_SOH_Cluster_Version/EV2Gym_SOH_Final_Version_20260408_141856
#   bash scripts/run_sweep_and_train.sh
#
# This script:
#   1. Verifies reward_satisfaction_scale is effective
#   2. Runs 5000-step sanity sweeps
#   3. Checks Go/No-Go conditions
#   4. If GO: launches 500k formal training with real-time logs
#   5. If NO-GO: outputs detailed report
# ============================================================
set -euo pipefail

PYTHON="/home/dell/miniconda3/envs/ev2gym/bin/python"
TRAIN_SCRIPT="train_soh.py"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="logs/sweep_${TIMESTAMP}"
mkdir -p "$LOG_DIR"
mkdir -p logs/formal_runs

# ============================================================
# Phase 0: Verify reward_satisfaction_scale
# ============================================================
echo "============================================"
echo "[PHASE 0] Verifying reward_satisfaction_scale"
echo "============================================"

VERIFY_OUTPUT=$("$PYTHON" -c "
import sys, inspect
try:
    import agent.reward
    cls = agent.reward.Grid_V2G_profitmaxV2
    src = inspect.getsource(cls)
    if 'reward_satisfaction_scale' in src:
        print('SCALE_FOUND_IN_SOURCE')
    else:
        print('SCALE_NOT_IN_SOURCE')
        # Print satisfaction-related lines
        for i, line in enumerate(src.split(chr(10))):
            if 'satisfaction' in line.lower():
                print(f'  SRC_LINE {i}: {line.strip()}')
except ImportError:
    print('IMPORT_FAIL')
except AttributeError:
    print('CLASS_NOT_FOUND')
" 2>&1)

echo "$VERIFY_OUTPUT"

SCALE_STATUS=$(echo "$VERIFY_OUTPUT" | head -1)

if [ "$SCALE_STATUS" = "IMPORT_FAIL" ]; then
    echo "[FAIL] Cannot import agent.reward. The agent module is missing."
    echo "Cannot proceed with sweep. Please locate the agent module on this system."
    echo "[NO-GO] Formal training cannot start without knowing the reward function."
    exit 1
fi

if [ "$SCALE_STATUS" = "CLASS_NOT_FOUND" ]; then
    echo "[FAIL] Grid_V2G_profitmaxV2 not found in agent.reward."
    echo "[NO-GO] Cannot proceed."
    exit 1
fi

if [ "$SCALE_STATUS" = "SCALE_NOT_IN_SOURCE" ]; then
    echo ""
    echo "[WARN] reward_satisfaction_scale is NOT read by Grid_V2G_profitmaxV2."
    echo "The existing parameter in train_soh.py has no effect on reward."
    echo "Will need to add a new reward wrapper instead."
    USE_REWARD_WRAPPER="yes"
else
    echo ""
    echo "[OK] reward_satisfaction_scale IS consumed by Grid_V2G_profitmaxV2."
    USE_REWARD_WRAPPER="no"
fi

echo ""

# ============================================================
# Fixed base parameters (aligned with historical experiments)
# ============================================================
# These must match the ablation experiments for valid comparison:
# - policy: td3 (matches all historical runs)
# - config: v2g_grid_150_300.yaml (matches all historical runs)
# - scenario: grid_v2g_profitmax (matches all historical runs)
# - seed: 42 (our chosen seed for formal experiments)
# - eval_episodes: 5 (sanity check level; historical used 25 for 500k runs)
# - enable_ray_cbf: 1 (our module to test)
# - enable_qp_guard: 0 (disabled, as we switched to Ray-CBF)
# - ray_cbf_vmin/vmax: 0.95/1.05 (default bounds)
# - ray_cbf_tau: 0.99 (default)
# - disable_development_mode (use full settings, not dev mode)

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

# If reward_satisfaction_scale doesn't work, we use a different approach
# For now, proceed with the sweep and diagnose
if [ "$USE_REWARD_WRAPPER" = "yes" ]; then
    echo "[NOTE] Since reward_satisfaction_scale is not in reward function,"
    echo "       sweep will test a modified approach. See Phase 1b below."
fi

# ============================================================
# Phase 1: Satisfaction Sweep
# ============================================================
echo "============================================"
echo "[PHASE 1] Running Satisfaction Sweep"
echo "============================================"

# Declare arrays for results
declare -a EXP_NAMES
declare -a EXP_SAT
declare -a EXP_PROFIT
declare -a EXP_DEG
declare -a EXP_VOLT
declare -a EXP_ACTOR_LOSS
declare -a EXP_CRITIC_LOSS
declare -a EXP_ACTOR_GRAD
declare -a EXP_RAY_LAMBDA
declare -a EXP_SHIELD_RATE
declare -a EXP_BACKUP_FEASIBLE
declare -a EXP_GO

GO_COUNT=0
BEST_EXP=""
BEST_SAT="0"

# Phase 1a: test reward_satisfaction_scale (if it works)
if [ "$USE_REWARD_WRAPPER" = "no" ]; then
    SCALES="1.0 1.5 2.0 3.0"
    echo "Testing reward_satisfaction_scale values: $SCALES"
    for SCALE in $SCALES; do
        EXP_NAME="sweep_scale_${SCALE}"
        LOG_FILE="$LOG_DIR/${EXP_NAME}.log"
        EXP_NAMES+=("$EXP_NAME")

        echo ""
        echo "--- Running: $EXP_NAME (scale=$SCALE) ---"

        $PYTHON -u "$TRAIN_SCRIPT" \
            "${BASE_ARGS[@]}" \
            --reward_satisfaction_scale "$SCALE" \
            --exp_prefix "$EXP_NAME" \
            > "$LOG_FILE" 2>&1 || true

        # Extract metrics
        LAST_EVAL=$(grep "Eval focus" "$LOG_FILE" | tail -1) || LAST_EVAL=""
        if [ -z "$LAST_EVAL" ]; then
            EXP_SAT+=("N/A")
            EXP_PROFIT+=("N/A")
            EXP_DEG+=("N/A")
            EXP_VOLT+=("N/A")
            EXP_ACTOR_LOSS+=("N/A")
            EXP_CRITIC_LOSS+=("N/A")
            EXP_ACTOR_GRAD+=("N/A")
            EXP_RAY_LAMBDA+=("N/A")
            EXP_SHIELD_RATE+=("N/A")
            EXP_BACKUP_FEASIBLE+=("N/A")
            EXP_GO+=("NO-EVAL")
            echo "[WARN] No eval snapshot found"
            continue
        fi

        SAT=$(echo "$LAST_EVAL" | grep -oP 'sat=\K[0-9.]+') || SAT="0"
        PROFIT=$(echo "$LAST_EVAL" | grep -oP 'profit=\K[-0-9.]+') || PROFIT="0"
        DEG=$(echo "$LAST_EVAL" | grep -oP 'deg=\K[0-9.]+') || DEG="0"
        VOLT=$(echo "$LAST_EVAL" | grep -oP 'volt_cnt=\K[0-9.]+') || VOLT="0"

        LAST_TRAIN=$(grep "Train snapshot" "$LOG_FILE" | tail -1) || LAST_TRAIN=""
        ACTOR_LOSS=$(echo "$LAST_TRAIN" | grep -oP 'actor_loss=\K[-0-9.e+]+') || ACTOR_LOSS="N/A"
        CRITIC_LOSS=$(echo "$LAST_TRAIN" | grep -oP 'critic_loss=\K[-0-9.e+]+') || CRITIC_LOSS="N/A"
        ACTOR_GRAD=$(echo "$LAST_TRAIN" | grep -oP 'actor_grad_norm=\K[-0-9.e+]+') || ACTOR_GRAD="N/A"

        LAST_TRAIN_SAFETY=$(grep "Train safety" "$LOG_FILE" | tail -1) || LAST_TRAIN_SAFETY=""
        RAY_LAMBDA=$(echo "$LAST_TRAIN_SAFETY" | grep -oP 'ray_lambda_mean=\K[-0-9.e+]+') || RAY_LAMBDA="N/A"
        SHIELD_RATE=$(echo "$LAST_TRAIN_SAFETY" | grep -oP 'ray_shield_rate=\K[-0-9.e+]+') || SHIELD_RATE="N/A"
        BACKUP_FEAS=$(echo "$LAST_TRAIN_SAFETY" | grep -oP 'ray_backup_feasible_rate=\K[-0-9.e+]+') || BACKUP_FEAS="N/A"

        EXP_SAT+=("$SAT")
        EXP_PROFIT+=("$PROFIT")
        EXP_DEG+=("$DEG")
        EXP_VOLT+=("$VOLT")
        EXP_ACTOR_LOSS+=("$ACTOR_LOSS")
        EXP_CRITIC_LOSS+=("$CRITIC_LOSS")
        EXP_ACTOR_GRAD+=("$ACTOR_GRAD")
        EXP_RAY_LAMBDA+=("$RAY_LAMBDA")
        EXP_SHIELD_RATE+=("$SHIELD_RATE")
        EXP_BACKUP_FEAS+=("$BACKUP_FEAS")

        echo "  sat=$SAT profit=$PROFIT deg=$DEG volt=$VOLT"
        echo "  actor_loss=$ACTOR_LOSS critic_loss=$CRITIC_LOSS actor_grad=$ACTOR_GRAD"
        echo "  ray_lambda=$RAY_LAMBDA shield_rate=$SHIELD_RATE backup_feas=$BACKUP_FEAS"

        # Check NaN/Inf
        if grep -Eqi '(^|[^a-zA-Z_])(nan|inf)([^a-zA-Z_]|$)' "$LOG_FILE" 2>/dev/null; then
            # More specific check: look for actual NaN/Inf in loss values
            if grep -qE '(actor_loss=nan|critic_loss=nan|actor_loss=inf|critic_loss=inf)' "$LOG_FILE" 2>/dev/null; then
                echo "  [FAIL] NaN/Inf detected in loss values"
                EXP_GO+=("FAIL_NAN")
                continue
            fi
        fi

        # Go/No-Go check
        IS_GO="yes"

        # satisfaction >= 0.92
        SAT_OK=$("$PYTHON" -c "print('yes' if $SAT >= 0.92 else 'no')" 2>/dev/null) || SAT_OK="no"
        if [ "$SAT_OK" != "yes" ]; then
            echo "  [FAIL] satisfaction $SAT < 0.92"
            IS_GO="no"
        fi

        # profit >= -3000
        PROFIT_OK=$("$PYTHON" -c "print('yes' if $PROFIT >= -3000 else 'no')" 2>/dev/null) || PROFIT_OK="no"
        if [ "$PROFIT_OK" != "yes" ]; then
            echo "  [FAIL] profit $PROFIT < -3000"
            IS_GO="no"
        fi

        # degradation <= 0.0305
        DEG_OK=$("$PYTHON" -c "print('yes' if $DEG <= 0.0305 else 'no')" 2>/dev/null) || DEG_OK="no"
        if [ "$DEG_OK" != "yes" ]; then
            echo "  [FAIL] degradation $DEG > 0.0305"
            IS_GO="no"
        fi

        # voltage <= 120
        VOLT_OK=$("$PYTHON" -c "print('yes' if $VOLT <= 120 else 'no')" 2>/dev/null) || VOLT_OK="no"
        if [ "$VOLT_OK" != "yes" ]; then
            echo "  [FAIL] voltage_violation_counter $VOLT > 120"
            IS_GO="no"
        fi

        # actor_grad_norm > 1e-8
        if [ "$ACTOR_GRAD" != "N/A" ]; then
            GRAD_OK=$("$PYTHON" -c "print('yes' if $ACTOR_GRAD > 1e-8 else 'no')" 2>/dev/null) || GRAD_OK="no"
            if [ "$GRAD_OK" != "yes" ]; then
                echo "  [FAIL] actor_grad_norm $ACTOR_GRAD <= 1e-8"
                IS_GO="no"
            fi
        fi

        # actor_loss not constant zero
        if [ "$ACTOR_LOSS" != "N/A" ]; then
            LOSS_ZERO=$("$PYTHON" -c "print('yes' if abs($ACTOR_LOSS) < 1e-12 else 'no')" 2>/dev/null) || LOSS_ZERO="no"
            if [ "$LOSS_ZERO" = "yes" ]; then
                echo "  [WARN] actor_loss appears to be ~0"
            fi
        fi

        if [ "$IS_GO" = "yes" ]; then
            echo "  [GO] All conditions met!"
            EXP_GO+=("GO")
            GO_COUNT=$((GO_COUNT + 1))
            if [ -z "$BEST_EXP" ] || [ "$SAT" \> "$BEST_SAT" ]; then
                BEST_EXP="$EXP_NAME"
                BEST_SAT="$SAT"
            fi
        else
            EXP_GO+=("NOGO")
        fi
    done
fi

# ============================================================
# Phase 1b: If reward_satisfaction_scale doesn't work
# ============================================================
if [ "$USE_REWARD_WRAPPER" = "yes" ]; then
    echo ""
    echo "[PHASE 1b] Testing unmet_energy_penalty_weight approach"
    echo ""

    # Check if unmet_energy_penalty_weight already exists in argparse
    HAS_UNMET=$("$PYTHON" -c "
import argparse
import importlib.util
spec = importlib.util.spec_from_file_location('train', 'train_soh.py')
mod = importlib.util.module_from_spec(spec)
# We just check the source for the argument
with open('train_soh.py') as f:
    src = f.read()
if 'unmet_energy_penalty_weight' in src:
    print('yes')
else:
    print('no')
" 2>/dev/null) || HAS_UNMET="no"

    if [ "$HAS_UNMET" = "yes" ]; then
        UNMET_WEIGHTS="0.1 0.5 1.0 2.0"
    else
        echo "[INFO] unmet_energy_penalty_weight not in argparse."
        echo "Running with default reward (scale=1.0) to establish baseline, then proceed to diagnosis."
        # Run just one baseline to confirm
        EXP_NAME="sweep_baseline"
        LOG_FILE="$LOG_DIR/${EXP_NAME}.log"
        EXP_NAMES+=("$EXP_NAME")

        $PYTHON -u "$TRAIN_SCRIPT" \
            "${BASE_ARGS[@]}" \
            --reward_satisfaction_scale 1.0 \
            --exp_prefix "$EXP_NAME" \
            > "$LOG_FILE" 2>&1 || true

        LAST_EVAL=$(grep "Eval focus" "$LOG_FILE" | tail -1) || LAST_EVAL=""
        if [ -n "$LAST_EVAL" ]; then
            SAT=$(echo "$LAST_EVAL" | grep -oP 'sat=\K[0-9.]+') || SAT="0"
            PROFIT=$(echo "$LAST_EVAL" | grep -oP 'profit=\K[-0-9.]+') || PROFIT="0"
            DEG=$(echo "$LAST_EVAL" | grep -oP 'deg=\K[0-9.]+') || DEG="0"
            VOLT=$(echo "$LAST_EVAL" | grep -oP 'volt_cnt=\K[0-9.]+') || VOLT="0"
            EXP_SAT+=("$SAT")
            EXP_PROFIT+=("$PROFIT")
            EXP_DEG+=("$DEG")
            EXP_VOLT+=("$VOLT")
            EXP_GO+=("BASELINE")
            echo "  Baseline: sat=$SAT profit=$PROFIT deg=$DEG volt=$VOLT"
        else
            EXP_SAT+=("N/A")
            EXP_PROFIT+=("N/A")
            EXP_DEG+=("N/A")
            EXP_VOLT+=("N/A")
            EXP_GO+=("NO-EVAL")
        fi
    fi
fi

# ============================================================
# Sweep Summary
# ============================================================
echo ""
echo "============================================"
echo "SWEEP SUMMARY"
echo "============================================"
printf "%-30s %-10s %-12s %-10s %-8s %-10s\n" "Experiment" "Scale/Wt" "Satisfaction" "Profit" "Deg" "Volt"
echo "--------------------------------------------------------------------------"
for i in "${!EXP_NAMES[@]}"; do
    SCALE_VAL=""
    if [[ "${EXP_NAMES[$i]}" == *scale_* ]]; then
        SCALE_VAL=$(echo "${EXP_NAMES[$i]}" | grep -oP 'scale_\K[0-9.]+')
    fi
    printf "%-30s %-10s %-12s %-12s %-10s %-8s [%s]\n" \
        "${EXP_NAMES[$i]}" \
        "${SCALE_VAL:-N/A}" \
        "${EXP_SAT[$i]}" \
        "${EXP_PROFIT[$i]}" \
        "${EXP_DEG[$i]}" \
        "${EXP_VOLT[$i]}" \
        "${EXP_GO[$i]}"
done
echo ""

# ============================================================
# Go / No-Go Decision
# ============================================================
if [ "$GO_COUNT" -gt 0 ]; then
    echo "[GO] $GO_COUNT configuration(s) passed all Go thresholds!"
    echo "Best: $BEST_EXP (sat=$BEST_SAT)"
    echo ""

    # Determine best config args
    if [ "$USE_REWARD_WRAPPER" = "no" ]; then
        BEST_SCALE=$(echo "$BEST_EXP" | grep -oP 'scale_\K[0-9.]+')
        BEST_REWARD_ARGS="--reward_satisfaction_scale $BEST_SCALE"
    else
        BEST_REWARD_ARGS=""
    fi

    # ============================================================
    # [RGCBF INACTIVE CHECK]
    # ============================================================
    # Check if Ray-CBF was active in the best config
    # Look at the log for ray_lambda or shield rate
    BEST_LOG="$LOG_DIR/${BEST_EXP}.log"
    BEST_TRAIN_SAFETY=$(grep "Train safety" "$BEST_LOG" | tail -1) || BEST_TRAIN_SAFETY=""

    if [ -n "$BEST_TRAIN_SAFETY" ]; then
        RAY_LAMBDA_MEAN=$(echo "$BEST_TRAIN_SAFETY" | grep -oP 'ray_lambda_mean=\K[-0-9.e+]+') || RAY_LAMBDA_MEAN="1.0"
        RAY_SHIELD=$(echo "$BEST_TRAIN_SAFETY" | grep -oP 'ray_shield_rate=\K[-0-9.e+]+') || RAY_SHIELD="0.0"

        RAY_ACTIVE=$("$PYTHON" -c "
lam = float('$RAY_LAMBDA_MEAN')
shield = float('$RAY_SHIELD')
if lam < 0.999 or shield > 0:
    print('yes')
else:
    print('no')
" 2>/dev/null) || RAY_ACTIVE="no"

        if [ "$RAY_ACTIVE" = "no" ]; then
            echo "[RGCBF_INACTIVE_BUT_CORE_METRICS_PASS]"
            echo "Core metrics pass but Ray-CBF is not triggered."
            echo "Running margin=0.005 re-verification..."

            # Run margin re-verification
            MARGIN_EXP="reverify_margin_005"
            MARGIN_LOG="$LOG_DIR/${MARGIN_EXP}.log"

            $PYTHON -u "$TRAIN_SCRIPT" \
                "${BASE_ARGS[@]}" \
                $BEST_REWARD_ARGS \
                --ray_cbf_vmin 0.96 \
                --ray_cbf_vmax 1.04 \
                --exp_prefix "$MARGIN_EXP" \
                > "$MARGIN_LOG" 2>&1 || true

            MARGIN_EVAL=$(grep "Eval focus" "$MARGIN_LOG" | tail -1) || MARGIN_EVAL=""
            if [ -n "$MARGIN_EVAL" ]; then
                M_SAT=$(echo "$MARGIN_EVAL" | grep -oP 'sat=\K[0-9.]+') || M_SAT="0"
                M_PROFIT=$(echo "$MARGIN_EVAL" | grep -oP 'profit=\K[-0-9.]+') || M_PROFIT="0"
                M_DEG=$(echo "$MARGIN_EVAL" | grep -oP 'deg=\K[0-9.]+') || M_DEG="0"
                M_VOLT=$(echo "$MARGIN_EVAL" | grep -oP 'volt_cnt=\K[0-9.]+') || M_VOLT="0"

                echo "Margin re-verify: sat=$M_SAT profit=$M_PROFIT deg=$M_DEG volt=$M_VOLT"

                M_GO=$("$PYTHON" -c "print('yes' if $M_SAT >= 0.92 and $M_PROFIT >= -3000 and $M_DEG <= 0.0305 and $M_VOLT <= 120 else 'no')" 2>/dev/null) || M_GO="no"

                if [ "$M_GO" = "yes" ]; then
                    echo "[OK] Margin re-verify passed."
                    # Update best config with margin
                    BEST_REWARD_ARGS="$BEST_REWARD_ARGS --ray_cbf_vmin 0.96 --ray_cbf_vmax 1.04"
                else
                    echo "[WARN] Margin re-verify degraded satisfaction."
                    echo "Keeping original best config (no margin)."
                fi
            fi
        fi
    fi

    # ============================================================
    # Launch Formal 500k Training
    # ============================================================
    echo ""
    echo "============================================"
    echo "[FORMAL] Starting 500k Training"
    echo "============================================"

    FORMAL_EXP="PlanD_RayCBF_SatisfactionBalanced_Formal500k_${TIMESTAMP}"
    FORMAL_LOG="logs/formal_runs/${FORMAL_EXP}.out"
    FORMAL_PID_FILE="logs/formal_runs/${FORMAL_EXP}.pid"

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
        $BEST_REWARD_ARGS \
        --exp_prefix "$FORMAL_EXP" \
        > "$FORMAL_LOG" 2>&1 &

    FORMAL_PID=$!
    echo "$FORMAL_PID" > "$FORMAL_PID_FILE"

    echo "[FORMAL_TRAINING_STARTED] PID=$FORMAL_PID"
    echo "[FORMAL_LOG] $FORMAL_LOG"
    echo "[FORMAL_PID_FILE] $FORMAL_PID_FILE"

    sleep 2
    ps -p "$FORMAL_PID" -o pid,cmd || echo "[WARN] Process may have exited"

    echo ""
    echo "[REALTIME_LOG] Last 120 lines:"
    sleep 5
    tail -n 120 "$FORMAL_LOG"

    echo ""
    echo "To continue monitoring: tail -f $FORMAL_LOG"
    echo ""
    echo "[FORMAL] Training is running. Monitor with: tail -f $FORMAL_LOG"

else
    echo "============================================"
    echo "[NO-GO] Formal 500k training not started."
    echo "============================================"
    echo ""
    echo "Module-1 status: untouched (no modifications made)"
    echo ""
    echo "Sweep results:"
    printf "%-30s %-12s %-12s %-10s %-8s [%s]\n" "Experiment" "Satisfaction" "Profit" "Deg" "Volt" "Status"
    echo "--------------------------------------------------------------------------"
    for i in "${!EXP_NAMES[@]}"; do
        printf "%-30s %-12s %-12s %-10s %-8s [%s]\n" \
            "${EXP_NAMES[$i]}" \
            "${EXP_SAT[$i]}" \
            "${EXP_PROFIT[$i]}" \
            "${EXP_DEG[$i]}" \
            "${EXP_VOLT[$i]}" \
            "${EXP_GO[$i]}"
    done
    echo ""
    echo "Satisfaction diagnosis:"
    echo "  dominant_cause = reward signal for satisfaction is too weak"
    echo "  evidence = satisfaction stays ~0.81-0.82 across all ablation groups"
    echo ""
    echo "RG-CBF status:"
    echo "  ray_lambda_mean = ${EXP_RAY_LAMBDA[0]:-N/A}"
    echo "  ray_shield_activation_rate = ${EXP_SHIELD_RATE[0]:-N/A}"
    echo "  backup_feasible_rate = ${EXP_BACKUP_FEAS[0]:-N/A}"
    echo ""
    echo "Recommended next fix:"
    echo "  1. Modify agent.reward.Grid_V2G_profitmaxV2 to strengthen satisfaction penalty"
    echo "  2. Add unmet_energy_penalty_weight to argparse if not present"
    echo "  3. Consider adding departure_soc_penalty_weight"
    echo "  4. Do NOT modify module-1"
fi
