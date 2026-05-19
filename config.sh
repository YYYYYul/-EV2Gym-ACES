#!/usr/bin/env bash
set -euo pipefail

# ==============================
# 1) Global Environment
# ==============================
CONFIG_FILE="v2g_grid_150_300.yaml"
SCENARIO="grid_v2g_profitmax"
MAX_STEPS=1000000
EVAL_CYCLES=25

# ==============================
# 2) Algorithm Controls
# ==============================
POLICY="td3"
LR="3e-4"
DISABLE_DEVELOPMENT_MODE=true

# Python entrypoint (can be overridden, e.g. PYTHON_BIN=python3)
PYTHON_BIN="${PYTHON_BIN:-python}"

# Optional shared tags
GROUP_NAME="golden_ab"
SEED="${SEED:-0}"

# ==============================
# 3) Naming & Timestamp
# ==============================
TIMESTAMP="$(date +%Y%m%d_%H%M)"

build_common_train_args() {
  local exp_name="$1"
  local -a args=(
    --policy "${POLICY}"
    --config "${CONFIG_FILE}"
    --scenario "${SCENARIO}"
    --max_timesteps "${MAX_STEPS}"
    --eval_episodes "${EVAL_CYCLES}"
    --lr "${LR}"
    --seed "${SEED}"
    --group_name "${GROUP_NAME}"
    --name "${exp_name}"
    --exp_prefix "${exp_name}"
  )

  if [[ "${DISABLE_DEVELOPMENT_MODE}" == "true" ]]; then
    # argparse uses store_true, so this flag means "True"
    args+=(--disable_development_mode)
  fi

  printf '%s\n' "${args[@]}"
}

run_baseline_A() {
  local exp_name="A_baseline_${POLICY}_${TIMESTAMP}"
  mapfile -t common_args < <(build_common_train_args "${exp_name}")

  # Baseline A: all SOH controls disabled
  "${PYTHON_BIN}" train_soh.py \
    "${common_args[@]}" \
    --bh_reward_lambda 0.0
}

run_proposed_B() {
  local exp_name="B_proposed_${POLICY}_bh2p0_${TIMESTAMP}"
  local model_dir
  local model_name
  mapfile -t common_args < <(build_common_train_args "${exp_name}")

  # Proposed B (train): enable BH reward shaping, but NO shield in training
  "${PYTHON_BIN}" train_soh.py \
    "${common_args[@]}" \
    --enable_battery_health \
    --bh_reward_lambda 2.0 \
    --bh_deg_cost_per_kwh 0.1

  # train_soh.py appends a random numeric suffix to args.name for save directory
  model_dir="$(ls -dt ./saved_models/${exp_name}-*/ 2>/dev/null | head -n 1 || true)"
  if [[ -z "${model_dir}" ]]; then
    echo "[ERROR] Cannot locate saved model directory for prefix: ${exp_name}"
    exit 1
  fi
  model_name="${model_dir%/}"
  model_name="${model_name##*/}"

  # Proposed B (eval): explicit CLI control for shield and target model.
  # Train: no shield interception; Eval: shield interception enabled.
  "${PYTHON_BIN}" evaluator_soh.py \
    --config "${CONFIG_FILE}" \
    --n_test_cycles "${EVAL_CYCLES}" \
    --load_model "${model_name}" \
    --enable_battery_health \
    --bh_enable_shield \
    --bh_reward_lambda 2.0 \
    --bh_deg_cost_per_kwh 0.1
}

usage() {
  cat <<'EOF'
Usage:
  bash config.sh A    # run baseline A only
  bash config.sh B    # run proposed B only
  bash config.sh AB   # run A then B
EOF
}

main() {
  local mode="${1:-AB}"

  case "${mode}" in
    A|a)
      run_baseline_A
      ;;
    B|b)
      run_proposed_B
      ;;
    AB|ab|BA|ba)
      run_baseline_A
      run_proposed_B
      ;;
    *)
      usage
      exit 1
      ;;
  esac
}

main "$@"
