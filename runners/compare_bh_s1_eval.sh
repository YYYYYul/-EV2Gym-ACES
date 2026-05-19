#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

EVAL_SCRIPT="evaluator_soh.py"
BACKUP_SCRIPT="${EVAL_SCRIPT}.bak.compare"

BH_ALGO="td3_bh_3m_s0-985440"
S1_ALGO="td3_base_s1-240891"
TEST_CYCLES="${1:-25}"

if [[ ! -f "$EVAL_SCRIPT" ]]; then
  echo "[ERROR] Cannot find $EVAL_SCRIPT under $ROOT_DIR"
  exit 1
fi

cp "$EVAL_SCRIPT" "$BACKUP_SCRIPT"
restore_script() {
  if [[ -f "$BACKUP_SCRIPT" ]]; then
    mv "$BACKUP_SCRIPT" "$EVAL_SCRIPT"
  fi
}
trap restore_script EXIT

set_eval_targets() {
  local algo_name="$1"
  python - <<PY
from pathlib import Path
import re

p = Path("$EVAL_SCRIPT")
text = p.read_text(encoding="utf-8")
algo_name = "$algo_name"
test_cycles = int("$TEST_CYCLES")

text = re.sub(r"n_test_cycles\s*=\s*\d+", f"n_test_cycles = {test_cycles}", text, count=1)
text = re.sub(r'algorithms\s*=\s*\[\s*"[^"]+"', f'algorithms = [\n\n        "{algo_name}"', text, count=1)

p.write_text(text, encoding="utf-8")
print(f"[INFO] Set algorithm={algo_name}, n_test_cycles={test_cycles}")
PY
}

run_eval_and_capture_dir() {
  local before after newest
  before="$(mktemp)"
  after="$(mktemp)"

  find results -maxdepth 1 -type d -name 'eval_*' | sort > "$before" || true

  # Send evaluator logs to stderr so command substitution captures only the path.
  python "$EVAL_SCRIPT" >&2

  find results -maxdepth 1 -type d -name 'eval_*' | sort > "$after" || true

  newest="$(comm -13 "$before" "$after" | tail -n 1 || true)"

  if [[ -z "$newest" ]]; then
    newest="$(ls -dt results/eval_* 2>/dev/null | head -n 1 || true)"
  fi

  rm -f "$before" "$after"

  if [[ -z "$newest" ]]; then
    echo "[ERROR] Could not locate evaluation output directory."
    exit 1
  fi

  # Print only the directory path on stdout for reliable variable capture.
  echo "$newest"
}

echo "[STEP 1/4] Evaluate BH model: $BH_ALGO"
set_eval_targets "$BH_ALGO"
BH_DIR="$(run_eval_and_capture_dir)"
echo "[INFO] BH results directory: $BH_DIR"

echo "[STEP 2/4] Evaluate S1 baseline model: $S1_ALGO"
set_eval_targets "$S1_ALGO"
S1_DIR="$(run_eval_and_capture_dir)"
echo "[INFO] S1 results directory: $S1_DIR"

echo "[STEP 3/4] Compare key metrics (mean across cycles)"
python - <<PY
import pandas as pd
from pathlib import Path

bh_path = Path("$BH_DIR") / "data.csv"
s1_path = Path("$S1_DIR") / "data.csv"

if not bh_path.exists() or not s1_path.exists():
    raise SystemExit(f"[ERROR] Missing data.csv. BH={bh_path.exists()} S1={s1_path.exists()}")

bh = pd.read_csv(bh_path)
s1 = pd.read_csv(s1_path)

cols = [
    "total_reward",
    "total_reward_raw",
    "total_reward_shaped",
    "total_profits",
    "average_user_satisfaction",
    "voltage_violation",
    "voltage_violation_counter",
    "bh_penalty_total",
    "bh_block_rate",
]


def summary(df, name):
    out = {}
    for c in cols:
        if c in df.columns:
            out[c] = df[c].mean()
    return pd.Series(out, name=name)

res = pd.concat([summary(bh, "BH"), summary(s1, "S1")], axis=1)
print("\n=== Mean Metrics ===")
print(res)
print("\n=== Delta (BH - S1) ===")
print(res["BH"] - res["S1"])
PY

echo "[STEP 4/4] Done"
echo "[INFO] BH dir: $BH_DIR"
echo "[INFO] S1 dir: $S1_DIR"
echo "[INFO] Original $EVAL_SCRIPT has been restored."
