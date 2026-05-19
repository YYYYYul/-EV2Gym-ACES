"""Run aligned voltage baselines: No Ray-CBF vs Default Ray-CBF, 5000 steps."""
import os, sys, subprocess, re
from datetime import datetime

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

PYTHON = r"D:\Ksoftware\anaconda3\envs\ev2gym\python.exe"
LOG_DIR = os.path.join(project_root, "logs", "voltage_baselines")
os.makedirs(LOG_DIR, exist_ok=True)

BASE_ARGS = [
    "--policy", "td3",
    "--device", "cpu",
    "--seed", "42",
    "--config", "v2g_grid_150_300.yaml",
    "--scenario", "grid_v2g_profitmax",
    "--max_timesteps", "5000",
    "--start_timesteps", "1000",
    "--eval_freq", "1000",
    "--eval_episodes", "5",
    "--enable_baseline_voltage_gate", "0",
    "--reward_satisfaction_scale", "1.0",
    "--disable_development_mode",
]

CONFIGS = [
    {"name": "NoRayCBF", "args": ["--enable_ray_cbf", "0", "--enable_qp_guard", "0"]},
    {"name": "DefaultRayCBF", "args": ["--enable_ray_cbf", "1", "--enable_qp_guard", "0", "--ray_cbf_vmin", "0.95", "--ray_cbf_vmax", "1.05", "--ray_cbf_tau", "0.99"]},
    {"name": "TightRayCBF", "args": ["--enable_ray_cbf", "1", "--enable_qp_guard", "0", "--ray_cbf_vmin", "0.96", "--ray_cbf_vmax", "1.04", "--ray_cbf_tau", "0.99"]},
]

results = []

for cfg in CONFIGS:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"VoltBL_{cfg['name']}_{ts}"
    log_file = os.path.join(LOG_DIR, f"{exp_name}.out")

    print(f"\n{'='*60}")
    print(f"Running: {cfg['name']}")
    print(f"{'='*60}")

    cmd = [PYTHON, "-u", "train_soh.py"] + BASE_ARGS + cfg["args"] + ["--exp_prefix", exp_name]
    env = os.environ.copy()
    env["WANDB_MODE"] = "offline"

    with open(log_file, "w", encoding="utf-8") as f:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=project_root)
        for line in proc.stdout:
            f.write(line)
            if any(kw in line for kw in ["Eval focus", "SAT_DIAG", "Train snap", "Train safe"]):
                print("  " + line.strip())
    proc.wait()

    # Parse results
    last_eval = ""; last_sat_diag = ""; last_safety = ""
    with open(log_file, "r", encoding="utf-8") as f:
        for line in f:
            if "Eval focus |" in line: last_eval = line.strip()
            if "SAT_DIAG |" in line: last_sat_diag = line.strip()
            if "Train safety |" in line: last_safety = line.strip()

    def extract(line, key):
        m = re.search(rf'{key}=([-0-9.e+]+)', line)
        return float(m.group(1)) if m else 0.0

    sat = extract(last_eval, "sat")
    profit = extract(last_eval, "profit")
    deg = extract(last_eval, "deg")
    volt = extract(last_eval, "env_volt_cnt")
    ray_lambda = extract(last_safety, "ray_lambda_mean")
    ray_shield = extract(last_safety, "ray_shield_rate")
    backup_feas = extract(last_safety, "ray_backup_feasible_rate")

    # Compute normalized voltage rate
    nodes = 34; steps = 300; samples_per_ep = nodes * steps
    volt_rate = volt / samples_per_ep * 100

    result = {
        "name": cfg["name"], "sat": sat, "profit": profit, "deg": deg,
        "volt_raw": volt, "volt_per_ep": volt,
        "volt_per_step": volt/steps, "volt_rate_pct": volt_rate,
        "ray_lambda": ray_lambda, "ray_shield": ray_shield, "backup_feas": backup_feas
    }
    results.append(result)

    print(f"\n  {cfg['name']}: sat={sat:.4f} profit={profit:.2f} deg={deg:.6f} volt={volt:.2f} rate={volt_rate:.3f}% ray_lambda={ray_lambda:.4f} shield={ray_shield:.4f}")

# Summary
print(f"\n{'='*80}")
print("[ALIGNED_VOLTAGE_BASELINE]")
print(f"seed=42 eval_episodes=5 steps=5000 nodes=34 steps_per_ep=300")
print(f"{'Name':<20} {'sat':<8} {'profit':<10} {'deg':<10} {'volt(counter)':<14} {'per_step':<10} {'rate%':<8} {'ray_lambda':<12} {'shield%':<10}")
print("-" * 110)
for r in results:
    print(f"{r['name']:<20} {r['sat']:<8.4f} {r['profit']:<10.2f} {r['deg']:<10.6f} {r['volt_raw']:<14.2f} {r['volt_per_step']:<10.2f} {r['volt_rate_pct']:<8.3f} {r['ray_lambda']:<12.4f} {r['ray_shield']*100:<10.2f}")
