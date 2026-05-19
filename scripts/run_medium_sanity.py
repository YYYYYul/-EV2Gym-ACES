"""Run medium sanity tests: 20k steps with scale 1.0, 10.0, 20.0"""
import os
import sys
import subprocess
import re
from datetime import datetime

# Ensure project root in path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

PYTHON = r"D:\Ksoftware\anaconda3\envs\ev2gym\python.exe"
LOG_DIR = os.path.join(project_root, "logs", "medium_sanity")
os.makedirs(LOG_DIR, exist_ok=True)

BASE_ARGS = [
    "--policy", "td3",
    "--device", "cpu",
    "--seed", "42",
    "--config", "v2g_grid_150_300.yaml",
    "--scenario", "grid_v2g_profitmax",
    "--max_timesteps", "20000",
    "--start_timesteps", "1000",
    "--eval_freq", "5000",
    "--eval_episodes", "5",
    "--enable_ray_cbf", "1",
    "--enable_qp_guard", "0",
    "--ray_cbf_vmin", "0.95",
    "--ray_cbf_vmax", "1.05",
    "--ray_cbf_tau", "0.99",
    "--enable_baseline_voltage_gate", "0",
    "--disable_development_mode",
]

SCALES = [1.0, 10.0, 20.0]

results = []

for scale in SCALES:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"MediumSanity_SatScale_{scale}_20k_{ts}"
    log_file = os.path.join(LOG_DIR, f"{exp_name}.out")

    print(f"\n{'='*70}")
    print(f"Running: {exp_name} (scale={scale})")
    print(f"{'='*70}")

    cmd = [PYTHON, "-u", "train_soh.py"] + BASE_ARGS + [
        "--reward_satisfaction_scale", str(scale),
        "--exp_prefix", exp_name,
    ]

    env = os.environ.copy()
    env["WANDB_MODE"] = "offline"

    with open(log_file, "w", encoding="utf-8") as f:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            cwd=project_root,
        )
        for line in proc.stdout:
            f.write(line)
            f.flush()
            if any(kw in line for kw in ["Eval focus", "SAT_DIAG", "Train snapshot", "Train safety", "Total T:"]):
                print(line, end="")

    proc.wait()
    print(f"\n\nLog: {log_file}")

    # Parse results
    last_eval = ""
    last_sat_diag = ""
    last_train_snap = ""
    last_train_safety = ""

    with open(log_file, "r", encoding="utf-8") as f:
        for line in f:
            if "Eval focus |" in line:
                last_eval = line.strip()
            if "SAT_DIAG |" in line:
                last_sat_diag = line.strip()
            if "Train snapshot |" in line:
                last_train_snap = line.strip()
            if "Train safety |" in line:
                last_train_safety = line.strip()

    def extract(line, key):
        m = re.search(rf'{key}=([-0-9.e+]+)', line)
        return m.group(1) if m else "N/A"

    sat = extract(last_eval, "sat")
    profit = extract(last_eval, "profit")
    deg = extract(last_eval, "deg")
    volt = extract(last_eval, "env_volt_cnt")
    actor_loss = extract(last_train_snap, "actor_loss")
    critic_loss = extract(last_train_snap, "critic_loss")
    actor_grad = extract(last_train_snap, "actor_grad_norm")
    critic_grad = extract(last_train_snap, "critic_grad_norm")
    ray_lambda = extract(last_train_safety, "ray_lambda_mean")
    ray_shield = extract(last_train_safety, "ray_shield_rate")
    backup_feas = extract(last_train_safety, "ray_backup_feasible_rate")

    # Check NaN/Inf in log
    nan_inf_found = False
    with open(log_file, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if re.search(r'actor_loss=nan|critic_loss=nan|actor_loss=inf|critic_loss=inf', stripped, re.IGNORECASE):
                nan_inf_found = True
                break

    # Go/No-Go
    go_checks = []
    try:
        go_checks.append(("sat >= 0.82", float(sat) >= 0.82))
        go_checks.append(("profit >= -3000", float(profit) >= -3000))
        go_checks.append(("deg <= 0.0305", float(deg) <= 0.0305))
        go_checks.append(("volt <= 120", float(volt) <= 120))
        go_checks.append(("actor_grad > 1e-8", float(actor_grad) > 1e-8))
        go_checks.append(("actor_loss != 0", abs(float(actor_loss)) > 1e-12 if actor_loss != "N/A" else False))
        go_checks.append(("critic_loss finite", critic_loss != "N/A"))
        go_checks.append(("no NaN/Inf", not nan_inf_found))
    except:
        go_checks.append(("parse_error", False))

    all_pass = all(v for _, v in go_checks)
    go_status = "GO" if all_pass else "NOGO"

    # Satisfaction level
    try:
        sat_f = float(sat)
        if sat_f >= 0.92: sat_level = "IDEAL"
        elif sat_f >= 0.90: sat_level = "STRONG"
        elif sat_f >= 0.82: sat_level = "PASS"
        elif sat_f >= 0.80: sat_level = "BORDERLINE"
        else: sat_level = "FAIL"
    except:
        sat_level = "N/A"

    result = {
        "exp": exp_name,
        "scale": scale,
        "sat": sat,
        "sat_level": sat_level,
        "profit": profit,
        "deg": deg,
        "volt": volt,
        "actor_loss": actor_loss,
        "critic_loss": critic_loss,
        "actor_grad": actor_grad,
        "critic_grad": critic_grad,
        "ray_lambda": ray_lambda,
        "ray_shield": ray_shield,
        "backup_feas": backup_feas,
        "nan_inf": nan_inf_found,
        "go": go_status,
        "checks": go_checks,
        "last_eval": last_eval,
        "last_sat_diag": last_sat_diag,
    }
    results.append(result)

    print(f"\n--- Result ---")
    for check_name, check_val in go_checks:
        status = "PASS" if check_val else "FAIL"
        print(f"  [{status}] {check_name}")
    print(f"  Satisfaction level: {sat_level}")
    print(f"  Ray-CBF active: {ray_lambda != 'N/A' and (float(ray_lambda) < 0.999 if ray_lambda != 'N/A' else False)}")
    print(f"  Overall: {go_status}")

# Summary table
print(f"\n{'='*70}")
print("MEDIUM SANITY SUMMARY (20k steps, eval_episodes=5)")
print(f"{'='*70}")
print(f"{'Scale':<6} {'Sat':<8} {'Level':<10} {'Profit':<10} {'Deg':<8} {'Volt':<6} {'aLoss':<10} {'cLoss':<10} {'aGrad':<10} {'Ray':<6} {'Go/No'}")
print("-" * 110)
for r in results:
    ray_active = "No"
    if r["ray_lambda"] != "N/A":
        try:
            if float(r["ray_lambda"]) < 0.999: ray_active = "Yes"
        except: pass
    print(f"{r['scale']:<6} {r['sat']:<8} {r['sat_level']:<10} {r['profit']:<10} {r['deg']:<8} {r['volt']:<6} {r['actor_loss']:<10} {r['critic_loss']:<10} {r['actor_grad']:<10} {ray_active:<6} {r['go']}")

# Check if any config passes
best_go = [r for r in results if r["go"] == "GO"]
if best_go:
    # Pick best by satisfaction
    best = max(best_go, key=lambda r: float(r["sat"]))
    print(f"\n[GO] Best config: scale={best['scale']} (sat={best['sat']}, profit={best['profit']})")
    print(f"Proceeding to 500k formal training...")
    print(f"BEST_SCALE={best['scale']}")
else:
    print(f"\n[NO-GO] No configuration passed all Go thresholds.")
    print("Reasons:")
    for r in results:
        failed = [name for name, val in r["checks"] if not val]
        print(f"  scale={r['scale']}: {', '.join(failed)}")
