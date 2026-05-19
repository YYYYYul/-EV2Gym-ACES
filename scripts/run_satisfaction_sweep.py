"""Run satisfaction sweep locally. Execute in project root directory."""
import os
import sys
import subprocess
import time
import re
from datetime import datetime

# Ensure project root in path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

PYTHON = r"D:\Ksoftware\anaconda3\envs\ev2gym\python.exe"
LOG_DIR = os.path.join(project_root, "logs", "local_sweeps")
os.makedirs(LOG_DIR, exist_ok=True)

BASE_ARGS = [
    "--policy", "td3",
    "--device", "cpu",  # no CUDA on this machine
    "--seed", "42",
    "--config", "v2g_grid_150_300.yaml",
    "--scenario", "grid_v2g_profitmax",
    "--max_timesteps", "5000",
    "--start_timesteps", "1000",
    "--eval_freq", "1000",
    "--eval_episodes", "1",
    "--enable_ray_cbf", "1",
    "--enable_qp_guard", "0",
    "--ray_cbf_vmin", "0.95",
    "--ray_cbf_vmax", "1.05",
    "--ray_cbf_tau", "0.99",
    "--enable_baseline_voltage_gate", "0",
    "--disable_development_mode",
]

SCALES = [1.0, 1.5, 2.0, 3.0]

results = []

for scale in SCALES:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"LocalSweep_SatScale_{scale}_{ts}"
    log_file = os.path.join(LOG_DIR, f"{exp_name}.out")

    print(f"\n{'='*60}")
    print(f"Running: {exp_name} (scale={scale})")
    print(f"{'='*60}")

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
            # Print key lines to console
            if any(kw in line for kw in ["Eval focus", "SAT_DIAG", "Train snapshot", "Total T:"]):
                print(line, end="")

    proc.wait()
    print(f"\nLog saved to: {log_file}")

    # Parse results from log
    last_eval = ""
    last_sat_diag = ""
    last_train_snap = ""

    with open(log_file, "r", encoding="utf-8") as f:
        for line in f:
            if "Eval focus |" in line:
                last_eval = line.strip()
            if "SAT_DIAG |" in line:
                last_sat_diag = line.strip()
            if "Train snapshot |" in line:
                last_train_snap = line.strip()

    # Extract metrics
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

    # Check Ray-CBF status
    ray_active = False
    if last_train_snap:
        ray_lambda = extract(last_train_snap, "ray_lambda_mean")
        ray_shield = extract(last_train_snap, "ray_shield_rate")
        try:
            if float(ray_lambda) < 0.999 or float(ray_shield) > 0:
                ray_active = True
        except:
            pass

    results.append({
        "exp": exp_name,
        "scale": scale,
        "sat": sat,
        "profit": profit,
        "deg": deg,
        "volt": volt,
        "actor_loss": actor_loss,
        "critic_loss": critic_loss,
        "actor_grad": actor_grad,
        "ray_active": ray_active,
    })

    print(f"\n  Result: sat={sat} profit={profit} deg={deg} volt={volt}")
    print(f"  actor_loss={actor_loss} critic_loss={critic_loss} actor_grad={actor_grad}")
    print(f"  Ray-CBF active: {ray_active}")

# Summary table
print(f"\n{'='*60}")
print("SWEEP SUMMARY")
print(f"{'='*60}")
print(f"{'Experiment':<45} {'Scale':<6} {'Sat':<8} {'Profit':<10} {'Deg':<8} {'Volt':<6} {'Go/No'}")
print("-" * 100)
for r in results:
    go = "GO" if (
        float(r["sat"]) >= 0.92 and
        float(r["profit"]) >= -3000 and
        float(r["deg"]) <= 0.0305 and
        float(r["volt"]) <= 120
    ) else "NOGO"
    print(f"{r['exp']:<45} {r['scale']:<6} {r['sat']:<8} {r['profit']:<10} {r['deg']:<8} {r['volt']:<6} {go}")
