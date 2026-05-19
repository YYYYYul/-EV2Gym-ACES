"""Run 100k exploratory training: NoM2 and Full improved TD3."""
import os, sys, subprocess
from datetime import datetime

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)
sys.path.insert(0, project_root)

PYTHON = r"D:\Ksoftware\anaconda3\envs\ev2gym\python.exe"
LOG_DIR = os.path.join(project_root, "logs", "improved_100k")
os.makedirs(LOG_DIR, exist_ok=True)

BASE = [
    "--policy", "td3", "--device", "cpu", "--seed", "42",
    "--config", "v2g_grid_150_300.yaml", "--scenario", "grid_v2g_profitmax",
    "--max_timesteps", "100000", "--start_timesteps", "10000",
    "--eval_freq", "10000", "--eval_episodes", "5",
    "--enable_qp_guard", "0", "--enable_baseline_voltage_gate", "0",
    "--disable_development_mode",
]

configs = [
    {
        "name": "ImprovedTD3_NoM2",
        "args": ["--enable_ray_cbf", "0"],
    },
    {
        "name": "ImprovedTD3_Full",
        "args": [
            "--enable_ray_cbf", "1",
            "--ray_cbf_vmin", "0.95", "--ray_cbf_vmax", "1.05", "--ray_cbf_tau", "0.99",
            "--ray_cbf_topk_buses", "25", "--ray_cbf_active_constraint_ratio", "0.8",
            "--ray_cbf_repair_strength", "0.1", "--ray_cbf_repair_clip", "0.3",
        ],
    },
]

for cfg in configs:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp = f"{cfg['name']}_{ts}"
    logf = os.path.join(LOG_DIR, f"{exp}.out")

    print(f"\n{'='*80}")
    print(f"[100K_EXPLORATORY] Starting: {cfg['name']}")
    print(f"  Log: {logf}")
    print(f"  Time: {datetime.now().strftime('%H:%M:%S')}")
    print(f"{'='*80}")

    cmd = [PYTHON, "-u", "train_soh.py"] + BASE + cfg["args"] + ["--exp_prefix", exp]
    env = os.environ.copy()
    env["WANDB_MODE"] = "offline"

    with open(logf, "w", encoding="utf-8") as f:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, env=env, cwd=project_root)
        for line in proc.stdout:
            f.write(line)
            f.flush()
            # Print eval snapshots
            if any(kw in line for kw in ["Eval focus", "Eval reward", "Train repair",
                                          "Evaluation over", "Total T: 100000"]):
                print(f"  [{cfg['name']}] {line.strip()}")
            # Progress indicator
            if "Total T:" in line:
                parts = line.strip().split()
                t_val = parts[2] if len(parts) > 2 else "?"
                try:
                    t_int = int(t_val)
                    if t_int % 30000 == 0:
                        print(f"  [{cfg['name']}] Progress: T={t_int}")
                except:
                    pass
    proc.wait()
    print(f"\n[{cfg['name']}] COMPLETED at {datetime.now().strftime('%H:%M:%S')}")

print("\n[DONE] Both 100k runs completed.")
