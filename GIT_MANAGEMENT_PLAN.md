# Git Version Management Plan for V2G Battery Health Project

> 制定日期: 2026-05-19
> 项目: EV2Gym — Decoupled Two-Module Framework (DTMF) for Degradation-Aware V2G Dispatch
> 当前状态: Git 未初始化, 基本模块已完成, 即将进入模块美化与正式实验阶段

---

## 1. Current Project Structure Analysis

### 1.1 目录总览与科研角色分类

```
项目根目录: EV2Gym_first_seconding/
├── agent/                    [核心代码] RL agent 组件 (reward, state, transition, loss)
├── algorithms/               [核心代码] RL 算法实现 (TD3, SAC, PPO, DDPG, SAPO, SHAC)
├── ev2gym/                   [核心代码] V2G 仿真环境
│   ├── data/                 [数据集]  电价/负荷/EV到达分布 CSV (~46MB)
│   ├── models/               [核心代码] EV/Grid/Charger/Transformer 模型
│   ├── rl_agent/             [核心代码] 环境内置 RL agent (reward, state, cost)
│   ├── utilities/            [核心代码] 工具函数 (arg_parser, loaders, utils)
│   ├── baselines/            [核心代码] Gurobi/MPC 基线方法
│   ├── scripts/              [测试脚本] 环境测试
│   └── visuals/              [核心代码] 可视化与绘图
├── scripts/                  [实验脚本] 调试、可行性测试、扫描脚本
├── runners/                  [运行脚本] 实验启动器与批量运行
├── config_files/             [配置文件] YAML 环境配置 (15个)
├── results_analysis/         [分析脚本] 结果后处理、绘图、指标表格
├── paper/                    [论文]     LaTeX 论文 (5章 + main.tex + abstract)
├── results/                  [实验结果] 评估输出目录 (~185MB)
├── replay/                   [仿真回放] 大规模回放数据 (~6.6GB)
├── saved_models/             [模型权重] 训练checkpoint (~100MB)
├── eval_models/              [评估模型] 评估用checkpoint (~18MB)
├── logs/                     [训练日志] 实时输出日志与 sweep 日志
├── eval_logs/                [评估日志] 评估过程日志
├── wandb/                    [训练追踪] Weights & Biases 离线运行记录 (~11GB)
├── train.py                  [核心代码] 主训练脚本 (原版)
├── train_soh.py              [核心代码] 主训练脚本 (DTMF增强版, ~172KB)
├── train_sb3.py              [实验代码] Stable-Baselines3 训练脚本
├── evaluator.py              [评估代码] 评估器 (原版)
├── evaluator_soh.py          [评估代码] 评估器 (增强版)
├── risk_aware_wrappers.py    [核心代码] Risk-aware 包装器
├── generalization.py         [实验代码] 泛化测试
├── batch_runner.py           [工具]     批量运行器
├── example.py                [示例]     使用示例
├── environment.yml           [环境配置] Conda 环境
├── requirements.txt          [环境配置] Pip 依赖
├── .gitignore                [Git配置]  已有基础 ignore (需大幅增强)
├── .vscode/                  [IDE配置]  VS Code 设置
└── README.md                 [文档]     项目说明
```

### 1.2 按文件类型分类

| 类别 | 路径 | 大小估计 | Git建议 |
|------|------|---------|---------|
| Python 核心代码 (.py) | `agent/`, `algorithms/`, `ev2gym/models/`, `ev2gym/rl_agent/`, `ev2gym/utilities/`, `ev2gym/baselines/`, `ev2gym/visuals/` | ~300KB | **Track** |
| 主训练/评估脚本 | `train.py`, `train_soh.py`, `evaluator.py`, `evaluator_soh.py`, `risk_aware_wrappers.py` | ~280KB | **Track** |
| 实验脚本 | `scripts/`, `runners/` | ~100KB | **Track** |
| 分析/绘图脚本 | `results_analysis/*.py` | ~100KB | **Track** |
| 配置文件 (YAML) | `config_files/`, `ev2gym/example_config_files/`, `*.yml`, `*.yaml` | ~80KB | **Track** |
| Shell 脚本 | `*.sh`, `config.sh` | ~50KB | **Track** |
| 环境文件 | `environment.yml`, `requirements.txt` | ~12KB | **Track** |
| 论文源文件 (.tex) | `paper/*.tex` | ~180KB | **Track** |
| 论文规划文档 (.md) | `paper/ABSTRACT_PLANNING_REPORT.md` | ~34KB | **Track** |
| README | `README.md` | ~10KB | **Track** |
| 数据集 (CSV) | `ev2gym/data/*.csv` | ~46MB | **External (DVC/Git LFS)** |
| 数据文件 (.pkl, .npy) | `ev2gym/data/*.pkl`, `ev2gym/data/*.npy` | ~29MB | **External (DVC/Git LFS)** |
| 仿真回放 (.pkl) | `replay/` | ~6.6GB | **Ignore** |
| 训练日志 (.log, .out) | `logs/`, `*.log` | ~4MB | **Ignore (small ones may track)** |
| W&B 离线数据 | `wandb/` | ~11GB | **Ignore** |
| 评估结果 | `results/` | ~185MB | **Ignore** |
| 模型 checkpoint | `saved_models/`, `eval_models/` | ~120MB | **Ignore** |
| Python 缓存 | `__pycache__/`, `*.pyc` | 忽略 | **Ignore** |
| LaTeX 编译产物 | `paper/*.aux`, `paper/*.log`, `paper/*.out`, `paper/*.pdf` | ~240KB | **Ignore** |
| IDE 配置 | `.vscode/` | ~1KB | **Track** |
| Claude 会话 | `.claude/` | 未知 | **Ignore** |
| Conda 环境 | `.conda/` | 未知 | **Ignore** |
| 虚拟环境 | `.venv/` | 未知 | **Ignore** |
| 备份文件 | `train_soh.py.bak_*` | ~71KB | **Ignore** |
| 空/桩文件 | `smoke_cpu.log`, `train_500k_final.log`, `tb.log` | 0-200B | **Ignore** |

---

## 2. File Classification: Track / Ignore / External Storage

### 2.1 必须提交到 Git (MUST TRACK)

这些文件是代码的核心资产，丢失后无法恢复项目功能：

```
# === 核心源代码 ===
agent/__init__.py
agent/loss_fn.py
agent/reward.py
agent/state.py
agent/transition_fn.py
agent/utils.py

algorithms/TD3.py
algorithms/pi_TD3.py
algorithms/pi_DDPG.py
algorithms/pi_ppo.py
algorithms/ppo.py
algorithms/reinforce.py
algorithms/sapo.py
algorithms/sapo_onpolicy.py
algorithms/shac.py
algorithms/shac_onpolicy.py
algorithms/utils.py
algorithms/SAC/model.py
algorithms/SAC/pi_SAC.py
algorithms/SAC/sac.py

ev2gym/__init__.py
ev2gym/models/ev.py
ev2gym/models/ev2gym_env.py
ev2gym/models/ev_charger.py
ev2gym/models/grid.py
ev2gym/models/replay.py
ev2gym/models/transformer.py
ev2gym/models/data_augment.py
ev2gym/rl_agent/reward.py
ev2gym/rl_agent/state.py
ev2gym/rl_agent/cost.py
ev2gym/utilities/arg_parser.py
ev2gym/utilities/loaders.py
ev2gym/utilities/utils.py
ev2gym/baselines/heuristics.py
ev2gym/baselines/profit_max.py
ev2gym/baselines/tracking_error.py
ev2gym/baselines/v2g_grid.py
ev2gym/baselines/mpc/V2GProfitMax.py
ev2gym/baselines/mpc/eMPC.py
ev2gym/baselines/mpc/eMPC_v2.py
ev2gym/baselines/mpc/mpc.py
ev2gym/baselines/mpc/ocmf_mpc.py
ev2gym/visuals/plots.py
ev2gym/visuals/evaluator_plot.py
ev2gym/visuals/render.py
ev2gym/scripts/test.py

# === 主训练与评估脚本 ===
train.py
train_soh.py
train_sb3.py
evaluator.py
evaluator_soh.py
risk_aware_wrappers.py
generalization.py
batch_runner.py
example.py
strict_compare_F.py

# === 实验与分析脚本 ===
scripts/*.py
scripts/*.sh
runners/*.py
runners/*.sh
results_analysis/*.py

# === 配置文件 ===
config_files/*.yaml
ev2gym/example_config_files/*.yaml
ev2gym/example_config_files/*.json

# === 环境与项目配置 ===
environment.yml
requirements.txt
ev2gym.yml
ev2gym_env.yml
config.sh
test_config.sh
test_config_B.sh
sweep_satisfaction.sh
sweep_satisfaction_extended.sh

# === 文档 ===
README.md

# === 论文源代码 ===
paper/*.tex
paper/ABSTRACT_PLANNING_REPORT.md

# === IDE 配置 ===
.vscode/settings.json

# === Git 配置 ===
.gitignore
```

### 2.2 可以提交到 Git (OPTIONAL TRACK)

小型结果文件、图表、实验记录（<1MB）：

```
# === 小型实验结果表格 (<1MB CSV) ===
results_analysis/*.csv        # 汇总结果表（如有）

# === 最终论文图表 (小型 PNG/PDF) ===
results_analysis/*.png        # 终版图表 (<500KB each)

# === 实验记录文档 ===
scripts/REPORT.md             # 实验过程记录
docs/experiment-log.md        # 实验日志模板 (待创建)
```

### 2.3 应该加入 .gitignore (MUST IGNORE)

```
# === Python 缓存 ===
__pycache__/
*.py[cod]
*.pyc

# === 训练输出（大文件/临时文件） ===
logs/
eval_logs/
*.log
*.out

# === 模型权重（大文件） ===
saved_models/
eval_models/
checkpoints/

# === 仿真回放（超大文件，6.6GB） ===
replay/

# === W&B 离线数据（超大文件，11GB） ===
wandb/

# === 评估结果（185MB，含子目录） ===
results/

# === 备份文件 ===
*.bak_*

# === LaTeX 编译产物 ===
paper/*.aux
paper/*.log
paper/*.out
paper/*.pdf
paper/*.synctex.gz
paper/*.fdb_latexmk
paper/*.fls

# === 环境 ===
.venv/
.conda/
env/
venv/

# === IDE ===
.idea/
*.swp
*.swo
*~

# === 临时/桩文件 ===
smoke_cpu.log
train_500k_final.log
tb.log
*.pid
model.ilp
run_tmp.sh
trajectories/
eval_replays/
slurm_logs/
.lprof/

# === Claude 会话 ===
.claude/

# === OS ===
.DS_Store
Thumbs.db
```

### 2.4 不适合直接用 Git 管理 (EXTERNAL STORAGE)

| 内容 | 路径 | 大小 | 推荐方案 |
|------|------|------|---------|
| 电价/负荷数据集 | `ev2gym/data/*.csv` | ~46MB | **Git LFS** 或 **DVC + 云存储** |
| 数据增强文件 | `ev2gym/data/augmentor.pkl` | ~28MB | **Git LFS** 或 **DVC** |
| 仿真回放数据 | `replay/` | ~6.6GB | **外部硬盘 / 云盘**；只保留最近3次的回放 |
| 模型 checkpoint | `saved_models/` | ~100MB | **外部硬盘 / 云盘**；仅保留代表性 checkpoint |
| W&B 离线数据 | `wandb/` | ~11GB | **W&B 云端同步后删除本地离线文件** |
| 评估结果 | `results/` | ~185MB | **外部硬盘 / 云盘**；仅保留最终论文使用的实验结果 |

**推荐方案细节**:
- **数据集 (CSV/pkl)**: 使用 Git LFS (若仓库 <2GB) 或 DVC + 远程存储 (S3/GCS/阿里云OSS)
- **Checkpoint**: 每个实验仅保留 best model + last model, 其余删除。代表性 checkpoint 压缩后存到外部硬盘
- **W&B**: 运行 `wandb sync` 同步到云端后删除 `wandb/` 本地目录
- **Replay**: 仅保留用于论文图表的回放，其余删除

---

## 3. Recommended .gitignore

以下是为本项目定制的新 `.gitignore`。**当前已有的 `.gitignore` 包含基础 Python rules（第1-160行），建议保留但添加以下 ML/RL/论文 专属规则**。

```gitignore
# ============================================================
# EV2Gym Project .gitignore
# ============================================================

# --- Python bytecode ---
__pycache__/
*.py[cod]
*$py.class

# --- Virtual environments ---
.venv/
.conda/
env/
venv/
ENV/

# --- IDE ---
.idea/
.vscode/
!.vscode/settings.json
*.swp
*.swo
*~

# --- OS files ---
.DS_Store
Thumbs.db

# ============================================================
# ML / RL Experiment Outputs
# ============================================================

# --- Training logs (all formats) ---
logs/
*.log
*.out

# --- Model checkpoints & saved models ---
saved_models/
eval_models/
checkpoints/
*.pt
*.pth
*.ckpt

# --- Simulation replays (extremely large .pkl files) ---
replay/

# --- W&B offline runs (sync to cloud, delete local) ---
wandb/

# --- Evaluation results (keep only paper-relevant ones) ---
results/

# --- Backup files ---
*.bak
*.bak_*

# --- Stub / smoke test artifacts ---
smoke_cpu.log
train_500k_final.log
tb.log
*.pid
model.ilp

# --- Temporary shell scripts ---
run_tmp.sh

# --- Trajectory dumps ---
trajectories/
eval_replays/

# --- Slurm / HPC logs ---
slurm_logs/

# --- Profiling ---
.lprof/

# ============================================================
# LaTeX / Paper Compilation Artifacts
# ============================================================
paper/*.aux
paper/*.log
paper/*.out
paper/*.pdf
paper/*.synctex.gz
paper/*.fdb_latexmk
paper/*.fls
paper/*.blg
paper/*.bbl
paper/*.toc
paper/*.lot
paper/*.lof

# ============================================================
# Claude / AI Assistant Sessions
# ============================================================
.claude/

# ============================================================
# Data files (use Git LFS or DVC instead)
# ============================================================
# Uncomment if NOT using Git LFS:
# ev2gym/data/*.csv
# ev2gym/data/*.pkl
# ev2gym/data/*.npy

# ============================================================
# Distribution / packaging
# ============================================================
build/
dist/
*.egg-info/
*.egg
```

**关于 `ev2gym/data/*.csv` 的处理建议**:
- 方案A (推荐): 使用 Git LFS 追踪数据文件。在 `.gitignore` 中**不** ignore data 文件，而是在 `git init` 后运行 `git lfs track "ev2gym/data/*.csv" "ev2gym/data/*.pkl" "ev2gym/data/*.npy"`
- 方案B: 直接在 `.gitignore` 中 ignore 所有 data 文件，数据集单独备份到外部硬盘/云盘

---

## 4. Branch Management Strategy

### 4.1 分支架构图

```
main (稳定分支，只接受 merge)
  │
  ├── develop (开发集成分支)
  │     │
  │     ├── feature/module-polish (模块美化与代码整理)
  │     ├── feature/config-cleanup (配置文件规范化)
  │     └── feature/code-documentation (代码注释与文档)
  │
  ├── exp/baseline-rerun (基线重跑实验)
  │
  ├── exp/comparison-experiments (对比实验)
  │     ├── exp/comparison/td3-baseline
  │     ├── exp/comparison/health-aware-reward
  │     ├── exp/comparison/action-masking
  │     └── exp/comparison/full-dtmf
  │
  ├── exp/ablation-experiments (消融实验)
  │     ├── exp/ablation/no-degradation-filter
  │     ├── exp/ablation/no-safety-projection
  │     ├── exp/ablation/no-constraint-selection
  │     └── exp/ablation/no-battery-module
  │
  └── paper/final-results (论文结果整理)
```

### 4.2 各分支详细说明

| 分支名 | 用途 | 基于哪个分支创建 | 何时创建 | 合并到哪 | 何时合并 |
|--------|------|-----------------|---------|---------|---------|
| `main` | 稳定发布分支，只包含经过验证的代码和结果 | — (初始) | git init 后立即 | — | — |
| `develop` | 日常开发集成分支 | `main` | git init 后立即 | `main` | 每个 feature 完成并验证后 |
| `feature/module-polish` | DA-BHF / TADSP 模块代码美化、重构、去冗余 | `develop` | 完成基本模块 → 开始美化前 | `develop` | 美化完成 + review |
| `feature/config-cleanup` | 配置文件整理、参数统一命名、默认值规范化 | `develop` | 与 module-polish 并行 | `develop` | 整理完成 |
| `feature/code-documentation` | 代码 docstring、类型注解、README 更新 | `develop` | 美化完成后 | `develop` | 文档完善后 |
| `exp/baseline-rerun` | 在新整理代码上重新运行纯 TD3 baseline | `develop` | 模块美化 merge 到 develop 后 | `develop` | baseline 结果确认后 |
| `exp/comparison-experiments` | 所有对比实验（含多个子分支） | `develop` | baseline 确认后 | `develop` | 全部对比实验完成 |
| `exp/ablation-experiments` | 所有消融实验（含多个子分支） | `develop` | 对比实验完成后 | `develop` | 全部消融实验完成 |
| `paper/final-results` | 整理论文需要的最终图表、表格、数据 | `develop` | 所有实验完成后 | `main` | 论文定稿后 |

### 4.3 实验子分支管理策略

由于对比实验和消融实验可能涉及多个并行配置，推荐采用以下两种方式之一：

**方式A: 轻量分支 (推荐)** — 每个实验类型一个短分支，跑完即合并
```bash
# 对比实验: 在同一个 exp/comparison-experiments 分支完成全部4组
git checkout -b exp/comparison-experiments develop
# 跑 baseline → commit
# 跑 health-aware → commit
# 跑 action-masking → commit
# 跑 full-dtmf → commit
# 全部完成 → merge 回 develop
```

**方式B: 独立子分支** — 每组实验独立分支（适合需要长期并行运行的场景）
```bash
git checkout -b exp/comparison/td3-baseline develop
git checkout -b exp/comparison/health-aware-reward develop
# ... 每个独立运行，独立合并
```

**对于本项目的推荐**: 对比实验之间可能有代码参数差异，建议使用**方式A**（同一分支串行实验），通过不同的 commit 区分每组实验。消融实验同理。

---

## 5. Version Tag Strategy

### 5.1 Tag 规划表

| Tag | 对应分支 | 项目状态 | 何时打 Tag | 包含内容 |
|-----|---------|---------|-----------|---------|
| `v0.1-basic-modules` | `main` | 基本模块首次完整提交 | 第一次 commit 后 | 所有原始代码（当前状态）、已有配置文件、已有脚本 |
| `v0.2-polished-code` | `main` (via `develop`) | 代码美化与整理完成 | `feature/module-polish` merge 到 `develop` 后，`develop` merge 到 `main` 后 | 重构后的模块代码、规范化配置、代码文档 |
| `v0.3-baseline-confirmed` | `main` (via `develop`) | 基线重跑结果确认 | `exp/baseline-rerun` merge 到 `develop` → `main` 后 | 基线实验配置、结果、commit id |
| `v0.4-comparison-complete` | `main` (via `develop`) | 全部对比实验完成 | `exp/comparison-experiments` merge 到 `main` 后 | 对比实验配置、结果记录、分析脚本 |
| `v0.5-ablation-complete` | `main` (via `develop`) | 全部消融实验完成 | `exp/ablation-experiments` merge 到 `main` 后 | 消融实验配置、结果记录 |
| `v0.6-topk-sweep-complete` | `main` (via `develop`) | Top-k 参数扫描实验完成 | top-k sweep 完成后 | top-k 扫描数据、CRR 结果 |
| `v1.0-paper-submission` | `main` | 论文投稿版本 | `paper/final-results` merge 到 `main` 后 | 最终代码、论文源文件、最终图表 |

### 5.2 Tag 标注规范

每个 tag 需要附带 annotation：
```bash
git tag -a v0.1-basic-modules -m "Initial commit: all basic modules (DA-BHF, TADSP, TD3 baseline, reward, configs)"
git tag -a v0.4-comparison-complete -m "Comparison experiments complete: TD3 baseline, health-aware, action-masking, full DTMF. See docs/experiment-log.md for details."
```

---

## 6. Experiment Version Control Plan

### 6.1 实验前检查清单

每次启动正式实验前，**必须**完成以下步骤：

```
[ ] 1. 确认当前分支是正确的实验分支
[ ] 2. git status 确认无未提交的修改
[ ] 3. git log --oneline -1 记录当前 commit id
[ ] 4. 确认实验配置文件 (YAML) 已提交
[ ] 5. 确认 random seed 已记录
[ ] 6. 确认模块开关参数已记录
[ ] 7. 在 experiment-log.md 中创建新条目
[ ] 8. 开始实验
```

### 6.2 实验记录模板

每个实验需要记录以下信息（模板文件: `docs/experiment-log.md`）:

```markdown
# Experiment Log

## [EXP-001] Pure TD3 Baseline (Seed 0)
- **Date**: 2026-05-20
- **Git Commit**: `a1b2c3d` (on branch `exp/baseline-rerun`)
- **Training Script**: `train.py`
- **Config File**: `config_files/v2g_grid_150_300.yaml`
- **Random Seed**: 0
- **Algorithm**: TD3 (vanilla)
- **Module Switches**:
  - `enable_da_bhf`: False
  - `enable_ray_cbf`: False
  - `enable_uv_rescue`: False
  - `enable_vsdg`: False
  - `ray_cbf_topk_buses`: N/A
- **Key Hyperparameters**:
  - `satisfaction_scale`: 1.0
  - `voltage_penalty_weight`: 5000
  - `training_steps`: 500,000
- **Output Paths**:
  - Log: `logs/formal_runs/Baseline_TD3_seed0_*.out`
  - Model: `saved_models/td3_baseline_seed0/`
  - Results: `results/eval_*_baseline_s0/`
- **Results Summary**:
  - Degradation: [VALUE]
  - Voltage Violations: [VALUE]
  - Satisfaction: [VALUE]
  - Profit: [VALUE]
- **Notes**: 纯 TD3 baseline, 用于对比实验的基准

---
```

### 6.3 对比实验矩阵

| EXP-ID | 实验名称 | 分支 | 关键参数 |
|--------|---------|------|---------|
| EXP-001 | Pure TD3 Baseline | `exp/baseline-rerun` | `enable_da_bhf=0, enable_ray_cbf=0` |
| EXP-002 | TD3 + Health-Aware Reward | `exp/comparison-experiments` | `enable_da_bhf=0, enable_ray_cbf=0`, reward中加权degradation |
| EXP-003 | TD3 + Action Masking | `exp/comparison-experiments` | `enable_da_bhf=1, enable_ray_cbf=0` (M1 only) |
| EXP-004 | TD3 + Full DTMF | `exp/comparison-experiments` | `enable_da_bhf=1, enable_ray_cbf=1` (Full) |

### 6.4 消融实验矩阵 (A/B/C/D)

| EXP-ID | 配置 | 分支 | 关键参数 |
|--------|------|------|---------|
| EXP-A01 | A: Pure TD3 (对照组) | `exp/ablation-experiments` | `enable_da_bhf=0, enable_ray_cbf=0` |
| EXP-B01 | B: M1 Only (DA-BHF only) | `exp/ablation-experiments` | `enable_da_bhf=1, enable_ray_cbf=0` |
| EXP-C01 | C: M2 Only (TADSP only) | `exp/ablation-experiments` | `enable_da_bhf=0, enable_ray_cbf=1` |
| EXP-D01 | D: Full DTMF (M1+M2) | `exp/ablation-experiments` | `enable_da_bhf=1, enable_ray_cbf=1` |

每个消融配置还需要在至少3个 random seed (0, 1, 42) 上重复。

### 6.5 哪些实验结果提交 Git / 不提交

| 内容 | 提交 Git? | 说明 |
|------|----------|------|
| `docs/experiment-log.md` | **YES** | 实验记录（文本，<100KB） |
| `results_analysis/*.py` | **YES** | 分析脚本（代码） |
| 最终论文图表 (.png/.pdf) | **YES** | 小型文件 (<500KB each) |
| 汇总结果 CSV | **YES** | 小型表格 (<1MB) |
| 训练日志 (.log/.out) | **NO** | 放入 `logs/` (已被 ignore) |
| 模型权重 (checkpoint) | **NO** | 放入 `saved_models/` (已被 ignore) |
| 完整评估结果目录 | **NO** | 放入 `results/` (已被 ignore) |
| 仿真回放 | **NO** | 放入 `replay/` (已被 ignore) |

### 6.6 Seed 管理

所有正式实验必须记录 random seed。使用以下方案确保可复现：

```python
# 在 train_soh.py 中已有 argparse
parser.add_argument('--seed', type=int, default=0)
```

实验命名规范: `{EXP_ID}_{config}_{seed}` 例如: `EXP_B01_DA-BHF-Only_seed0`

---

## 7. Commit Message Convention

### 7.1 提交类型前缀

| 前缀 | 用途 | 示例 |
|------|------|------|
| `init:` | 项目初始化、首次提交 | `init: initial commit with all basic modules` |
| `feat:` | 新功能、新模块 | `feat: add SOC-dependent degradation cost model to DA-BHF` |
| `fix:` | Bug 修复 | `fix: correct Ray-CBF repair blend logic (lambda=1 override)` |
| `refactor:` | 代码重构（不改变功能） | `refactor: extract gating function into separate method` |
| `exp:` | 实验配置、参数调整 | `exp: add ablation config for M1-only (B) experiment` |
| `result:` | 实验结果记录 | `result: EXP-B01 DA-BHF only — deg reduced 30%, volt near baseline` |
| `plot:` | 绘图脚本、图表 | `plot: add SOC trajectory comparison figure script` |
| `config:` | 配置文件的增删改 | `config: unify satisfaction_scale parameter naming across YAMLs` |
| `docs:` | 文档更新 | `docs: add experiment-log.md template` |
| `paper:` | 论文源文件修改 | `paper: update Chapter 4 with ablation table placeholders` |
| `clean:` | 清理代码、删除无用文件 | `clean: remove stale backup files and empty logs` |
| `git:` | Git 配置变更 | `git: add ML-specific rules to .gitignore` |

### 7.2 具体提交示例

```bash
# 初始化
git commit -m "init: V2G DTMF project — DA-BHF, TADSP, TD3 baseline, configs"

# 功能开发
git commit -m "feat: add departure-aware soft protection to DA-BHF gating"
git commit -m "feat: implement topology-aware active constraint selection (score_b)"

# Bug 修复
git commit -m "fix: double satisfaction_scale application in reward computation"
git commit -m "fix: M1-only crash when ray_cbf_topk_buses is None"

# 实验
git commit -m "exp: configure comparison experiment — Pure TD3 baseline (seed 0)"
git commit -m "exp: configure ablation B — DA-BHF only, topk_buses=33"
git commit -m "exp: add top-k sweep config (k=5,10,15,20,25,33)"

# 结果
git commit -m "result: EXP-001 baseline complete — deg=XX, volt=XX, sat=0.XX"
git commit -m "result: ablation A/B/C/D seeding complete — see experiment-log.md"

# 论文
git commit -m "paper: draft Chapter 4 experiments with [DATA] placeholders"
git commit -m "paper: finalize abstract with 7-sentence structure"

# 清理
git commit -m "clean: remove train_soh.py.bak_20260324_133127"
git commit -m "clean: delete stale eval output directories from March"
```

---

## 8. Step-by-step Git Setup from Current State

### Step 1: 项目清理 (手动确认，不自动执行)

以下是我识别出的需要清理的内容。**请逐项确认，不要批量删除**:

```bash
# A. 删除 Python 缓存 (安全操作)
find . -type d -name "__pycache__" -not -path "./.venv/*" -not -path "./.conda/*" -exec rm -rf {} + 2>/dev/null

# B. 删除备份文件 (确认不需要后执行)
# rm train_soh.py.bak_20260324_133127

# C. 清理空/桩日志文件 (确认不需要后执行)
# rm smoke_cpu.log train_500k_final.log tb.log

# D. 清理根目录散落的评估日志 (确认不需要后执行)
# rm baseline_A_eval.log eval_B_final.log eval_B_shield.log eval_D_final.log postmortem_B_eval.log
# rm train_E.log train_F.log train_G.log

# E. 删除 LaTeX 编译产物 (可随时重新编译)
rm -f paper/chapter3_standalone.aux paper/chapter3_standalone.log paper/chapter3_standalone.out paper/chapter3_standalone.pdf

# F. 清理 ev2gym 环境内的 __pycache__ (安全操作)
find ev2gym -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null
find algorithms -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null
find agent -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null
```

### Step 2: 创建/更新 .gitignore

我已经在上方提供了完整的 `.gitignore`。当前项目已有一个 `.gitignore`（包含基础 Python rules），建议在此基础上追加 ML/RL/论文 专属规则。

**你需要确认**: 是否用我提供的完整版 `.gitignore` 替换当前版本？还是在当前版本末尾追加新规则？

### Step 3: 处理大文件 — W&B 本地数据

```bash
# W&B 离线数据 (~11GB) — 同步到云端后删除
# 如果有 W&B 账号:
wandb sync wandb/offline-run-*
# 同步完成后:
# rm -rf wandb/

# 如果不需要 W&B 历史数据，直接删除
# rm -rf wandb/
```

### Step 4: 处理大文件 — 仿真回放

```bash
# replay/ 有 6.6GB, 检查哪些是论文需要的
ls -la replay/150cs_v2g_grid_150_300/
# 如果仅需保留最近的几个回放用于调试:
# 保留最近3个, 其余删除
```

### Step 5: 初始化 Git

```bash
cd d:/V2G_Project/EV2Gym_first_seconding_backup/EV2Gym_first_seconding

# 初始化
git init

# 配置用户信息 (如未全局配置)
git config user.name "Your Name"
git config user.email "your.email@example.com"

# (可选) 初始化 Git LFS (如果需要追踪大 CSV 文件)
# git lfs install
# git lfs track "ev2gym/data/*.csv"
# git lfs track "ev2gym/data/*.pkl"
# git lfs track "ev2gym/data/*.npy"
```

### Step 6: 第一次 Commit

```bash
# 查看将要提交的文件
git status

# 添加所有应追踪的文件
git add .gitignore
git add agent/
git add algorithms/
git add ev2gym/
git add scripts/
git add runners/
git add config_files/
git add results_analysis/
git add paper/*.tex paper/ABSTRACT_PLANNING_REPORT.md paper/abstract.tex paper/main.tex
git add train.py train_soh.py train_sb3.py
git add evaluator.py evaluator_soh.py
git add risk_aware_wrappers.py generalization.py batch_runner.py example.py
git add environment.yml requirements.txt ev2gym.yml ev2gym_env.yml
git add *.sh
git add README.md
git add .vscode/settings.json

# 确认 git status 中无意外的大文件
git status

# 首次提交
git commit -m "init: V2G DTMF project — DA-BHF, TADSP, TD3 baseline, complete configs

Core modules: DA-BHF (degradation-aware battery health filter),
TADSP (topology-aware differentiable safety projection),
TD3 baseline policy, reward functions, V2G simulation environment.

Status: all basic modules functional, entering module polish phase."

# 打初始 tag
git tag -a v0.1-basic-modules -m "Initial commit: all basic modules (DA-BHF, TADSP, TD3 baseline, reward, configs)"
```

### Step 7: 创建 develop 分支

```bash
git checkout -b develop
git commit --allow-empty -m "init: create develop branch for ongoing integration"
```

### Step 8: 创建远程仓库

```bash
# 在 GitHub 上创建私有仓库 (通过网页或 CLI)
# gh repo create EV2Gym-DTMF --private --description "Decoupled Two-Module Framework for Degradation-Aware V2G Dispatch"

# 关联远程仓库
git remote add origin https://github.com/YOUR_USERNAME/EV2Gym-DTMF.git

# 推送 main 分支
git push -u origin main
git push origin v0.1-basic-modules

# 推送 develop 分支
git push -u origin develop
```

---

## 9. Daily Git Workflow

### 9.1 日常开发流程

```bash
# 每天开始工作前
git checkout develop
git pull origin develop

# 创建 feature 分支 (如需要)
git checkout -b feature/my-change develop

# 工作过程中频繁小步提交
git add <changed_files>
git commit -m "feat: description of change"

# 完成后推送
git push -u origin feature/my-change

# 合并回 develop (通过 PR 或本地 merge)
git checkout develop
git merge feature/my-change
git push origin develop

# 删除已合并的 feature 分支
git branch -d feature/my-change
git push origin --delete feature/my-change
```

### 9.2 正式实验流程 (每次实验前必须执行)

```bash
# 1. 确认代码已提交
git status  # 必须显示 "nothing to commit, working tree clean"

# 2. 记录 commit id
COMMIT_ID=$(git rev-parse --short HEAD)
echo "Experiment commit: $COMMIT_ID" >> docs/experiment-log.md

# 3. 切换到正确的实验分支
git checkout exp/comparison-experiments  # 或其他实验分支

# 4. 确认实验参数已提交
git log --oneline -1

# 5. 运行实验
python train_soh.py --seed 0 --enable_da_bhf 1 --enable_ray_cbf 1 ...

# 6. 实验结束后提交结果记录
git add docs/experiment-log.md
git commit -m "result: EXP-004 Full DTMF seed 0 — commit $COMMIT_ID"
```

### 9.3 论文写作流程

```bash
git checkout paper/final-results
# 编辑 .tex 文件
git add paper/chapter4_experiments.tex
git commit -m "paper: update Chapter 4 with confirmed ablation results"
git push origin paper/final-results
```

---

## 10. Risks and Solutions

### 10.1 风险清单与应对

| # | 风险 | 严重度 | 原因 | 解决方案 |
|---|------|--------|------|---------|
| 1 | **误提交大文件到 GitHub** | 🔴 Critical | `replay/`(6.6GB), `wandb/`(11GB) 未被 ignore | 在 `git add` 前确认 `.gitignore` 已包含这些目录；`git init` 后立即 `git status` 检查 |
| 2 | **数据集被传到 GitHub** | 🟡 Medium | `ev2gym/data/*.csv` (~46MB) 超过 GitHub 100MB 限制 | 使用 Git LFS 追踪 CSV 文件，或在 `.gitignore` 中 ignore |
| 3 | **模型权重推到 GitHub** | 🟡 Medium | `saved_models/` 单个 checkpoint 3.7-33MB | 已在 `.gitignore` 中 ignore `saved_models/`；确认无误后提交 |
| 4 | **实验结果没有 commit id** | 🔴 Critical | 多人/多轮实验混在一起无法复现 | **强制**在 `experiment-log.md` 中记录每次实验的 commit id |
| 5 | **main 分支被不稳定代码污染** | 🟡 Medium | 直接向 main push | main 只接受 merge；日常开发在 develop 或 feature 分支 |
| 6 | **.gitignore 写晚了** | 🟡 Medium | 大文件已 `git add` 后才更新 `.gitignore` | 在 `git add` **之前**就确认 `.gitignore` 完整；若已添加，用 `git rm --cached` 移除 |
| 7 | **不同实验结果混在一起** | 🟡 Medium | 多个实验用同一个分支同一个目录 | 每个实验独立输出目录；不同 seed 分目录；`experiment-log.md` 中记录路径 |
| 8 | **checkpoint 找不到对应代码版本** | 🔴 Critical | 训练完后代码有修改但没 commit | 训练脚本中自动记录 `git rev-parse HEAD` 到 checkpoint 的 metadata |
| 9 | **论文数据与实验结果对不上** | 🔴 Critical | 手动复制数据出错；结果被覆盖 | 所有论文图表的数据来源在 `experiment-log.md` 中可追溯到具体实验 |
| 10 | **root 目录散落 .log 文件** | 🟢 Low | 之前实验留下的临时日志 | 清理后加入 `.gitignore`；所有日志统一输出到 `logs/` |

### 10.2 风险 4 的强化方案

在 `train_soh.py` 的 checkpoint 保存逻辑中加入 commit id:

```python
import subprocess
def get_git_commit():
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', '--short', 'HEAD'],
            stderr=subprocess.DEVNULL
        ).decode().strip()
    except:
        return "unknown"

# 保存 checkpoint 时
checkpoint['git_commit'] = get_git_commit()
```

### 10.3 风险 6 的应急处理

如果已经 `git add` 了大文件但还没 commit:

```bash
# 从暂存区移除，但不删除本地文件
git rm --cached -r replay/
git rm --cached -r wandb/
git rm --cached -r saved_models/
# 然后更新 .gitignore 并重新 git add .gitignore
```

如果已经 commit 了大文件:

```bash
# 使用 git filter-branch 或 BFG Repo-Cleaner 从历史中删除
# (较复杂，建议在 push 前处理)
```

---

## 11. Final Recommendations

### 11.1 立即执行 (优先级 P0)

1. **清理项目**: 删除 `__pycache__/`、LaTeX 编译产物、空日志文件
2. **更新 `.gitignore`**: 用本文档第3节的完整版替换/追加
3. **清理 W&B 本地数据**: 同步到云端或直接删除 (~11GB 节省空间)
4. **`git init` + 首次 commit + 打 tag `v0.1`**
5. **创建 `develop` 分支**
6. **创建 GitHub 私有仓库并推送**

### 11.2 创建必要目录

```bash
mkdir -p docs
```

### 11.3 创建实验日志模板

创建 `docs/experiment-log.md`（使用本文档第6.2节的模板），并在第一次实验前填写第一条记录。

### 11.4 后续建议

1. **Git LFS**: 如果 GitHub 仓库有足够空间，建议安装 Git LFS 来管理 CSV 数据文件，确保数据的版本可追溯性
2. **Pre-commit hook**: 添加一个 pre-commit hook 自动检查是否有大文件被 `git add`
   ```bash
   # .git/hooks/pre-commit
   # 检查是否有 >10MB 的文件被暂存
   ```
3. **DVC**: 当数据量进一步增长时，考虑引入 DVC (Data Version Control) 管理数据集和模型
4. **GitHub Actions**: 可配置 CI 自动运行单元测试（如果有的话）
5. **定期备份**: `saved_models/` 和 `results/` 定期备份到外部硬盘

### 11.5 操作顺序总结

```
[ ] 1. 清理项目 (删除 __pycache__, 备份文件, 空日志, LaTeX 产物)
[ ] 2. 处理大文件 (W&B sync + delete, replay cleanup)
[ ] 3. 更新 .gitignore
[ ] 4. git init
[ ] 5. 首次 git add + git commit
[ ] 6. git tag v0.1-basic-modules
[ ] 7. git checkout -b develop
[ ] 8. 创建 GitHub 私有仓库
[ ] 9. git push (main + develop + tags)
[ ] 10. 创建 docs/experiment-log.md
[ ] 11. 开始 feature/module-polish 分支
```

---

*计划完成。所有具体 Git 命令请在实际执行前再次确认。*
*如有需要修改 .gitignore、清理文件或初始化 Git, 请逐项确认后我再执行。*
