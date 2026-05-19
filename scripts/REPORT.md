# V2G 联合调度项目 - 完整分析与部署报告

## [PROJECT_RECON_REPORT]

### 1. 训练主入口
`train_soh.py` 的 `train()` 函数 (line ~2200+). 主训练循环从 line 2810 开始.

### 2. TD3 actor / critic update
`algorithms/TD3.py` 的 `train()` 方法 (line 144-324):
- **Critic**: line 172-191, `F.mse_loss` 双 Q 网络
- **Actor**: line 194-218, `actor_loss = -critic.Q1(state, safe_action).mean()`
- Safety layer 在 actor update (line 196) 和 target policy smoothing (line 160) 中调用
- Ray-CBF lambda 等指标在 line 221-301 记录到 loss_dict

### 3. Eval 指标聚合
`train_soh.py` 的 `eval_policy()` 函数 (line 1507-1870):
- 核心指标从 `ev2gym/utilities/utils.py` 的 `get_statistics()` 获取
- SAT_DIAG 在 line 1812-1824 输出
- Satisfaction 分布在 line 1737-1746 聚合
- SOC/energy/connected EV stats 在 line 1748-1791 聚合

### 4. Reward 函数
`Grid_V2G_profitmaxV2` 在 `agent.reward` 中导入 — **此模块在此 backup 中缺失**, 在远程服务器上.
被 `ev2gym_env.py` 的 `_calculate_reward()` 调用, 参数: `(env, total_costs, user_satisfaction_list, invalid_action_punishment)`.

### 5. average_user_satisfaction 计算
- `ev2gym/models/ev.py:204-214` → `get_user_satisfaction()`: 若 `current_capacity < desired_capacity - 0.001`, 返回 `current_capacity / desired_capacity`, 否则 1
- `ev2gym/models/ev_charger.py:225-228` → 每 depart 一个 EV, 累加 satisfaction
- `ev2gym/models/ev_charger.py:266-270` → `get_avg_user_satisfaction()`: `total_user_satisfaction / total_evs_served`
- `ev2gym/utilities/utils.py:21-23` → 对每个 cs 的均值取平均

### 6. voltage_violation_counter 计算
`ev2gym/utilities/utils.py:73`: `np.sum(v_m < 0.95) + np.sum(v_m > 1.05)`

### 7. Ray-CBF 接入路径
- `RayCBFSafetyLayer` 类 (line 428-815) — 纯 Tensor 操作, 可导
- `_build_ray_cbf_layer()` (line 682-823) — 构造并缓存到 env
- `apply_ray_cbf_projection()` (line 827-879) — 在 `apply_safety_residual_blend` 末尾调用
- 通过 `safety_layer` 参数接入 TD3 (line 2513)
- 训练主循环: `apply_safety_residual_blend` (line 2901) → `apply_ray_cbf_projection`

### 8. Battery Health Shield 接入路径
`train_soh.py` line 1167-1273: `battery_health_action_shield()` 在每次 env step 前被调用 (line 2899)

### 9. 模块一/模块二边界
**模块一**: Cluster 聚合 + Battery Health Shield + SOC/degradation/discharge gate
**模块二**: Ray-CBF 电压安全层

Action 流: policy → prepare_env_action → battery_health_action_shield (M1) → apply_safety_residual_blend → apply_ray_cbf_projection (M2) → env.step()

---

## [CONFIG_ALIGNMENT_TABLE]

从历史 wandb metadata.json 和日志中提取的关键实验配置:

| Item | Baseline (td3_base_s0) | PlanB Residual (500k) | PlanC QPGuard (500k) | formal_A (500k) | **Candidate Formal** |
|------|----------------------|----------------------|---------------------|----------------|---------------------|
| policy | td3 | td3 | td3 | td3 | td3 |
| config | v2g_grid_150_300.yaml | v2g_grid_150_300.yaml | v2g_grid_150_300.yaml | v2g_grid_150_300.yaml | v2g_grid_150_300.yaml |
| scenario | grid_v2g_profitmax | grid_v2g_profitmax | grid_v2g_profitmax | grid_v2g_profitmax | grid_v2g_profitmax |
| seed | 0 | (default 9) | (default 9) | (default 9) | **42** |
| eval_episodes | (default 50) | 25 | 25 | 25 | **5** (sanity) |
| reward function | Grid_V2G_profitmaxV2 | Grid_V2G_profitmaxV2 | Grid_V2G_profitmaxV2 | Grid_V2G_profitmaxV2 | Grid_V2G_profitmaxV2 |
| grid solver | Laurent (yaml default) | Laurent | Laurent | Laurent | Laurent |
| enable_ray_cbf | 0 | 0 | 0 | 0 | **1** |
| enable_qp_guard | 0 | 0 | 1 | 0 | 0 |
| ray_cbf_vmin/vmax | N/A | N/A | N/A | N/A | 0.95/1.05 |
| ray_cbf_tau | N/A | N/A | N/A | N/A | 0.99 |
| reward_satisfaction_scale | 1.0 (default) | 1.0 (default) | 1.0 (default) | 1.0 (default) | **varied** |
| enable_battery_health | (no) | yes | yes | (no) | (no) |
| bh_enable_shield | (no) | yes | yes | (no) | (no) |
| enable_risk_aware_obs | (no) | yes | yes | (no) | (no) |
| enable_curriculum | (no) | yes | yes | (no) | (no) |
| enable_safety_residual | (no) | yes | yes | (no) | (no) |
| disable_development_mode | yes | yes | yes | yes | yes |

**差异说明**:

| 差异项 | 是否允许 | 原因 |
|--------|---------|------|
| seed 42 vs 0/9 | **允许** | 我们选择新 seed 做独立验证 |
| eval_episodes 5 vs 25 | **允许** | sanity check 用 5, 正式 500k 也用 5 保持一致 |
| enable_ray_cbf 1 vs 0 | **允许** | 这是本次要验证的变量 |
| reward_satisfaction_scale 变化 | **允许** | 这是本次要测试的变量 |
| 无 battery_health / risk_aware / curriculum | **允许** | 这些在之前的 ablation A/B/C 中也没有 |

**注意**: formal_A 的 500k 最终结果是 sat≈0.91, deg≈0.035, volt≈121 — 接近但未达到所有阈值. 这进一步证明 satisfaction 是瓶颈.

---

## [REWARD_SCALE_VERIFICATION]

1. **`--reward_satisfaction_scale` 是否存在于 argparse?** — 是, [train_soh.py:2127](train_soh.py#L2127)
2. **它是否被 `configure_reward_satisfaction_scale()` 写入 env?** — 是, [train_soh.py:1140-1142](train_soh.py#L1140-L1142)
3. **`Grid_V2G_profitmaxV2` 是否读取 `env.reward_satisfaction_scale`?** — **未知, 需远程服务器验证**. `agent.reward` 模块在此 backup 中不存在.
4. **Reward 中 satisfaction term 的公式?** — 未知, 取决于 `Grid_V2G_profitmaxV2.__call__()` 实现
5. **scale 增大是否理论上会改变 reward?** — **取决于问题 3 的答案**. 如果 reward 函数没有读取 `env.reward_satisfaction_scale`, 则增大 scale 无效.

**关键**: 必须在远程服务器上运行 `scripts/phase0_verify_reward_scale.sh` 来验证.

---

## [SATISFACTION_DIAGNOSIS]

**Dominant cause: Reward 中 satisfaction 信号太弱 + 策略未学会充分充电**

**Evidence**:
1. `get_user_satisfaction()` = `current_capacity / desired_capacity` — EV 离开时未充到目标即不满
2. 历史实验 (train_F/G) satisfaction 最高仅 ~0.75-0.81, 从未接近 0.92
3. **No Ray-CBF 组 sat = 0.8169**, 同样低于 0.92 → 不是安全层裁剪导致
4. formal_A 跑了 500k 步, satisfaction 最终达到 ~0.91 但仍然:
   - battery_degradation ~0.035 > 0.0305 (阈值)
   - voltage_violation_counter ~121 > 120 (阈值)
5. 多组 5000-step ablation 中 satisfaction 都卡在 0.81-0.82
6. 5000 steps 可能太短: TD3 在 5k 步只有约 16 episodes, 不足以学到一个好的策略
7. **结论**: satisfaction 需要在 reward 中有更强的信号, 同时 5000-step sanity 可能不足以看到完整效果

**关键判断**:
| 问题 | 判断 | 依据 |
|------|------|------|
| 多数用户轻微不满还是少数严重不满? | 需要 SAT_DIAG 数据 | eval 中已有 below_0p9/0p8/0p7 计数 |
| final_SOC 不足? | 很可能 | satisfaction = final/desired, sat < 0.82 → SOC 差 > 18% |
| departure unmet energy 高? | 需要 SAT_DIAG 数据 | eval 中已有 unmet_energy_total |
| 策略充电不足? | 是 | satisfaction 低于 baseline 的 0.9286 |
| 过度放电? | 可能 | V2G 场景下放电会消耗 SOC |
| Battery Health Shield 限制? | 仅报告 | bh_block_rate=0 (shield 未启用) |
| 5000 steps 太短? | **是重要因素** | 5k 步 ≈ 16 episodes, 策略远未收敛 |
| reward 中 satisfaction 权重太弱? | **最可能** | 无 reward_satisfaction_scale 调整时, satisfaction 信号被 profit 主导 |

---

## [EXISTING_LOGGING_STATUS]

| 需求 | 状态 | 位置 |
|------|------|------|
| SAT_DIAG | 已存在 | [train_soh.py:1812-1824](train_soh.py#L1812-L1824) |
| satisfaction min/p05/p50/p95/std | 已存在 | [train_soh.py:1737-1746](train_soh.py#L1737-L1746) |
| below_0p9/0p8/0p7 counts | 已存在 | [train_soh.py:1774-1776](train_soh.py#L1774-L1776) |
| final_SOC stats | 已存在 | [train_soh.py:1748-1756](train_soh.py#L1748-L1756) |
| target_SOC stats | 已存在 | [train_soh.py:1757-1762](train_soh.py#L1757-L1762) |
| unmet energy | 已存在 | [train_soh.py:1766-1771](train_soh.py#L1766-L1771) |
| departure unmet energy | 已存在 | [train_soh.py:1770-1772](train_soh.py#L1770-L1772) |
| charge/discharge energy | 已存在 | [train_soh.py:1786-1791](train_soh.py#L1786-L1791) |
| connected EV count | 已存在 | [train_soh.py:1777-1780](train_soh.py#L1777-L1780) |
| actor_loss / critic_loss | 已存在 | [train_soh.py:3140-3149](train_soh.py#L3140-L3149) |
| actor_grad_norm / critic_grad_norm | 已存在 | [algorithms/TD3.py:188,218](algorithms/TD3.py#L188) |
| Ray-CBF lambda stats | 已存在 | [algorithms/TD3.py:221-247](algorithms/TD3.py#L221-L247) |

**结论**: 现有 logging 已经全面, 无需添加额外诊断日志.

---

## [UNAVAILABLE_SAT_FIELD]

| field | reason |
|-------|--------|
| satisfaction_p05 (during training) | 只在 eval 时计算, 训练 loop 中没有 |
| final_SOC_p95 (during training) | 只在 eval 时计算 |
| per-EV individual satisfaction | 聚合到 cs 级别, 无 per-EV 日志 |
| unmet_energy_p95 | 只有 mean 和 total, 没有 p95 |

---

## [MODULE-1 RED LINE CHECK]

**Module-1 status: UNTOUCHED (confirmed)**

以下文件/函数 **未被修改**:
- `battery_health_action_shield()` — train_soh.py line 1167-1273
- `ClusterAggregationWrapper` — train_soh.py line 54-283
- SOC gate — 模块一内部逻辑
- degradation gate — 模块一内部逻辑
- discharge gate — 模块一内部逻辑

---

## 部署步骤

### Step 1: 上传脚本到远程服务器

```bash
# 在本地机器上:
scp scripts/phase0_verify_reward_scale.sh \
    scripts/run_sweep_and_train.sh \
    e26:/home/dell/EV2Gym_SOH_Cluster_Version/EV2Gym_SOH_Final_Version_20260408_141856/scripts/

# 给执行权限
ssh e26 "chmod +x /home/dell/EV2Gym_SOH_Cluster_Version/EV2Gym_SOH_Final_Version_20260408_141856/scripts/*.sh"
```

### Step 2: 先运行 Phase 0 验证

```bash
ssh e26
cd /home/dell/EV2Gym_SOH_Cluster_Version/EV2Gym_SOH_Final_Version_20260408_141856
bash scripts/phase0_verify_reward_scale.sh
```

**如果输出 `SCALE_FOUND_IN_SOURCE`**: reward_satisfaction_scale 有效, 可以继续.
**如果输出 `SCALE_NOT_IN_SOURCE`**: 需要修改 agent.reward 代码. 见下方备选方案.
**如果输出 `IMPORT_FAIL`**: agent 模块找不到, 需要先定位.

### Step 3: 运行 Sweep + Formal Training

```bash
bash scripts/run_sweep_and_train.sh
```

此脚本会:
1. 验证 reward_satisfaction_scale 是否有效
2. 运行 4 组 5000-step sweep (scale=1.0, 1.5, 2.0, 3.0)
3. 检查所有 Go 条件
4. 如果通过 → 自动启动 500k 正式训练 + 打印实时日志
5. 如果未通过 → 输出 NO-GO 报告

### Step 4: 如果 Phase 0 验证失败 (reward_satisfaction_scale 无效)

需要在远程服务器上修改 `agent/reward.py`. 这是一个**非模块一**的修改:

```python
# 在 Grid_V2G_profitmaxV2.__call__() 方法中:
# 找到处理 user_satisfaction_list 的部分, 添加:

sat_scale = getattr(env, 'reward_satisfaction_scale', 1.0)

# 然后将原有的 satisfaction penalty 乘以 sat_scale
# 例如, 如果原有代码是:
#   for score in user_satisfaction_list:
#       reward -= 100 * math.exp(-10*score)
# 改为:
#   for score in user_satisfaction_list:
#       reward -= 100 * sat_scale * math.exp(-10*score)
```

或者更简单地, 新增 `unmet_energy_penalty_weight` 参数:

```python
# 在 train_soh.py argparse 中添加:
parser.add_argument('--unmet_energy_penalty_weight', type=float, default=0.0)

# 在 train_soh.py 的 reward shaping 部分 (类似 apply_degradation_reward_shaping):
def apply_unmet_energy_penalty(reward, env, args, departing_evs):
    weight = float(getattr(args, 'unmet_energy_penalty_weight', 0.0))
    if weight <= 0.0 or not departing_evs:
        return reward
    unmet = 0.0
    for ev in departing_evs:
        if ev is None:
            continue
        desired = float(getattr(ev, 'desired_capacity', 0.0))
        current = float(getattr(ev, 'current_capacity', 0.0))
        unmet += max(0.0, desired - current)
    return reward - weight * unmet
```

---

## 历史实验关键结果总结

| 实验 | Steps | sat | profit | deg | volt_cnt | 状态 |
|------|-------|-----|--------|-----|----------|------|
| Baseline (无安全层) | 500k | 0.9286 | -2379 | 0.0341 | 132.8 | baseline |
| formal_A (500k) | 500k | ~0.91 | ~-2012 | ~0.035 | ~121 | No-Go (sat<0.92, deg>0.0305) |
| train_F (500k) | 600k | ~0.75 | ~-1225 | ~0.030 | ~123 | No-Go (sat<0.92) |
| train_G (600k) | 600k | ~0.75 | ~-1225 | ~0.030 | ~123 | No-Go (sat<0.92) |
| Ablation A (No Ray) | 5k | 0.8169 | - | 0.014 | 54 | No-Go (sat<0.92) |
| Ablation B (Ray-CBF) | 5k | 0.8254 | - | 0.016 | 57 | No-Go (sat<0.92) |

---

## 核心风险

1. **reward_satisfaction_scale 可能无效**: 如果 `Grid_V2G_profitmaxV2` 没有读取这个参数, 整个 sweep 无效
2. **5000 steps 可能太短**: TD3 在 5k 步 (~16 episodes) 可能无法体现 reward 改变的效果
3. **satisfaction 可能无法在 5k 步内达到 0.92**: 即使 reward 权重增加, 策略需要更多步来学习
4. **formal_A 500k 结果暗示**: 即使 500k 步, sat 也只到 0.91, deg 0.035 — 可能需要调整 Go 条件或修改 reward 函数
