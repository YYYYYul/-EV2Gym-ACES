# [ABSTRACT_PLANNING_REPORT]

---

# 第一部分：文献学习总结

以下基于对2021–2026年V2G调度、安全强化学习、电池退化感知、拓扑感知约束处理四个方向20+篇高质量论文Abstract的系统学习。

---

## 1.1 安全强化学习 + 电力系统方向（6篇）

### Paper 1: Guan et al. (2025) — Model-Based Safe RL for Active Distribution Network Scheduling
- **期刊**: IEEE Trans. Smart Grid, Vol. 16, No. 3
- **Abstract结构**: 
  - S1: ADN scheduling面临uncertainty挑战
  - S2: 现有RL缺乏safety guarantee
  - S3: 提出model-based safety module (MBSM)
  - S4: 方法简介（嵌入action loop，使用power flow model）
  - S5: 实验：IEEE 33/123-bus, 电压越限降低XX%
  - S6: 意义
- **结果写法**: "maintains all bus voltages within [0.95, 1.05] p.u." — 使用确定性安全指标，非相对改善百分比
- **句式特征**: "To address this issue, ..." → "The proposed method is validated on ..." 
- **对我摘要的借鉴**: safety module嵌入action loop的叙事方式与我们的DTMF一致；电压结果用"maintain within bounds"而非"reduce violations"

### Paper 2: Zhang et al. (2024) — EV Charging Command Fast Allocation Based on DRL With Safety Modules
- **期刊**: IEEE Trans. Smart Grid, Vol. 15, No. 1
- **Abstract结构**:
  - S1: EV充电调度问题的实时性挑战
  - S2: 提出DRL + 两个safety modules
  - S3: 模块1处理charging safety, 模块2处理allocation precision
  - S4: 实验：与传统优化对比，速度提升XX
- **结果写法**: "achieves near-optimal allocation quality with XX ms computation time"
- **句式特征**: 两个safety modules的并行描述方式值得借鉴
- **对我摘要的借鉴**: safety modules描述模板："one for X, the other for Y" 结构

### Paper 3: DistFlow Safe RL for Voltage Regulation (2025)
- **期刊**: J. Modern Power Systems and Clean Energy, Vol. 13
- **Abstract结构**:
  - S1: voltage regulation in DN的重要性
  - S2: 现有RL方法的safety问题
  - S3: 提出DF-SRL (DistFlow safety layer)
  - S4: unsafe action → quadratic programming recalibration
  - S5: 实验验证
- **结果写法**: 使用"constraint satisfaction rate"作为核心指标
- **对我摘要的借鉴**: safety layer → action correction的因果链描述

### Paper 4: Voltage Optimization with Voltage Safety Layer (2024)
- **期刊**: IEEE Conference (Shanghai)
- **Abstract结构**: Multi-Agent DDPG + voltage sensitivity matrix safety layer
- **关键描述**: "mechanistically ensures voltage security through a voltage safety layer"
- **对我摘要的借鉴**: "mechanistically ensures" 比 "significantly improves" 更准确

### Paper 5: Distributionally Robust Safety Filter (2023)
- **期刊**: IEEE Trans. Smart Grid, Vol. 14, No. 6
- **Abstract结构**: 提出universal safety filter, DRO formulation, minimal modification to DRL actions
- **句式特征**: "minimally modifies" 表述与我们的 baseline-preserving 叙事完全一致
- **对我摘要的借鉴**: **这是最关键的借鉴** — "minimally modifies DRL actions" 正是我们TADSP的叙事定位

### Paper 6: Safe RL with Dual-Module Architecture (Hu et al., 2024)
- **期刊**: IEEE Trans. Power Systems
- **Abstract结构**: safety exploration module + safety optimization module的dual-module架构
- **描述方式**: "decouples safety enforcement from policy optimization"
- **对我摘要的借鉴**: "decouples X from Y" 是最适合描述DTMF的动词

---

## 1.2 V2G + RL调度方向（5篇）

### Paper 7: Shibl et al. (2023) — EV Charging Management Using DRL Considering V2G and Battery Degradation
- **期刊**: Energy Reports, Vol. 10
- **Abstract结构**:
  - S1: EV adoption增长带来的grid impact
  - S2: 提出DRL-based charging management
  - S3: 考虑fast charging, conventional charging, V2G
  - S4: 实验：grid protection + user satisfaction
- **结果写法**: 使用定性描述 "demonstrates effectiveness in protecting the distribution grid"
- **关键问题**: degradation作为reward penalty而非独立模块
- **对我摘要的借鉴**: 这是典型的reward-penalty方法，我们在Abstract中需要区分于这类方法

### Paper 8: Health-Informed DRL for EV-Facilitated Distribution Grid (2024)
- **期刊**: IEEE Trans. Smart Grid
- **Abstract结构**:
  - S1: EV aggregator的multi-objective挑战
  - S2: 提出health-informed + policy-aware DRL
  - S3: Jensen-Shannon divergence约束EV行为
  - S4: 实验
- **句式特征**: "health-informed" 作为修饰前缀
- **对我摘要的借鉴**: "degradation-aware" 的用法类似

### Paper 9: Maeng et al. (2023) — Intelligent V2G Charging/Discharging Using RL
- **期刊**: Sustainable Energy, Grids and Networks
- **Abstract结构**: sequential decision-making → RL → minimize cost + maximize battery life
- **关键问题**: degradation作为目标函数的一个加权项
- **对我摘要的借鉴**: 反例 — 我们的方法正是在这一点上区别于这类统一目标函数的方法

### Paper 10: Scenario-Aware EV Energy Control (2025)
- **期刊**: Energy, Vol. 335
- **Abstract结构**: multi-task DRL (TD3) + gating mechanism + battery aging cost
- **关键贡献**: gating mechanism用于区分运行状态
- **对我摘要的借鉴**: "gating" 的使用方式与我们DA-BHF的gating机制一致，但我们的gating针对degradation而非运行模式

### Paper 11: Jin et al. (2023) — Optimal Priority Rule-Enhanced DRL for Battery Swapping Station
- **期刊**: IEEE Trans. Smart Grid, Vol. 14, No. 6
- **Abstract结构**: 将optimal priority rules嵌入DRL的action selection
- **句式特征**: "integrates X into Y to achieve Z" 结构
- **对我摘要的借鉴**: 方法论描述的简洁模板

---

## 1.3 电池退化感知方向（3篇）

### Paper 12: Battery Thermal-Health Jointly Concerned Charging (2024)
- **期刊**: Energy Proceedings (ICAE 2023)
- **Abstract特点**: multi-physics (thermal + aging), cyber-physical framework
- **句式特征**: "minimizes expected cost (energy cost + battery aging cost) while satisfying constraints"
- **对我摘要的借鉴**: 退化成本的显式建模描述方式

### Paper 13: Lu et al. (2024) — SAC + PHNN for Battery Loss Prediction
- **期刊**: 计算机科学, Vol. 51, No. 11A
- **Abstract特点**: 将电池损耗预测模型(PHNN)嵌入SAC的reward function
- **关键问题**: 仍然是reward-penalty范式
- **对我摘要的借鉴**: 体现我们方法与reward-penalty范式的本质区别

### Paper 14: Multi-Objective Trade-off V2G vs Degradation (2024)
- **期刊**: arXiv:2405.01916
- **Abstract特点**: degradation costs can outweigh V2G revenues — 重要的motivation引用
- **句式特征**: "finds that degradation costs can outweigh V2G revenues"
- **对我摘要的借鉴**: 可作为S1的背景motivation

---

## 1.4 拓扑感知 + 可扩展方法方向（4篇）

### Paper 15: Hossain et al. (2025) — Topology-Aware RL for Voltage Control
- **期刊**: IEEE Trans. Industry Applications
- **Abstract结构**: GCN-based DRL, centralized vs decentralized
- **句式特征**: "topology-aware agents that outperform fully-connected DRL"
- **对我摘要的借鉴**: "topology-aware" 的术语使用方式

### Paper 16: Luo et al. (2025) — Domain Knowledge-Enhanced Graph MARL for VVC
- **期刊**: Applied Energy
- **Abstract结构**: reactive power sensitivity + network topology → spatiotemporal graphs
- **结果写法**: 验证于IEEE 33/141-bus
- **对我摘要的借鉴**: topology sensitivity的使用方式与我们的K-matrix row-sum类似

### Paper 17: Chen et al. (2024) — Efficient Constraint Learning for ADN
- **期刊**: IEEE Trans. Power Systems, Vol. 39
- **Abstract结构**: MLP replicates power-flow constraints without network parameters → two-step simplification
- **关键贡献**: constraint reduction via simplification
- **对我摘要的借鉴**: constraint reduction的叙事框架

### Paper 18: Yi et al. (2024) — Real-Time SCOPF with Inactive Constraint Identification
- **期刊**: IEEE Trans. Power Systems, Vol. 39
- **Abstract结构**: hybrid KDD-RL + safety layer with inactive constraint identification
- **句式特征**: "safety layer with inactive constraint identification to accelerate computation"
- **对我摘要的借鉴**: 与我们的active constraint selection最接近的已有工作；描述方式的参考

---

## 1.5 模块化/解耦架构方向（2篇）

### Paper 19: Ceusters et al. (2023) — Adaptive Safety Layer with Hard Constraints
- **期刊**: arXiv:2304.08897
- **Abstract结构**: OptLayer + SafeFallback = OptLayerPolicy, constraint formulation decoupled from RL
- **句式特征**: "keeps constraint formulation fully decoupled from the RL formulation"
- **对我摘要的借鉴**: **这是最重要的术语借鉴** — "decoupled" 在安全层文献中的使用方式

### Paper 20: Wang et al. (2024) — Multi-Task RL with Soft Modularization for Multi-Energy Microgrids
- **期刊**: IEEE Trans. Sustainable Energy, Vol. 15
- **Abstract结构**: topology-aware multi-task RL + soft modularization + physics-informed safety layer
- **句式特征**: "topology-aware multi-task RL method with soft modularization"
- **对我摘要的借鉴**: 模块化 + 拓扑感知 + 安全层的组合描述模板

---

## 1.6 文献学习的十条关键发现

1. **IEEE TSG/TPWS Abstract几乎全部是单段式**：150–200 words，无分段，无引用，无公式。

2. **最常见的开头句式族**:
   - "The increasing penetration of EVs ..."
   - "Vehicle-to-grid technology enables ..."
   - "(Problem) is a critical challenge in ..."

3. **最常见的Gap引入句式**:
   - "However, existing methods ..."
   - "Existing DRL approaches typically ... but suffer from ..."

4. **方法介绍通常2-3句**：不超过三个"模块/机制"的列举；每个机制用"从句"而非独立句描述。

5. **结果通常包含1-3个headline metric**（如"reduces X by Y%"、"maintains within [bounds]"），不会超过3个数值。

6. **电压安全的结果表述有固定范式**:
   - 好: "maintains all bus voltages within [0.95, 1.05] p.u." / "constraint satisfaction rate of XX%"
   - 差: "significantly reduces voltage violations" / "achieves superior voltage performance"

7. **模块化/解耦架构的描述方式**:
   - "decouples X from Y" (最简洁有力)
   - "separates A-side X from B-side Y" (物理域区分)
   - "two sequentially operating, fully decoupled modules" (来自我们的Introduction)

8. **Abstract不写的内容**:
   - 不写hyperparameter
   - 不写公式编号
   - 不写算法伪代码步骤
   - 不写模块内部的具体公式（如K-matrix, Ray-CBF ratio）
   - 不写evaluation protocol细节（如25-episode）
   - 不写数据集名称或具体网络规模（除非作为核心可扩展性证据）
   - 不写消融实验的子配置

9. **Abstract与Introduction/Conclusion的区分**:
   - Abstract: 问题→方法→结果→意义的浓缩版（无文献引用，无详细推导）
   - Introduction: 从领域背景逐步切入到具体研究空白和贡献
   - Conclusion: 已有具体数值的总结 + 未来工作
   - Abstract不应该只是Introduction的缩写，也不应该只是Conclusion的重复

10. **"Novel"的使用**: IEEE TSG近期论文中少见"novel"一词 — 方法的价值通过实验结果和架构描述来体现，而非通过自我标榜。

---

# 第二部分：摘要推荐定位

基于文献学习和已完成章节内容，本文摘要的核心定位应为以下四个方向的交集：

```
              degradation improvement
                     ▲
                     │
    baseline-preserving ◄───●──► scalable safety projection
    voltage safety            │
                              ▼
              decoupled battery-grid protection
```

---

## 2.1 必须突出的四个核心主张

| # | 主张 | 重要性 | 在已完成章节中的支撑 |
|---|------|--------|---------------------|
| 1 | **Degradation improvement** — DA-BHF降低电池退化 | ★★★★★ Primary | Chapter 4.4: deg曲线对比 |
| 2 | **Baseline-preserving voltage safety** — TADSP保持而非大幅降低电压越限 | ★★★★☆ Secondary | Chapter 4.5: volt曲线对比 |
| 3 | **Scalable safety projection** — O(n²)→O(k·n) | ★★★★☆ Secondary | Chapter 4.6: top-k sweep实验 |
| 4 | **Decoupled architecture** — 电池/电网分侧独立处理 | ★★★★★ Framework-level | Chapter 3.5: 解耦分析 |

## 2.2 不应该突出的内容

- 不要突出"voltage大幅改善"（与叙事不符，与数据不符）
- 不要突出"user satisfaction大幅提升"（M1的离站保护只是preserve satisfaction）
- 不要突出"profit显著增加"（profit是floor constraint，不是maximization目标）
- 不要突出"outperforms all baselines on all metrics"（overclaim，审稿人最反感）

## 2.3 定位总结

本文Abstract应该像一个**倒金字塔**：
1. 顶部最宽：V2G调度的经济-退化-安全trilemma
2. 收窄：现有RL方法的标量奖励缺陷
3. 再收窄：我们提出DTMF解耦框架
4. 收窄到两个模块：DA-BHF（电池侧退化过滤）+ TADSP（电网侧拓扑感知安全投影）
5. 收窄到方法创新：active constraint selection → O(n²)→O(k·n)
6. 底部最窄：1-3个headline实验结果 + 一句话意义

---

# 第三部分：摘要完整结构（逐句规划）

**推荐结构**: 方案 A (Background → Gap → Method → Results → Significance)

**理由**: 
- 方案B将Method拆得太细（Module details在Abstract中不需要）
- 方案C将Motivation和Decoupled design拆开，但这两个概念在逻辑上应连续
- 方案A是IEEE TSG/Applied Energy最常见的结构，审稿人最熟悉

---

## 逐句规划

### Sentence 1: 问题域与双重挑战

```
目标: 建立V2G调度场景并引入电池退化与电网电压安全两个核心挑战
应该写:
  - V2G bidirectional power exchange的基本事实
  - battery degradation与voltage stability是two critical concerns
  - 两者operate on different physical scales（电池=per-EV electrochemical, 电网=per-bus power flow）
不应该写:
  - 过于详细的V2G定义
  - 具体数值
  - "with the rapid development of EVs" 类套话
关键词: V2G dispatch, battery degradation, distribution network voltage safety, different physical scales
句式模板: 
  "Vehicle-to-grid (V2G) dispatch requires balancing ... while ensuring ..., two concerns that operate on fundamentally different physical scales."
```

---

### Sentence 2: 现有方法不足

```
目标: 指出RL方法将多目标压缩为标量奖励的根本缺陷
应该写:
  - "existing DRL methods encode ... as weighted terms in a scalar reward"
  - "lack per-action safety guarantees"
  - "cannot be independently adjusted without retraining"
不应该写:
  - 列举具体论文
  - 引用
  - "most existing methods" — 过于绝对
关键词: scalar reward function, per-action safety guarantee, independent adjustment, retraining
句式模板:
  "Existing deep reinforcement learning (DRL) approaches typically encode battery health, voltage constraints, and economic objectives into a scalar reward function, which provides no per-action safety guarantee and prevents independent adjustment of protection stringency without retraining."
```

---

### Sentence 3: 提出DTMF框架

```
目标: 引出解耦双模块框架的核心设计思想
应该写:
  - "Decoupled Two-Module Framework (DTMF)"
  - "separates battery-side degradation protection from grid-side safety enforcement"
  - "two sequentially operating, fully decoupled modules"
不应该写:
  - 两个模块的内部细节
  - "novel" 或 "first" 等自标榜词汇
  - 公式
关键词: Decoupled Two-Module Framework, separate, independently operable
句式模板:
  "This paper proposes a Decoupled Two-Module Framework (DTMF) that separates EV-level battery health protection from bus-level grid safety enforcement through two sequentially operating, independently configurable modules."
```

---

### Sentence 4: DA-BHF（模块一）

```
目标: 简要描述电池侧退化过滤模块的核心机制
应该写:
  - "Degradation-Aware Battery Health Filter (DA-BHF)"
  - "explicit degradation cost model"
  - "blocks discharge actions whose estimated capacity fade cost exceeds revenue"
  - "independently configurable without retraining the RL policy"
不应该写:
  - 退化成本公式 C_deg = E_disch × c_kWh × (1 + β_soc...)
  - SOC risk factor的具体定义
  - departure urgency indicator
  - gating function的具体形式
  - hyperparameter值
关键词: degradation-aware, explicit degradation cost model, per-action gating, independently configurable
句式模板:
  "Module 1, the Degradation-Aware Battery Health Filter (DA-BHF), employs an explicit degradation cost model to evaluate each discharge action individually, blocking those whose estimated capacity fade cost exceeds the anticipated revenue, with protection intensity independently adjustable without retraining the underlying policy."
```

---

### Sentence 5: TADSP + 核心方法创新（模块二）

```
目标: 描述电网侧安全投影模块及其核心方法创新（active constraint selection）
应该写:
  - "Topology-Aware Differentiable Safety Projection (TADSP)"
  - "linearized voltage sensitivity model"
  - "differentiable safety projection"
  - **"topology-aware active constraint selection"（核心方法贡献）**
  - "reduces online computational complexity from O(n²) to O(k·n)"（复杂度主张）
不应该写:
  - K-matrix
  - Ray-CBF
  - bus risk scoring function (score_b公式)
  - UV rescue
  - joint projection
  - VSDG
关键词: topology-aware, differentiable safety projection, active constraint selection, O(n²) to O(k·n)
句式模板:
  "Module 2, the Topology-Aware Differentiable Safety Projection (TADSP), applies a linearized voltage sensitivity model with differentiable safety projection to maintain voltage feasibility. Its key methodological contribution is a topology-aware active constraint selection strategy that reduces online safety projection complexity from O(n²) to O(k·n) by dynamically identifying only the most critical buses for monitoring."
```

---

### Sentence 6: 实验结果

```
目标: 给出1-3个headline quantitative results
应该写:
  - degradation reduction (Module 1的核心贡献)
  - voltage maintained near baseline (Module 2的核心贡献)
  - constraint reduction ratio (scalability证据)
  - 使用占位符 [DEGRADATION_RESULT_PLACEHOLDER] 等
不应该写:
  - 超过3个数值
  - satisfaction/profit的细微变化
  - 消融实验的详细分组(A/B/C/D)
  - "significantly outperforms all baselines"
  - "dramatically improves"
关键词: reduces, maintains, achieves, comparable to, constraint reduction
句式模板:
  "Experimental results on a 34-bus V2G distribution network demonstrate that DTMF reduces battery degradation by [DEGRADATION_PLACEHOLDER]%, maintains voltage violation counts within [VOLTAGE_PLACEHOLDER]% of the TD3 baseline, and achieves a constraint reduction ratio of [CRR_PLACEHOLDER]% through active constraint selection, while preserving user satisfaction and system profit at comparable levels."
```

---

### Sentence 7: 方法意义（可选，视字数而定）

```
目标: 点明方法的更广泛意义
应该写:
  - decoupled architecture的部署灵活性
  - 适用于不同规模配电网的可扩展性
不应该写:
  - 过于宏大的claim ("revolutionizes V2G dispatch")
  - 未来工作
  - "this work opens new avenues for ..." 
关键词: scalable deployment, decoupled architecture, independent tuning
句式模板:
  "The decoupled architecture enables independent tuning and scalable deployment of battery protection and grid safety enforcement across distribution networks of varying scales."
```

---

## 整体字数估算

| 句子 | 估计词数 |
|------|---------|
| S1 (Problem & Challenges) | ~30–35 |
| S2 (Existing Limitations) | ~30–35 |
| S3 (Proposed DTMF) | ~25–30 |
| S4 (DA-BHF) | ~30–35 |
| S5 (TADSP + Innovation) | ~35–40 |
| S6 (Results) | ~35–40 |
| S7 (Significance) | ~15–20 |
| **Total** | **~200–235** |

注：若需控制在150–200词以内，S7可裁撤，S4和S5各缩减5词。

---

# 第四部分：结果占位策略

## 4.1 必须进入摘要的结果

| 结果 | 理由 | 占位符 |
|------|------|--------|
| Degradation reduction % | Primary claim of Module 1 | [DEGRADATION_PLACEHOLDER]% |
| Voltage violation relative to baseline | Primary claim of Module 2 (baseline-preserving) | [VOLTAGE_PLACEHOLDER]% |
| CRR (Constraint Reduction Ratio) | Core method innovation evidence | [CRR_PLACEHOLDER]% |

## 4.2 可以不放摘要的结果

| 结果 | 理由 |
|------|------|
| Satisfaction绝对值 | 属于"preserved"范畴，不是主要claim |
| Profit变化 | floor constraint, 不是optimization target |
| Runtime绝对值 | CRR已经足够体现可扩展性 |
| 消融实验分组数据 | 属于Chapter 4内部，Abstract不需要 |
| 收敛曲线相关数据 | Chapter 4.7的辅助性分析 |

## 4.3 最多写3个结果数值

理由：
- 文献中IEEE TSG/Applied Energy摘要最多包含3个数值
- 超过3个数值会使Abstract变成结果表
- 3个数值恰好对应三个核心主张：degradation (M1) + voltage-preserving (M2) + scalability (CRR)

## 4.4 结果排序

```
1. Degradation reduction ← 最重要（M1的核心贡献）
2. Voltage baseline-preserving ← 第二重要（M2的叙事核心）
3. CRR ← 方法创新的量化证据
```

## 4.5 结果表达模板

```
Degradation:
  ✓ "reduces battery degradation by [DEG]%" 
  ✗ "achieves superior battery health"
  ✗ "solves battery degradation"

Voltage:
  ✓ "maintains voltage violations within [VOL]% of the TD3 baseline"
  ✓ "preserves baseline-level voltage safety"
  ✗ "significantly reduces voltage violations"
  ✗ "dramatically improves voltage safety"

CRR:
  ✓ "achieves a constraint reduction ratio of [CRR]%"
  ✓ "reduces safety projection complexity from O(n²) to O(k·n)"
  ✗ "enables real-time safety projection for large-scale networks" (too vague)
```

---

# 第五部分：摘要风格建议

## 5.1 推荐长度

**推荐: 180–220 words**

理由:
- IEEE PES Author's Kit建议~150–200 words
- 我们的方法有6个需要提及的元素（DA-BHF, TADSP, active constraint selection, O(n²)→O(k·n), decoupling, 3 results），150 words过于紧张
- 两个模块 + 一个核心方法创新 + 三个结果，200–220 words比较合适
- Applied Energy对摘要更宽容（常允许200–250 words）

## 5.2 推荐语气

```
基调: Confident but measured（自信但有分寸）
动词: proposes, employs, applies, demonstrate, achieves, maintains, enables
避免: dramatically, significantly（除非有严格统计检验支持）, first-ever, groundbreaking
```

## 5.3 常用动词（来自文献统计）

| 功能 | 推荐动词 | 禁用动词 |
|------|---------|---------|
| 提出方法 | propose, present, introduce | claim, assert |
| 方法作用 | employ, apply, leverage, exploit | utilize (过于正式) |
| 展示结果 | demonstrate, show, indicate | prove (过于绝对) |
| 达到效果 | achieve, attain | guarantee (除非有理论证明) |
| 保持水平 | maintain, preserve, keep | — |
| 降低/改善 | reduce, mitigate, improve | solve, eliminate, resolve |

## 5.4 禁用表述

```
禁止:
- "novel" (IEEE TSG近年论文罕见使用)
- "first" (除非你能100%证明是first)
- "significantly outperforms all baselines"
- "solves the fundamental challenge of ..."
- "revolutionizes V2G dispatch"
- "dramatically improves"
- "achieves superior performance across all metrics"
- "state-of-the-art" (除非你有SOTA对比)
```

## 5.5 结构连接词

```
不使用 "firstly, secondly, thirdly" 或 "first, second, third"
使用隐性逻辑连接：
  "However, ..." (Gap引入)
  "This paper proposes ..." (方法引入)
  "Module 1 ... Module 2 ..." (并列模块)
  "Experimental results demonstrate ..." (结果引入)
```

## 5.6 不使用contribution list

在Abstract中不写成 "The contributions are: 1) ... 2) ... 3) ..." 的形式 — 这是Introduction的写法。Abstract应该是连贯的散文式段落。

---

# 第六部分：审稿人风险分析

## 6.1 最容易被质疑的点

| # | 风险点 | 严重程度 | 防御策略 |
|---|--------|---------|---------|
| 1 | "decoupled"是否真的decoupled？如果没有M2，voltage会怎样？ | 🔴 High | 必须在Chapter 4.3 Ablation中有B (M1 Only) 和 D (M2 Only)的数据支撑 |
| 2 | O(n²)→O(k·n)的理论分析是否与实验结果一致？ | 🔴 High | 必须在Chapter 4.6中有runtime实验数据支撑 |
| 3 | "baseline-preserving"是否意味着M2基本没用？ | 🟡 Medium | 需要说清楚：M2的价值在于M1削弱放电support后**保持**voltage不退化，而非独立降低voltage |
| 4 | degradation cost model的参数是否可泛化？ | 🟡 Medium | 需要在Chapter 4.8 Discussion中讨论参数敏感性和局限性 |
| 5 | 34-bus的结论是否可推广到更大网络？ | 🟡 Medium | 需要在Chapter 5 Conclusion的future work中明确指出 |

## 6.2 容易overclaim的表述

```
以下是Abstract中最容易overclaim的3个位置：

位置1: S1 (Problem statement)
  Overclaim: "V2G dispatch faces the fundamental challenge of simultaneously optimizing ..."
  Safer: "V2G dispatch requires balancing battery degradation and grid voltage safety, two concerns operating on different physical scales."

位置2: S2 (Existing method limitations)
  Overclaim: "All existing DRL methods fail to provide per-action safety guarantees."
  Safer: "Existing DRL approaches typically encode these objectives as weighted reward terms, which provides no per-action safety guarantee."

位置3: S6 (Results)
  Overclaim: "DTMF significantly outperforms all baselines on all metrics."
  Safer: "DTMF reduces battery degradation by [DEG]% while maintaining voltage violations within [VOL]% of the baseline, with user satisfaction and profit at comparable levels."
```

## 6.3 如何避免像学生论文

| 学生论文特征 | 期刊论文特征 | 我们的应对 |
|-------------|-------------|-----------|
| "With the rapid development of EVs..." | 直接进入问题 | 从V2G的技术挑战切入 |
| "This paper proposes a novel framework..." | "This paper proposes a framework..." | 不加"novel" |
| "The main contributions are: 1)... 2)..." | 贡献融入Introduction，Abstract中不列举 | Abstract用散文式段落 |
| "Extensive experiments show that..." | "Experimental results demonstrate..." | 用"demonstrate"替代"show" |
| 结果堆砌（5+个数值） | 精选1-3个headline | 控制在3个以内 |
| 在Abstract中写未来工作 | Abstract不写未来工作 | S7只写意义，不写"future work" |

## 6.4 如何避免与Introduction/Conclusion重复

```
Abstract vs Introduction:
  - Abstract: 无引用，无文献综述，结果浓缩为1-2句
  - Introduction: 有引用，有文献定位，结果仅在contribution items中以placeholder概述
  → 区分策略: Abstract的结果表述可以比Introduction更精炼、更叙事化

Abstract vs Conclusion:
  - Abstract: 问题→方法→结果→意义（前瞻视角）
  - Conclusion: 方法总结→关键发现→未来工作（回顾视角）  
  → 区分策略: Abstract的S6可用"demonstrate that..."（前瞻），Conclusion用"结果表明..."（回顾）
```

---

# 第七部分：最终可执行提纲

---

## ABSTRACT 最终结构 V1.0

```
┌─────────────────────────────────────────────────────┐
│ SENTENCE 1 (≈30 words)                              │
│ Vehicle-to-grid dispatch requires balancing battery │
│ degradation and distribution network voltage safety,│
│ two concerns operating on fundamentally different   │
│ physical scales — per-vehicle electrochemical aging │
│ versus per-bus power-flow constraints.              │
├─────────────────────────────────────────────────────┤
│ SENTENCE 2 (≈30 words)                              │
│ Existing deep reinforcement learning approaches     │
│ encode these objectives as weighted terms in a      │
│ scalar reward function, providing no per-action     │
│ safety guarantee and preventing independent         │
│ adjustment of protection stringency.                │
├─────────────────────────────────────────────────────┤
│ SENTENCE 3 (≈28 words)                              │
│ This paper proposes a Decoupled Two-Module          │
│ Framework (DTMF) that separates battery-side        │
│ degradation protection from grid-side safety        │
│ enforcement through two sequentially operating,     │
│ independently configurable modules.                 │
├─────────────────────────────────────────────────────┤
│ SENTENCE 4 (≈32 words)                              │
│ Module 1, the Degradation-Aware Battery Health      │
│ Filter (DA-BHF), employs an explicit degradation    │
│ cost model to block discharge actions whose         │
│ estimated capacity fade cost exceeds revenue,       │
│ with protection intensity independently adjustable  │
│ without retraining the policy.                      │
├─────────────────────────────────────────────────────┤
│ SENTENCE 5 (≈38 words)                              │
│ Module 2, the Topology-Aware Differentiable Safety  │
│ Projection (TADSP), maintains voltage feasibility   │
│ via a linearized sensitivity model with             │
│ differentiable safety projection; its key innovation│
│ is a topology-aware active constraint selection     │
│ strategy that reduces online safety projection      │
│ complexity from O(n²) to O(k·n).                    │
├─────────────────────────────────────────────────────┤
│ SENTENCE 6 (≈38 words)                              │
│ Experiments on a 34-bus V2G distribution network    │
│ demonstrate that DTMF reduces battery degradation   │
│ by [DEGRADATION_PLACEHOLDER]%, maintains voltage    │
│ violations within [VOLTAGE_PLACEHOLDER]% of the     │
│ TD3 baseline, and achieves a constraint reduction   │
│ ratio of [CRR_PLACEHOLDER]% through active          │
│ constraint selection, while user satisfaction and   │
│ system profit remain at comparable levels.          │
├─────────────────────────────────────────────────────┤
│ SENTENCE 7 (≈18 words, OPTIONAL)                    │
│ The decoupled architecture enables independent      │
│ tuning and scalable deployment across distribution  │
│ networks of varying scales.                         │
└─────────────────────────────────────────────────────┘

TOTAL: ≈200–214 words (含S7) / ≈182–196 words (不含S7)
```

---

## 当数据确认后，需要填入的三个占位符

| 占位符 | 预期来源 | 预期范围 |
|--------|---------|---------|
| [DEGRADATION_PLACEHOLDER]% | Chapter 4.4 消融实验Full DTMF vs Pure TD3的deg reduction | 预计20-40% |
| [VOLTAGE_PLACEHOLDER]% | Chapter 4.5 Full DTMF volt vs baseline volt的相对差异 | 预计±5-15% |
| [CRR_PLACEHOLDER]% | Chapter 4.6 最优k值对应的CRR = 1 - k/34 | 预计50-85% (k=5-16) |

---

## 摘要写作checklist

在正式撰写Abstract正文前，请确认：

```
[ ] Chapter 4.4的deg数据已确认（Full DTMF vs baseline的degradation reduction %）
[ ] Chapter 4.5的volt数据已确认（Full DTMF vs baseline的voltage violation差异）
[ ] Chapter 4.6的top-k最优k值已确认（哪个k在安全保持和计算效率之间最优）
[ ] 三个占位符已替换为实际数值
[ ] 结果叙事与原数据方向一致（不overclaim, 不understate）
[ ] 与Chapter 1 Introduction的contribution items结果数值一致
[ ] 与Chapter 5 Conclusion的结果数值一致
[ ] 180-220 words的词数范围内
[ ] 无引用、无公式、无缩写
[ ] 单段式（无分段）
```

---

## 附录: 摘要草稿的三种写法（供后续选择）

### 版本A: 标准型 (约190 words)
完全按上述7句结构，不包含S7。适合IEEE TSG。

### 版本B: 扩展型 (约215 words)  
包含S7，在S4-S5之间加入1句说明两个模块的物理域区分（"These two modules act on different physical domains—battery-side electrochemical versus grid-side power-flow—and share no parameters or gradients"）。适合Applied Energy。

### 版本C: 紧凑型 (约160 words)
合并S3-S5为一句："This paper proposes a Decoupled Two-Module Framework (DTMF) comprising a Degradation-Aware Battery Health Filter that blocks high-cost discharges via an explicit degradation model, and a Topology-Aware Differentiable Safety Projection that maintains voltage feasibility through active constraint selection, reducing safety projection complexity from O(n²) to O(k·n)."

**推荐先写版本A，然后根据目标期刊的要求微调。**

---

*报告完成日期: 2026-05-18*
*下一步: 等实验数据确认后，即可根据此提纲撰写Abstract正文V1*
