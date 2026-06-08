# CLAUDE.md
# V2G Experiment Protocol (Paper Reproducibility Standard)

Version: v1.0
Project: DTMF (Decoupled Two-Module Framework)
Purpose:
Ensure every experiment is reproducible, comparable, and aligned with the paper narrative.

==================================================
0. Core Principle
==================================================

One experiment = One purpose = One changed variable.

Everything else must remain unchanged.

Experiment results are only valid if:
- identical environment
- identical evaluation protocol
- identical metrics
- identical scenario
- controlled variable isolation

Do NOT optimize multiple variables simultaneously.

==================================================
1. Experiment Freeze (Must NOT Change)
==================================================

These settings are globally frozen.

### Environment

Simulator:
EV2Gym

Power Flow Solver:
Laurent

Network:
IEEE 34-bus

Charging Ports:
150

Maximum EV:
300

Time Resolution:
15 min/step

Episode Length:
300 steps

Evaluation Episodes:
25

Primary Seed:
0

==================================================
2. Scenario Freeze (Must NOT Change)
==================================================

To guarantee comparability.

Freeze:

- EV arrival distribution
- EV departure distribution
- Load profile
- Electricity price profile
- Renewable profile (if used)
- Network topology
- Scenario generation logic

If any item changes:

→ MUST create new scenario version.

Naming:

SCENARIO_V1
SCENARIO_V2

Never overwrite.

==================================================
3. Evaluation Protocol (Must NOT Change)
==================================================

All final experiments use:

Evaluation Episodes:
25

Checkpoint:
Final checkpoint only

Statistics:
mean ± std

Evaluation Frequency:
Fixed

All methods must use:

same evaluator
same scenario
same random seed set

Forbidden:

different evaluator
different episode count
manual cherry-pick

==================================================
4. Experiment Matrix (Paper Standard)
==================================================

All experiments must map to one matrix entry.

A:
Pure TD3

M1:
OFF

M2:
OFF

Purpose:
Baseline


B:
DA-BHF Only

M1:
ON

M2:
OFF

Purpose:
Battery contribution


C:
TADSP Only

M1:
OFF

M2:
ON

Purpose:
Safety contribution


D:
Full DTMF

M1:
ON

M2:
ON

Purpose:
Full method


Do NOT invent new experiment names.

==================================================
5. Controlled Variables
==================================================

Allowed to change:

Top-k
SOC threshold
beta
alpha
safety threshold
reward weight
hyperparameters

Only ONE category per experiment.

Forbidden:

change reward + top-k
change topology + threshold
change evaluator + method

==================================================
6. Experiment Naming Convention
==================================================

Format:

EXP_<DATE>_<CATEGORY>_<DETAIL>

Examples:

EXP_20260520_ABLATION_M1

EXP_20260520_TOPK_K10

EXP_20260520_RUNTIME

EXP_20260521_SEED0

EXP_20260521_THRESHOLD_03


Rules:

UPPERCASE only

No:

final
final_v2
new_final
test123

==================================================
7. Experiment Metadata (Required)
==================================================

Each experiment must record:

Experiment ID

Goal

Git Commit

Checkpoint

Config

Scenario

Seed

Start Time

End Time

Output Folder

Example:

Experiment:
EXP_20260520_TOPK_K10

Commit:
abc123

Checkpoint:
step1000000.pt

Config:
v2g_grid_150_300

Scenario:
SCENARIO_V1

Seed:
42

==================================================
8. Metrics Definition (Frozen)
==================================================

Primary:

battery_degradation ↓

Secondary:

voltage_violation ↓

satisfaction ↑

profit ↑

total_reward ↑


Additional:

bh_block_rate

discharge_ratio

under_voltage

over_voltage

ray_lambda

inference_time

Do NOT redefine metrics.

==================================================
9. Top-k Sweep Protocol
==================================================

Required values:

k:

33
25
20
15
10
5

Record:

CRR

degradation

voltage_violation

profit

satisfaction

inference_time


Top-k experiments:

Inference only.

NO retraining.

==================================================
10. Logging Rules
==================================================

Save:

config

console

evaluation

metrics

checkpoint

plots


Folder:

results/

experiment_logs/

Never overwrite.

==================================================
11. Result Acceptance Rules
==================================================

Experiment result is valid only if:

completed

logged

reproducible

comparable


Reject results if:

config mismatch

missing metadata

manual selection

evaluation changed

==================================================
12. Paper Alignment (Reference Only)
==================================================

Experiment → Chapter Mapping

4.2
Overall Performance

TABLE 4-2


4.3
Ablation

TABLE 4-3


4.4
Battery

TABLE 4-4


4.5
Safety

TABLE 4-5


4.6
Top-k

TABLE 4-6


4.7
Convergence

TABLE 4-7


Do not design experiments outside paper objectives.

==================================================
13. Forbidden Behaviors
==================================================

DO NOT:

change multiple variables

modify evaluator

overwrite checkpoints

rerun until desired result

report best seed only

remove failed runs

change metric definitions


Always preserve raw outputs.

==================================================
END