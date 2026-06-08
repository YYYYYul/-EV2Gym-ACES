# DTMF Overall Architecture: Literature Style Notes

Generated for Fig. 3-1 after searching recent EV/V2G reinforcement-learning,
safe-RL, and power-system-control papers.

## Papers Reviewed

1. Orfanoudakis et al., *Physics-Informed Reinforcement Learning for Large-Scale EV Smart Charging Considering Distribution Network Voltage Constraints*, arXiv:2510.12335, 2025. https://arxiv.org/abs/2510.12335
2. Wang et al., *Reinforcement Learning for Vehicle-to-Grid Voltage Regulation: Single-Hub to Multi-Hub Coordination with Battery-Aware Constraints*, arXiv:2603.07237, 2026. https://arxiv.org/abs/2603.07237
3. Chen and Shi, *A Deep Reinforcement Learning-Based Charging Scheduling Approach with Augmented Lagrangian for Electric Vehicle*, arXiv:2209.09772, 2022. https://arxiv.org/abs/2209.09772
4. Vu et al., *Barrier Function-based Safe Reinforcement Learning for Emergency Control of Power Systems*, arXiv:2103.14186, 2021. https://arxiv.org/abs/2103.14186
5. Fujimoto et al., *Addressing Function Approximation Error in Actor-Critic Methods*, ICML/PMLR, 2018. https://proceedings.mlr.press/v80/fujimoto18a.html
6. Zhang et al., *Intelligent Electric Vehicle Charging Recommendation Based on Multi-Agent Reinforcement Learning*, arXiv:2102.07359, 2021. https://arxiv.org/abs/2102.07359

## Style Observations

- Most RL-control architecture figures use a closed loop: state/observation enters
  the policy, action enters the simulator or physical system, and reward/next state
  returns through a dashed feedback arrow.
- Power-system safety figures separate learned policy blocks from deterministic
  safety or physics blocks, often using color families to distinguish algorithmic
  roles from physical constraints.
- EV/V2G papers tend to show the environment explicitly because the simulator,
  grid topology, price/load signal, SOC, and user satisfaction are part of the
  method's evidence chain.
- Actor-critic papers typically keep network internals compact. A small layer strip
  is enough; large neural-network drawings distract from the method contribution.
- Safe-RL and CBF-style figures emphasize the safety layer as an inserted module,
  not as part of the reward alone. This supports showing TADSP as a deterministic
  post-policy projection layer.

## Design Decision for DTMF

The final figure uses a schematic-led composite rather than a dense algorithm panel.
It keeps the full action path visible:

`State -> TD3 actor -> a_raw -> DA-BHF -> a_health -> TADSP -> a_safe -> EV2Gym`.

DA-BHF is blue for the EV/battery scale, TADSP is warm red for the grid/voltage
scale, and the top-k contribution is green. The two module boxes are intentionally
parallel in geometry to reinforce the paper's central claim: the two modules are
sequential, independent, and physically decoupled.
