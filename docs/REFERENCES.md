# Project Literature References (Verified Bibliography)

Master bibliography for the joint project (`MultiAgent_MetaRL_Project` × `memory-MARL`), preserving original proposal/spec IDs (`R01–R11`) and cataloging all papers referenced during experimental design, novelty audits, and cross-disciplinary exploration.

> **Usage note:** All arXiv IDs, venues, and author lists below were fact-checked against primary sources (2026-11-29). For the 5-page NeurIPS report, select the subset directly cited in text (`Core` + `Symmetry/Equivariance` + `Exploration/Memory`).

---

## 1. Proposal Core, Meta-RL & Multi-Agent Meta-RL (`R01–R19`)

| ID | Role / Connection to Project | Citation | Link |
|---|---|---|---|
| **R01** | Proposal core (self-play Meta-RL) | Mali, I. G. (2026). *Self-Play Meta-Reinforcement Learning in Multi-Agent Games*. Acta Universitatis Sapientiae, Informatica. | [Springer](https://link.springer.com/article/10.1007/s44427-026-00021-y) |
| **R02** | Proposal core (`RL²` recurrent Meta-RL) | Duan, Y., Schulman, J., Chen, X., Bartlett, P. L., Sutskever, I., & Abbeel, P. (2016). *RL²: Fast Reinforcement Learning via Slow Reinforcement Learning*. arXiv:1611.02779. | [arXiv](https://arxiv.org/abs/1611.02779) |
| **R03** | Proposal core (multi-agent meta-PG) | Kim, D. K., Liu, M., Riemer, M., Sun, C., Abdulhai, M., Habibi, G., Lopez-Cot, S., Tesauro, G., & How, J. P. (2021). *A Policy Gradient Algorithm for Learning to Learn in Multiagent Reinforcement Learning (Meta-MAPG)*. ICML 2021, PMLR 139. | [PMLR](https://proceedings.mlr.press/v139/kim21g.html) |
| **R04** | Proposal core (MARL meta-representations) | Zhang, S., Shen, L., & Han, L. (2023). *Learning Meta Representations for Agents in Multi-Agent Reinforcement Learning*. CoLLAs 2023, PMLR 232. | [PMLR](https://proceedings.mlr.press/v232/zhang23a.html) |
| **R05** | Proposal core (task similarity theory; `λ-Sweep`) | Mao, W., Qiu, H., Wang, C., Franke, H., Kalbarczyk, Z., Iyer, R., & Başar, T. (2023). *Multi-Agent Meta-Reinforcement Learning: Sharper Convergence Rates with Task Similarity*. NeurIPS 2023. | [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d1b1a091088904cbc7f7faa2b45c8f36-Abstract-Conference.html) |
| **R06** | Meta-exploration failure (`E-RL²`) | Stadie, B., Yang, G., Houthooft, R., Chen, P., Duan, Y., Wu, Y., Abbeel, P., & Sutskever, I. (2018). *Some Considerations on Learning to Explore via Meta-Reinforcement Learning (E-RL²)*. arXiv:1803.01118. | [arXiv](https://arxiv.org/abs/1803.01118) |
| **R07** | Decoupling exploration & exploitation (`Layer 2`) | Liu, E. Z., Raghunathan, A., Liang, P., & Finn, C. (2021). *Decoupling Exploration and Exploitation for Meta-Reinforcement Learning without Sacrifices (DREAM)*. ICML 2021, PMLR 139. | [PMLR](https://proceedings.mlr.press/v139/liu21s.html) |
| **R08** | Meta-exploration gradient | Xu, T., Liu, Q., Zhao, L., & Peng, J. (2018). *Learning to Explore via Meta-Policy Gradient*. ICML 2018, PMLR 80. | [PMLR](https://proceedings.mlr.press/v80/xu18d.html) |
| **R09** | Bayes-adaptive belief / aux (`VariBAD`, `R3`) | Zintgraf, L., Shiarlis, K., Igl, M., Schulze, S., Gal, Y., Hofmann, K., & Whiteson, S. (2020). *VariBAD: A Very Good Method for Bayes-Adaptive Deep RL via Meta-Learning*. ICLR 2020. | [arXiv](https://arxiv.org/abs/1910.08348) |
| **R10** | Bilevel auxiliary discovery (`U3-A`) | Veeriah, V., Hessel, M., Xu, Z., Rajendran, J., Lewis, R. L., Oh, J., van Hasselt, H. P., Silver, D., & Singh, S. (2019). *Discovery of Useful Questions as Auxiliary Tasks*. NeurIPS 2019. | [NeurIPS](https://papers.nips.cc/paper/2019/hash/10ff0b5e85e5b85cc3270b0f1b0a62b9-Abstract.html) |
| **R11** | Meta-learned intrinsic rewards (`U3-A`) | Zheng, Z., Oh, J., & Singh, S. (2018). *On Learning Intrinsic Rewards for Policy Gradients*. NeurIPS 2018. | [NeurIPS](https://papers.nips.cc/paper/2018/hash/51de85ddd068f0bc787691d356176df9-Abstract.html) |
| **R12** | Concurrent recurrent Meta-RL | Wang, J. X., Kurth-Nelson, Z., Tirumala, D., Soyer, H., Leibo, J. Z., Munos, R., Blundell, C., Kumaran, D., & Botvinick, M. (2016). *Learning to Reinforcement Learn*. arXiv:1611.05763. | [arXiv](https://arxiv.org/abs/1611.05763) |
| **R13** | Gradient-based Meta-RL (`U3-B`, `MAML2`) | Finn, C., Abbeel, P., & Levine, S. (2017). *Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks (MAML)*. ICML 2017, PMLR 70. | [arXiv](https://arxiv.org/abs/1703.03400) |
| **R14** | Comprehensive Meta-RL taxonomy | Beck, J., Vuorio, R., Liu, E. Z., Xiong, Z., Zintgraf, L., Finn, C., & Whiteson, S. (2023). *A Survey of Meta-Reinforcement Learning*. arXiv:2301.08028. | [arXiv](https://arxiv.org/abs/2301.08028) |
| **R15** | Non-stationary / competitive Meta-MARL (`Exp 6C`) | Al-Shedivat, M., Bansal, T., Burda, Y., Sutskever, I., Mordatch, I., & Abbeel, P. (2018). *Continuous Adaptation via Meta-Learning in Nonstationary and Competitive Environments*. ICLR 2018. | [arXiv](https://arxiv.org/abs/1710.03641) |
| **R16** | Opponent shaping confound (Part 1) | Foerster, J., Chen, R. Y., Al-Shedivat, M., Whiteson, S., Abbeel, P., & Mordatch, I. (2018). *Learning with Opponent-Learning Awareness (LOLA)*. AAMAS 2018. | [arXiv](https://arxiv.org/abs/1709.04326) |
| **R17** | Model-free opponent shaping (Part 1 / `Exp 6C`) | Lu, C., Willi, T., Schroeder de Witt, C., & Foerster, J. (2022). *Model-Free Opponent Shaping (M-FOS)*. ICML 2022, PMLR 162. | [arXiv](https://arxiv.org/abs/2205.01447) |
| **R18** | Meta-gradient RL & TD instability (`U3-A`) | Xu, Z., van Hasselt, H. P., & Silver, D. (2018). *Meta-Gradient Reinforcement Learning*. NeurIPS 2018. | [arXiv](https://arxiv.org/abs/1805.09801) |
| **R19** | Off-policy posterior sampling Meta-RL (`PEARL`) | Rakelly, K., Zhou, A., Finn, C., Levine, S., & Quillen, D. (2019). *Efficient Off-Policy Meta-Reinforcement Learning via Probabilistic Context Variables (PEARL)*. ICML 2019, PMLR 97. | [arXiv](https://arxiv.org/abs/1903.08254) |

---

## 2. Exploration Bottlenecks, Memorization, Memory & Model-Based Meta-RL (`R20–R24`)

| ID | Role / Connection to Project | Citation | Link |
|---|---|---|---|
| **R20** | Meta-exploration failure in sparse/BAMDP (`HyperX`) | Zintgraf, L., Feng, L., Lu, C., Igl, M., Hartikainen, K., Hofmann, K., & Whiteson, S. (2021). *Exploration in Approximate Hyper-State Space for Meta Reinforcement Learning (HyperX)*. ICML 2021, PMLR 139. | [arXiv](https://arxiv.org/abs/2010.01062) |
| **R21** | Memorization / non-adaptation in meta-learning (`Shortcut`) | Yin, M., Tucker, G., Zhou, M., Levine, S., & Finn, C. (2020). *Meta-Learning without Memorization*. ICLR 2020. | [arXiv](https://arxiv.org/abs/1912.03820) |
| **R22** | Model-based Meta-RL + MPC planning (`Exp 4` contrast) | Nagabandi, A., Clavera, I., Liu, S., Fearing, R. S., Abbeel, P., & Levine, S. (2019). *Learning to Adapt in Dynamic, Real-World Environments Through Meta-Reinforcement Learning*. ICLR 2019. | [arXiv](https://arxiv.org/abs/1803.11347) |
| **R23** | Episodic memory + Meta-RL (`memory-MARL`) | Ritter, S., Wang, J. X., Kurth-Nelson, Z., Jayakumar, S. M., Hassabis, D., & Botvinick, M. (2018). *Been There, Done That: Meta-Learning with Episodic Recall*. ICML 2018, PMLR 80. | [arXiv](https://arxiv.org/abs/1805.09692) |
| **R24** | Hypernetwork conditioning in Meta-RL (`memory-MARL`) | Beck, J., Jackson, M. T., Vuorio, R., & Whiteson, S. (2022). *Hypernetworks in Meta-Reinforcement Learning*. CoRL 2022, PMLR 205. | [arXiv](https://arxiv.org/abs/2210.11348) |

---

## 3. Symmetries, Equivariance, Zero-Shot Coordination & Symmetry Breaking (`R25–R36`)

*Primary literature cluster directly contrasted with our 2×2 mechanism dissection (`slot_unshared_pool_aug`), private-label reversal (`forced_bridge`), `Equiv-MAML2` symmetry trap, and Stage 1 `Equiv-Untie MAML2`.*

| ID | Role / Connection to Project | Citation | Link |
|---|---|---|---|
| **R25** | Symmetry relabeling for ZSC (`Other-Play`) | Hu, H., Lerer, A., Peysakhovich, A., & Foerster, J. (2020). *"Other-Play" for Zero-Shot Coordination*. ICML 2020, PMLR 119. | [arXiv](https://arxiv.org/abs/2003.02979) |
| **R26** | Label-Free Coordination formalism (`independent_partner_labels`) | Treutlein, J., Dennis, M., Oesterheld, C., & Foerster, J. (2021). *A New Formalism, Method and Open Issues for Zero-Shot Coordination*. ICML 2021, PMLR 139. | [arXiv](https://arxiv.org/abs/2106.06613) |
| **R27** | Group equivariant RL foundations | van der Pol, E., Worrall, D. E., van Hoof, H., Oliehoek, F. A., & Welling, M. (2020). *MDP Homomorphic Networks: Group Symmetries in Reinforcement Learning*. NeurIPS 2020. | [arXiv](https://arxiv.org/abs/2006.16908) |
| **R28** | Action/obs permutation symmetries in black-box Meta-RL (`SymLA`) | Kirsch, L., Flennerhag, S., van Hasselt, H., Friesen, A., Oh, J., & Chen, Y. (2022). *Introducing Symmetries to Black Box Meta Reinforcement Learning*. AAAI 2022. | [arXiv](https://arxiv.org/abs/2109.10781) |
| **R29** | Equivariant architectures for MARL ZSC | Muglich, D., Schroeder de Witt, C., van der Pol, E., Whiteson, S., & Foerster, J. N. (2022). *Equivariant Networks for Zero-Shot Coordination*. NeurIPS 2022. | [arXiv](https://arxiv.org/abs/2210.12124) |
| **R30** | Meta-learning symmetry sharing (`MSR / MSR-Joint`; closest MAML contrast) | Zhou, A., Knowles, T., & Finn, C. (2021). *Meta-Learning Symmetries by Reparameterization*. ICLR 2021. | [arXiv](https://arxiv.org/abs/2007.02933) |
| **R31** | Soft equivariance via residual pathway prior (`RPP`) | Finzi, M., Benton, G., & Wilson, A. G. (2021). *Residual Pathway Priors for Soft Equivariance Constraints*. NeurIPS 2021. | [arXiv](https://arxiv.org/abs/2112.01388) |
| **R32** | Physical symmetry-breaking impossibility in ENNs | Smidt, T. E., Geiger, M., & Miller, B. K. (2021). *Finding Symmetry Breaking Order Parameters with Euclidean Neural Networks*. Physical Review Research, 3(1), L012002. | [arXiv](https://arxiv.org/abs/2007.02005) |
| **R33** | Formal symmetry breaking & relaxed equivariance theory | Kaba, S.-O., & Ravanbakhsh, S. (2023). *Symmetry Breaking and Equivariant Neural Networks*. NeurIPS 2023 Symmetry & Geometry Workshop (arXiv:2312.09016). | [arXiv](https://arxiv.org/abs/2312.09016) |
| **R34** | Non-equivariant → equivariant fine-tuning (reverse of `Equiv-Untie`) | Basu, S., Sattigeri, P., Ramamurthy, K. N., Chenthamarakshan, V., Varshney, K. R., Varshney, L. R., & Das, P. (2023). *Equi-Tuning: Group Equivariant Fine-Tuning of Pretrained Models*. AAAI 2023. | [arXiv](https://arxiv.org/abs/2210.06475) |
| **R35** | Unconstrained → equivariant constrained optimization (`ACE`) | Manolache, A., Chamon, L. F. O., & Niepert, M. (2025). *Learning (Approximately) Equivariant Networks via Constrained Optimization*. NeurIPS 2025 (Oral). | [arXiv](https://arxiv.org/abs/2505.13631) |
| **R36** | Locally broken environment symmetries in RL (`PE-DQN / PE-SAC`) | Chang, J., Park, M., Seo, J., Horowitz, R., Lee, J., & Choi, J. (2025). *Partially Equivariant Reinforcement Learning in Symmetry-Breaking Environments*. arXiv:2512.00915. | [arXiv](https://arxiv.org/abs/2512.00915) |

---

## 4. Cross-Disciplinary References Explored for Algorithm Design (`R37–R43`)

*Surveyed to evaluate novel algorithmic directions across sequence modeling, mechanistic interpretability, neuroscience, conformal calibration, and online learning.*

| ID | Field & Connection | Citation | Link |
|---|---|---|---|
| **R37** | Sequence modeling: erase-and-write delta rule (`Gated DeltaNet`) | Yang, S., Kautz, J., & Hatamizadeh, A. (2025). *Gated Delta Networks: Improving Mamba2 with Delta Rule*. ICLR 2025. | [arXiv](https://arxiv.org/abs/2412.06464) |
| **R38** | Test-time neural memory with surprise updates (`Titans`) | Behrouz, A., Zhong, P., & Mirrokni, V. (2025). *Titans: Learning to Memorize at Test Time*. arXiv:2501.00663. | [arXiv](https://arxiv.org/abs/2501.00663) |
| **R39** | Mechanistic IWL vs. ICL competition | Reddy, G. (2024). *The Mechanistic Basis of Data Dependence and Abrupt Learning in an In-Context Classification Task*. ICLR 2024. | [arXiv](https://arxiv.org/abs/2312.03002) |
| **R40** | Data diversity steering shortcut vs. induction head | Kawata, R., et al. (2025). *From Shortcut to Induction Head: How Data Diversity Shapes Algorithm Selection in Transformers*. arXiv:2512.18634. | [arXiv](https://arxiv.org/abs/2512.18634) |
| **R41** | Neuroscience: expected vs. unexpected uncertainty (ACh/NE) | Yu, A. J., & Dayan, P. (2005). *Uncertainty, Neuromodulation, and Attention*. Neuron, 46(4), 681–692. | [Neuron](https://doi.org/10.1016/j.neuron.2005.04.026) |
| **R42** | Distribution-free online shift calibration (`ACI`) | Gibbs, I., & Candès, E. (2021). *Adaptive Conformal Inference Under Distribution Shift*. NeurIPS 2021 (Oral). | [arXiv](https://arxiv.org/abs/2106.00170) |
| **R43** | Online model selection / no-regret fallback (`CORRAL`) | Agarwal, A., Luo, H., Neyshabur, B., & Schapire, R. E. (2017). *Corralling a Band of Bandit Algorithms*. COLT 2017, PMLR 65. | [arXiv](https://arxiv.org/abs/1612.06246) |

---

## 5. Implemented Algorithmic Foundations & Baselines (`R44–R48`)

| ID | Used In | Citation | Link |
|---|---|---|---|
| **R44** | Arm-Independent `UCB` baseline | Auer, P., Cesa-Bianchi, N., & Fischer, P. (2002). *Finite-time Analysis of the Multiarmed Bandit Problem*. Machine Learning, 47(2–3), 235–256. | [Springer](https://doi.org/10.1023/A:1013689704352) |
| **R45** | `DRQN` recurrent Q-learning backbone | Hausknecht, M., & Stone, P. (2015). *Deep Recurrent Q-Learning for Partially Observable MDPs*. AAAI Fall Symposium 2015. | [arXiv](https://arxiv.org/abs/1507.06527) |
| **R46** | Double-DQN target updates in `drqn_rl2` | van Hasselt, H., Guez, A., & Silver, D. (2016). *Deep Reinforcement Learning with Double Q-learning*. AAAI 2016. | [arXiv](https://arxiv.org/abs/1509.06461) |
| **R47** | `GAE` advantage estimation in `rl2_ppo` | Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2016). *High-Dimensional Continuous Control Using Generalized Advantage Estimation*. ICLR 2016. | [arXiv](https://arxiv.org/abs/1506.02438) |
| **R48** | `PPO` policy optimization in `rl2_ppo` & `memory-MARL` | Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal Policy Optimization Algorithms*. arXiv:1707.06347. | [arXiv](https://arxiv.org/abs/1707.06347) |
