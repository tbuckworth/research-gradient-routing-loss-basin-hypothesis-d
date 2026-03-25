# Novelty Assessment

## Proposed Research
Empirically test whether gradient routing (Cloud et al., 2024) creates a self-maintaining "loss basin" such that structural separation of capabilities into designated subnetworks persists after mask removal and subsequent RL fine-tuning (PPO/DPO), using small transformer models on a local RTX 3090. The core experimental contribution is measuring subnetwork overlap, structural persistence, and degradation dynamics across the gradient-routing-then-RL pipeline.

## Verdict: NOVEL

## Closest Existing Work

### 1. Beyond Data Filtering: Knowledge Localization for Capability Removal in LLMs / SGTM (Shilov et al., 2025)
- **Overlap**: Near-identical
- **What they did**: Developed Selective Gradient Masking (SGTM), an improved variant of gradient routing. Tested robustness of the resulting structural separation against adversarial supervised fine-tuning, finding that SGTM-trained models require 7x more fine-tuning steps to recover ablated capabilities compared to standard unlearning (RMU). Confirmed a self-reinforcing "absorption" mechanism.
- **How it relates**: This is the closest published work. It directly studies whether gradient-routing-induced structural separation survives further optimisation pressure. The 7x robustness finding is the strongest prior evidence for the loss basin hypothesis.
- **Key difference**: Shilov et al. test robustness against supervised fine-tuning on forget-domain data with an explicit adversarial objective. The proposed work tests robustness against RL fine-tuning (PPO/DPO) with a boundary-ignorant reward signal -- a qualitatively different optimisation regime. RL uses policy gradients (not supervised cross-entropy), operates on-policy near the model's own distribution, and optimises a reward function that has no knowledge of or constraint from the subnetwork boundaries. This is the critical gap.
- **Source**: https://arxiv.org/abs/2512.05648

### 2. Reinforcement Learning Finetunes Small Subnetworks in Large Language Models (Mukherjee et al., 2025)
- **Overlap**: Related
- **What they did**: Demonstrated that RL fine-tuning (PPO, GRPO, DPO, and 7 other algorithms) consistently modifies only 5-30% of parameters across 10 LLM families, with strong cross-seed and cross-algorithm overlap in the selected sparse subnetwork.
- **How it relates**: Characterises the structural footprint of RL fine-tuning -- exactly the "other half" of the proposed research question. The proposed work would measure whether RL's naturally-selected sparse subnetwork overlaps with or avoids the gradient-routed subnetwork region.
- **Key difference**: Mukherjee et al. study RL sparsity in standard (non-gradient-routed) models. They do not study models with pre-existing gradient-routing structure, do not measure subnetwork overlap with a designated routing region, and do not test whether RL's sparse updates preserve or erode pre-existing structural separation.
- **Source**: https://arxiv.org/abs/2505.11711

### 3. Gradient Routing: Masking Gradients to Localize Computation in Neural Networks (Cloud et al., 2024)
- **Overlap**: Related
- **What they did**: Introduced gradient routing and demonstrated capability localisation, interpretable representations, robust unlearning via ablation, and scalable oversight in RL. The paper includes an RL experiment, but it trains with routing constraints active (masks on during RL), not after mask removal.
- **How it relates**: This is the primary method under study. The proposed research directly extends Cloud et al. by asking what happens when the routing constraints are removed and standard RL proceeds.
- **Key difference**: Cloud et al. never remove the gradient mask and then continue training. The proposed work's central question -- does structure persist after mask removal under RL pressure? -- is explicitly left unanswered.
- **Source**: https://arxiv.org/abs/2410.04332

### 4. D-STEER: Preference Alignment Techniques Learn to Behave, not to Believe (Raina et al., 2025)
- **Overlap**: Related
- **What they did**: Showed that DPO acts as a rank-one steering mechanism in upper layers, nudging activations along a narrow preference direction without fundamentally restructuring deeper semantics. Adding/subtracting the steering vector reproduces/reverses aligned behaviour.
- **How it relates**: Provides indirect evidence that DPO may not disrupt gradient-routing structure in deeper/earlier layers. If DPO's structural footprint is genuinely shallow and low-rank, it is unlikely to erode the loss basin that gradient routing creates.
- **Key difference**: Raina et al. study DPO's effect on standard (non-gradient-routed) models. They do not test whether DPO preserves pre-existing subnetwork separation, nor do they measure structural persistence of any routing-induced structure.
- **Source**: https://arxiv.org/abs/2512.11838

### 5. Lifelong Reinforcement Learning with Modulating Masks (Ben-Iwhiwhu et al., 2022)
- **Overlap**: Related
- **What they did**: Used binary masks on weights in lifelong RL (PPO, IMPALA) to prevent catastrophic forgetting across tasks. Previously learned mask subnetworks remained functional through subsequent RL training on new tasks.
- **How it relates**: Demonstrates that binary weight masks can be maintained through RL training and that masked subnetwork structure survives. This is the closest prior experiment to "gradient routing masks in RL", but the masks are kept active throughout training.
- **Key difference**: Ben-Iwhiwhu et al. keep masks active during subsequent RL. The proposed work's novelty is specifically about what happens when masks are removed -- testing whether the structure self-maintains without explicit enforcement.
- **Source**: https://arxiv.org/abs/2212.11110

### 6. An Empirical Investigation of the Role of Pre-training in Lifelong Learning (Mehta et al., 2021)
- **Overlap**: Related
- **What they did**: Showed that pre-trained weights create wider loss basins that reduce catastrophic forgetting, and that explicitly optimising for basin sharpness during fine-tuning outperforms continual learning methods. This is the closest existing paper to the "loss basin hypothesis" framing.
- **How it relates**: Provides the theoretical and empirical foundation for the loss basin hypothesis. If gradient routing creates an additional basin-widening effect (beyond what standard pretraining achieves), the structure should be more resistant to RL perturbation.
- **Key difference**: Mehta et al. study loss basins from standard pretraining, not from gradient routing. They do not study RL fine-tuning specifically, nor do they examine subnetwork-level structural separation. The proposed work applies their loss basin concept to a new setting (gradient-routing-induced structure under RL pressure).
- **Source**: https://arxiv.org/abs/2112.09153

### 7. Selective Modularity: A Research Agenda (Cloud, 2025)
- **Overlap**: Related
- **What they did**: Published a comprehensive research agenda for gradient routing, identifying open questions including absorption, entanglement, and mechanistic supervision. Proposed semi-supervised RL as a future direction. Notably, the agenda does not address what happens to routing structure under subsequent RL fine-tuning without routing constraints.
- **How it relates**: The primary author of gradient routing explicitly identifies this area as an open research question in their own agenda. The proposed work fills a gap that the gradient routing research programme itself has identified but not yet addressed.
- **Key difference**: Cloud (2025) outlines the agenda; the proposed work would execute the specific experiment of mask removal + RL fine-tuning.
- **Source**: https://www.lesswrong.com/posts/tAnHM3L25LwuASdpF/selective-modularity-a-research-agenda

### 8. Mechanistic Mode Connectivity (Lubana et al., 2022)
- **Overlap**: Tangential
- **What they did**: Showed that neural network minimisers relying on different mechanisms are not linearly mode-connected, and that naive fine-tuning may fail to alter deep representational mechanisms.
- **How it relates**: Provides the mode connectivity framework for measuring whether RL fine-tuning after mask removal moves the model out of the gradient-routing basin. If post-RL models remain linearly mode-connected to the post-routing (pre-RL) model, the structure has persisted.
- **Key difference**: Lubana et al. provide the measurement framework, not the application to gradient routing or RL.
- **Source**: https://arxiv.org/abs/2211.08422

### 9. Position: Capability Control Should be a Separate Goal From Alignment (Siddiqui et al., 2026)
- **Overlap**: Related
- **What they did**: Argued that capability control (including via gradient routing) should be treated as a separate safety objective from behavioural alignment. Explicitly raises the question of whether capability control achieved during pretraining survives alignment fine-tuning.
- **How it relates**: States the research question as an open problem. Confirms its importance and novelty from a safety perspective.
- **Key difference**: This is a position paper; it raises the question but does not provide empirical evidence. The proposed work would provide the first empirical answer.
- **Source**: https://arxiv.org/abs/2602.05164

## Differentiation Analysis

The proposed work is novel because no existing paper combines three specific elements: (1) gradient routing to create structural subnetwork separation, (2) removal of the routing mask, and (3) subsequent RL fine-tuning (PPO/DPO) to test whether the structure self-maintains. Each of the three closest works addresses one or two of these elements but not all three:

- **Shilov et al. (2025)** tests structural robustness of gradient routing but only against supervised fine-tuning, not RL.
- **Mukherjee et al. (2025)** characterises RL's structural footprint but on standard (non-gradient-routed) models.
- **Ben-Iwhiwhu et al. (2022)** tests binary masks in RL but keeps masks active throughout training.

The specific contribution of the proposed work -- measuring the overlap between RL's intrinsically sparse update subnetwork and the gradient-routed subnetwork, and characterising the degradation dynamics (gradual vs. rapid collapse) -- has no precedent in the literature.

Furthermore, the "loss basin hypothesis" as applied specifically to gradient routing has not been formally named or tested in any existing publication. Mehta et al. (2021) establish the concept for standard pretraining; Kirk (2023) discusses it speculatively for LLM fine-tuning; but applying this framework to gradient-routing-induced structure under RL pressure is a novel theoretical contribution.

The research question has been explicitly identified as open by:
- The gradient routing authors themselves (Cloud, 2025, Selective Modularity agenda)
- The capability control position paper (Siddiqui et al., 2026)
- The literature synthesis across 52 sources found zero papers addressing this specific combination

This gives strong confidence that the work is genuinely novel and not an oversight in the literature search.

## Recommendations

- **Proceed with experiment design.** The research question is clearly novel, explicitly identified as an open problem by the gradient routing authors, and well-motivated by the safety implications.
- **Frame the contribution precisely.** The paper should be positioned as: "the first empirical test of whether gradient-routing-induced structural separation persists after mask removal under RL fine-tuning (PPO/DPO)." This framing is maximally specific and defensibly novel.
- **Engage directly with the three closest papers.** The related work section must carefully distinguish from Shilov et al. (supervised vs. RL), Mukherjee et al. (standard vs. gradient-routed models), and Ben-Iwhiwhu et al. (masks-on vs. masks-off during RL).
- **Measure the RL-routing subnetwork overlap.** The single most novel experimental measurement would be quantifying the overlap between RL's naturally-selected sparse update subnetwork (Mukherjee et al.) and the gradient-routed subnetwork. This has never been measured and is the key mechanistic test of the loss basin hypothesis.
- **Use established measurement tools.** Stage-wise model diffing, crosscoders (with BatchTopK correction per Karvonen et al., 2025), spectral methods, and mode connectivity are all mature and available. The methodological risk is low.
- **Consider contacting Cloud et al.** The primary gradient routing authors have an active research agenda and may welcome collaboration or may be pursuing this experiment themselves. Early contact reduces the risk of being scooped and may provide access to their codebase and experimental infrastructure.
