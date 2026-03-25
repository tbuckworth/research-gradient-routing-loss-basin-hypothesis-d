# Search Results: Academic Sources

## Search Queries Executed

### arXiv API Queries
1. `ti:"gradient routing" OR abs:"gradient routing"` — 6 results found
2. `abs:"loss basin" AND abs:"fine-tuning"` — 2 results found
3. `abs:"lottery ticket" AND abs:"fine-tuning" AND abs:"subnetwork"` — 11 results found
4. `abs:"mode connectivity" AND (abs:"RLHF" OR abs:"fine-tuning")` — 18 results found
5. `abs:"catastrophic forgetting" AND abs:"reinforcement learning" AND abs:"language model"` — 43 results found
6. `abs:"representation collapse" AND (abs:"RLHF" OR abs:"DPO" OR abs:"PPO") AND abs:"language model"` — 1 result found
7. `abs:"capability localization" AND (abs:"safety" OR abs:"alignment" OR abs:"unlearning")` — 3 results found
8. `abs:"machine unlearning" AND (abs:"subnetwork" OR abs:"sparse") AND abs:"language model"` — 3 results found
9. `abs:"mechanistic interpretability" AND abs:"reinforcement learning" AND (abs:"circuit" OR abs:"training dynamics")` — 2 results found
10. `abs:"DPO" AND abs:"representation" AND (abs:"alignment tax" OR abs:"forgetting" OR abs:"collapse") AND abs:"language model"` — 5 results found
11. `abs:"alignment tax" AND (abs:"RLHF" OR abs:"PPO" OR abs:"DPO")` — 11 results found
12. `abs:"lottery ticket" AND abs:"neural network" AND (abs:"reinforcement" OR abs:"RL")` — 3 results found
13. `abs:"editing models" AND abs:"task arithmetic" OR (abs:"task vector" AND abs:"weight space")` — 2 results found
14. `abs:"structured sparsity" AND abs:"reinforcement learning" AND (abs:"subnetwork" OR abs:"pruning")` — 1 result found

### Semantic Scholar API Queries
1. `gradient routing capability subnetwork training` — rate-limited, recovered via direct paper lookup
2. `arXiv:2410.04332` (Cloud et al. direct lookup) — 1 result; 18 citing papers retrieved
3. `subnetwork structural persistence RL fine-tuning language model` — executed; low direct relevance
4. `loss landscape sharpness fine-tuning RLHF alignment` — executed; moderate results
5. `mechanistic interpretability circuit RL training dynamics` — executed; moderate results
6. `modular network training gradient isolation capability separation transformer` — executed; low direct relevance
7. `DPO PPO representation collapse alignment tax forgetting` — executed; surfaced key papers

---

## Key Findings

### Gradient Routing: Masking Gradients to Localize Computation in Neural Networks
- **Source**: https://arxiv.org/abs/2410.04332
- **Authors**: Alex Cloud, Jacob Goldman-Wetzler, Evzen Wybitul, Joseph Miller, Alexander Matt Turner
- **Date**: 2024-10-06 (updated 2024-11-29)
- **Summary**: Introduces gradient routing, a training method that applies data-dependent, weighted binary masks to gradients during backpropagation to isolate capabilities to specific subregions of a neural network. Demonstrates three applications: (1) learning interpretably partitioned representations, (2) robust unlearning via ablation of a pre-specified subregion, and (3) scalable oversight of a reinforcement learner by localising modules responsible for different behaviours. Localisation succeeds even when applied to a limited, ad-hoc subset of training data.
- **Key Claims**:
  - Gradient routing creates interpretably partitioned subnetwork representations without requiring all data to be labelled.
  - Ablation of the designated subregion produces robust unlearning that cannot be easily recovered by fine-tuning (unlike shallow unlearning).
  - Scalable oversight application: the RL component's behavioural modules are localised, enabling oversight of only the reward-relevant subregion.
  - Does not explicitly address what happens to the routing structure when the gradient mask is removed and RL fine-tuning proceeds without routing constraints — this is the open question motivating the present investigation.
- **Relevance**: HIGH — This is the primary paper under study. All other findings should be evaluated in relation to this work.
- **Cite Key**: cloud2024gradient

---

### Beyond Data Filtering: Knowledge Localization for Capability Removal in LLMs (SGTM)
- **Source**: https://arxiv.org/abs/2512.05648
- **Authors**: Igor Shilov, Alex Cloud, Aryo Pradipta Gema, Jacob Goldman-Wetzler, Nina Panickssery, Henry Sleight, Erik Jones, Cem Anil
- **Date**: 2025-12-05
- **Summary**: Proposes Selective Gradient Masking (SGTM), an improved variant of gradient routing that zero-masks selected gradients so target-domain examples update only designated parameters. Tests robustness to label noise in two settings (bilingual language knowledge and biology knowledge removal). Critically shows SGTM is robust to adversarial fine-tuning: it requires seven times more fine-tuning steps to recover forget-set performance compared to fine-tuning-based unlearning baselines.
- **Key Claims**:
  - SGTM is more robust than the original gradient routing implementation, especially under label noise.
  - Unlike shallow unlearning methods, SGTM-localised knowledge requires substantially more fine-tuning to recover — providing the strongest existing evidence that gradient-routing-style methods create a structurally stable basin.
  - The 7x harder to relearn finding is direct empirical evidence about structural persistence of gradient-routed subnetworks under subsequent optimisation pressure.
  - This paper is by overlapping authors (Cloud, Goldman-Wetzler) with the original gradient routing paper.
- **Relevance**: HIGH — Direct follow-on to Cloud et al. by the same group; contains the most direct empirical evidence about subnetwork persistence under optimisation pressure.
- **Cite Key**: shilov2025sgtm

---

### Reinforcement Learning Finetunes Small Subnetworks in Large Language Models
- **Source**: https://arxiv.org/abs/2505.11711
- **Authors**: Sagnik Mukherjee, Lifan Yuan, Dilek Hakkani-Tur, Hao Peng
- **Date**: 2025-05 (22 citations as of March 2026)
- **Summary**: Shows that RL fine-tuning (PPO, GRPO, DPO, and 7 other algorithms) across 10 LLMs from different families consistently modifies only 5–30% of parameters, with the rest effectively unchanged — without any explicit sparsity constraints. Finds that the updated subnetworks show substantial overlap across different random seeds, training datasets, and RL algorithms, far exceeding chance. Fine-tuning only the identified sparse subnetwork recovers full model performance.
- **Key Claims**:
  - RL fine-tuning induces intrinsic parameter update sparsity — only 5–30% of weights are updated.
  - The sparse subnetworks updated by RL overlap substantially across seeds, data, and algorithms, suggesting a stable pretrained structure that RL "activates."
  - Updates are nearly full-rank within the sparse subnetwork, indicating RL selectively touches a structured subset of parameters.
  - KL penalty and gradient clipping have limited effect on sparsity pattern — the effect is primarily due to on-policy training near the pretrained distribution.
  - This is the closest existing paper to the experimental setting of interest: what gradient routing does to structure, and whether RL then concentrates its updates on or off the routed subregion.
- **Relevance**: HIGH — Directly characterises how RL updates interact with pretrained model structure, which is exactly the mechanism of interest for the loss-basin hypothesis post-mask-removal.
- **Cite Key**: mukherjee2025rl_subnetwork

---

### Inducing, Detecting and Characterising Neural Modules: A Pipeline for Functional Interpretability in Reinforcement Learning
- **Source**: https://arxiv.org/abs/2501.17077
- **Authors**: Anna Soligo, Pietro Ferraro, D. Boyle
- **Date**: 2025-01 (2 citations; cited by Cloud et al.'s citing papers)
- **Summary**: Proposes a pipeline for (1) inducing functional modules in RL networks via gradient-based training objectives, (2) detecting whether induced modules can be found, and (3) characterising their functional properties. Directly addresses gradient routing's goals from an interpretability-in-RL angle.
- **Key Claims**:
  - Gradient-based module induction can create functionally distinct subnetworks in RL networks.
  - Module detection is non-trivial and requires activation analysis beyond weight-space inspection.
  - Provides methodological toolkit directly applicable to the research question.
- **Relevance**: HIGH — Appears in the citation neighbourhood of Cloud et al. and directly addresses the interpretability pipeline needed to test the loss-basin hypothesis empirically.
- **Cite Key**: soligo2025modules_rl

---

### Memorization Sinks: Isolating Memorization during LLM Training
- **Source**: https://arxiv.org/abs/2507.09937
- **Authors**: Gaurav R. Ghosal, Pratyush Maini, Aditi Raghunathan
- **Date**: 2025-07 (6 citations; cites Cloud et al.)
- **Summary**: Uses gradient routing-style localisation to isolate memorisation into a designated subnetwork during LLM pretraining, preventing it from contaminating the main network. The isolated subnetwork approach is shown to enable reliable detection and removal of memorised content.
- **Key Claims**:
  - Gradient routing can successfully isolate memorisation from general capability learning even at scale.
  - Ablating the memorisation subnetwork removes memorised content with minimal effect on general capabilities.
  - Cited by and cites Cloud et al. — demonstrates practical extension of gradient routing to pretraining-scale LLMs.
- **Relevance**: HIGH — Direct application of gradient routing at scale; shows that subnetwork specialisation persists through LLM pretraining dynamics (though RL fine-tuning is not studied).
- **Cite Key**: ghosal2025memorization_sinks

---

### On the Creation of Narrow AI: Hierarchy and Nonlocality of Neural Network Skills
- **Source**: https://arxiv.org/abs/2505.15811
- **Authors**: Eric J. Michaud, Asher Parker-Sartori, Max Tegmark
- **Date**: 2025-05 (3 citations; cites Cloud et al.)
- **Summary**: Studies how to create models with narrow capabilities, investigating the structure of skill representation in neural networks. Finds that skills exhibit hierarchical organisation and nonlocal distributions across parameters, complicating the goal of capability isolation.
- **Key Claims**:
  - Neural network skills are organised hierarchically and non-locally, making complete isolation via gradient routing challenging in general.
  - The structure of skill representation is relevant to whether gradient routing can achieve the desired separation.
  - Provides theoretical grounding for why partial gradient routing (applied to a limited subset of data) may still achieve meaningful separation despite non-locality.
- **Relevance**: HIGH — Directly addresses the theoretical foundations of capability localisation that underpin gradient routing and the loss-basin hypothesis.
- **Cite Key**: michaud2025narrow_ai

---

### Mechanistic Mode Connectivity
- **Source**: https://arxiv.org/abs/2211.08422
- **Authors**: Ekdeep Singh Lubana, Eric J. Bigelow, Robert P. Dick, David Krueger, Hidenori Tanaka
- **Date**: 2022-11-15 (ICML 2023)
- **Summary**: Studies neural network loss landscapes through the lens of mode connectivity, showing that minimisers relying on different mechanisms are not linearly connected. Demonstrates that naive fine-tuning on a downstream dataset can fail to alter a model's mechanisms (e.g., fine-tuning can fail to eliminate spurious attribute reliance). Introduces connectivity-based fine-tuning (CBFT) as a method for targeted mechanism alteration.
- **Key Claims**:
  - Lack of linear connectivity between two models implies they use dissimilar internal mechanisms for predictions.
  - Naive fine-tuning may fail to alter deep representational mechanisms — this directly supports the "loss basin preserves structure" hypothesis.
  - Mode connectivity provides a measurable proxy for whether two training regimes end up in the same structural basin.
  - Fine-tuning that ignores subnetwork structure may leave that structure intact (relevant to RL fine-tuning after mask removal).
- **Relevance**: HIGH — Provides the theoretical and empirical framework for the loss-basin hypothesis at the mechanistic level. Most directly relevant mode connectivity paper to the research question.
- **Cite Key**: lubana2022mechanistic_mode

---

### WARM: On the Benefits of Weight Averaged Reward Models
- **Source**: https://arxiv.org/abs/2401.12187
- **Authors**: Alexandre Rame, Nino Vieillard, Leonard Hussenot, Robert Dadashi, Geoffrey Cideron, Olivier Bachem, Johan Ferret
- **Date**: 2024-01-22
- **Summary**: Proposes Weight Averaged Reward Models (WARM) for RLHF, leveraging the observation that fine-tuned weights remain linearly mode-connected when sharing the same pre-training. Shows that weight averaging in the RLHF context improves robustness to distribution shifts and inconsistent preferences.
- **Key Claims**:
  - Fine-tuned models sharing the same pretrained initialisation remain in the same linear mode connectivity basin — directly relevant to whether RL fine-tuning after gradient routing stays in the same basin.
  - WARM demonstrates that weight-space geometry of RLHF fine-tuning is predictable and exploitable.
  - Mode connectivity of reward models is confirmed empirically in the RLHF setting.
- **Relevance**: HIGH — Empirically demonstrates mode connectivity in the RLHF setting; provides direct evidence relevant to the loss-basin hypothesis for post-RL models.
- **Cite Key**: rame2024warm

---

### Tracing the Representation Geometry of Language Models from Pretraining to Post-training
- **Source**: https://arxiv.org/abs/2509.23024
- **Authors**: Melody Zixuan Li, Kumar Krishna Agrawal, Arna Ghosh, Komal Kumar Teru, Adam Santoro, Guillaume Lajoie, Blake A. Richards
- **Date**: 2025-09-27 (13 citations)
- **Summary**: Uses spectral methods (effective rank, eigenspectrum decay) to track representation geometry across pretraining and post-training phases in OLMo and Pythia models. Finds that SFT and DPO drive "entropy-seeking" dynamics (expanding representational dimensionality), while RLVR induces "compression-seeking" dynamics (concentrating variance along fewer eigendirections).
- **Key Claims**:
  - SFT and DPO expand representational dimensionality — they do not strongly compress structure.
  - RLVR (reward-learning via RL) induces compression-seeking dynamics, which could either preserve or destroy subnetwork separation depending on which eigendirections are compressed.
  - The spectral geometry changes are measured at the representation level, providing tools for empirically testing whether gradient-routing-induced structure survives post-training.
  - This is one of the most direct papers on how RL fine-tuning changes internal representation geometry.
- **Relevance**: HIGH — Provides spectral tools and empirical baselines for measuring how RL fine-tuning changes internal structure, directly applicable to testing whether gradient-routing structure is preserved.
- **Cite Key**: li2025representation_geometry

---

### Mitigating the Alignment Tax of RLHF
- **Source**: https://arxiv.org/abs/2309.06256
- **Authors**: Yong Lin, Hangyu Lin, Wei Xiong, et al. (many authors)
- **Date**: 2023-09-12 (EMNLP 2024)
- **Summary**: Investigates the "alignment tax" — RLHF-induced forgetting of pretrained abilities. Shows that model averaging (interpolating pre- and post-RLHF weights) achieves the best alignment-forgetting Pareto front. Provides theoretical insight that averaging enhances feature diversity in shared feature subspaces.
- **Key Claims**:
  - RLHF causes measurable forgetting of pretrained capabilities ("alignment tax").
  - Model averaging across RLHF and pre-RLHF weights Pareto-dominates other forgetting mitigation strategies.
  - The benefit of averaging is traced to increased feature diversity in shared subspaces — compatible with gradient routing creating distinct subspaces.
  - If gradient routing creates cleanly separated feature subspaces, the alignment tax may be partially mitigated by default.
- **Relevance**: HIGH — Quantifies the magnitude of structural disruption that RLHF causes; essential context for assessing whether gradient-routing structure can survive.
- **Cite Key**: lin2023alignment_tax

---

### D-STEER: Preference Alignment Techniques Learn to Behave, not to Believe
- **Source**: https://arxiv.org/abs/2512.11838
- **Authors**: Samarth Raina, Saksham Aggarwal, Aman Chadha, Vinija Jain, Amitava Das
- **Date**: 2025-12-03
- **Summary**: Argues and demonstrates that DPO acts as a low-rank steering mechanism in activation space, nudging activations along a small number of preference directions rather than deeply restructuring semantics. Spectral analysis reveals rank-one dominance and entropy collapse in upper layers, showing alignment is funnelled through a narrow subspace.
- **Key Claims**:
  - DPO does not fundamentally restructure a model's internal representations — it steers through a narrow subspace.
  - Rank-one dominance in upper layers suggests DPO's effects are concentrated and potentially separable from gradient-routing structure.
  - Adding the steering vector to base activations reproduces most aligned behaviour; subtracting it restores original model behaviour — implying DPO changes are extremely localised.
  - This is strong evidence that DPO-style RL fine-tuning may not substantially erode gradient-routing-induced subnetwork structure.
- **Relevance**: HIGH — Directly characterises DPO's effect on internal model structure, supporting the hypothesis that gradient-routing basin structure may survive DPO fine-tuning.
- **Cite Key**: raina2025dsteer

---

### Physics of Skill Learning
- **Source**: https://arxiv.org/abs/2501.12391
- **Authors**: Ziming Liu, Yizhou Liu, Eric J. Michaud
- **Date**: 2025-01 (4 citations; cites Cloud et al.)
- **Summary**: Studies how skills are learned sequentially in neural networks (the "Domino effect"), finding that skills are acquired one at a time rather than simultaneously. Investigates the internal mechanisms of skill learning and their implications for interpretability.
- **Key Claims**:
  - Skills are learned sequentially, not simultaneously — this has implications for how gradient routing might interact with RL if the RL reward targets capabilities built in a specific order.
  - Skill learning has measurable internal signatures that could serve as probes for testing whether gradient-routing localisation persists.
- **Relevance**: MEDIUM — Theoretical grounding for skill learning dynamics; cited by Cloud et al.'s citation neighbourhood and relevant to understanding gradient routing's mechanism.
- **Cite Key**: liu2025skill_learning

---

### Studying Cross-cluster Modularity in Neural Networks
- **Source**: https://arxiv.org/abs/2502.02470
- **Authors**: Satvik Golechha, Maheep Chaudhary, Joan Velja
- **Date**: 2025-02 (1 citation; cites Cloud et al.)
- **Summary**: Defines a measure for "clusterability" of neural networks — the degree to which a model can be split into disjoint clusters that can be studied independently. Investigates cross-cluster modularity as an approach to improving neural network interpretability.
- **Key Claims**:
  - Clusterability (modularity) is a measurable property of trained networks that can be computed post-hoc.
  - Gradient routing is likely to increase clusterability by design; this paper provides a framework for measuring whether that clusterability persists.
  - Modularity metrics could serve as the primary measurement tool for testing the loss-basin hypothesis.
- **Relevance**: MEDIUM — Provides measurement methodology for the key dependent variable (structural separation) in the research question.
- **Cite Key**: golechha2025modularity

---

### Inoculation Prompting: Eliciting Traits from LLMs during Training Can Reduce Trait Expression at Test-time
- **Source**: https://arxiv.org/abs/2510.04340
- **Authors**: Daniel Tan, Anders Woodruff, Niels Warncke
- **Date**: 2025-10 (8 citations; cites Cloud et al.)
- **Summary**: Shows that prepending prompt-based "inoculation" cues during fine-tuning data construction reduces the expression of undesired traits at test time. The approach can be seen as a soft gradient routing technique operating at the data level rather than the gradient level.
- **Key Claims**:
  - Training-time data-level interventions can shape which circuits learn undesired traits, reducing their expression.
  - This complements gradient routing by showing that data-level rather than gradient-level routing can also achieve trait localisation.
  - Provides an independent line of evidence that training structure influences post-training behavioural expression.
- **Relevance**: MEDIUM — Adjacent approach to gradient routing using data manipulation instead of gradient masks; cited alongside Cloud et al. and relevant to understanding the robustness of the approach.
- **Cite Key**: tan2025inoculation

---

### An Empirical Investigation of the Role of Pre-training in Lifelong Learning
- **Source**: https://arxiv.org/abs/2112.09153
- **Authors**: Sanket Vaibhav Mehta, Darshan Patil, Sarath Chandar, Emma Strubell
- **Date**: 2021-12-16 (JMLR 2023)
- **Summary**: Investigates why pre-trained models exhibit reduced catastrophic forgetting in continual learning. Finds that pre-trained weights lead to wider minima in the loss landscape, and proposes joint optimisation for current task loss and basin sharpness to explicitly maintain wider basins during sequential fine-tuning.
- **Key Claims**:
  - Pre-training creates wide loss basins that reduce catastrophic forgetting.
  - Explicitly optimising for basin sharpness during sequential fine-tuning outperforms state-of-the-art continual learning methods.
  - This is the most direct paper on the "loss basin" hypothesis as applied to sequential fine-tuning — closely mirrors the conjecture under investigation.
  - If gradient routing additionally widens the basin (by concentrating updates), the effect should be even stronger.
- **Relevance**: HIGH — The closest existing paper to the "loss basin hypothesis" framing used in the research question; provides both theory and empirical backing.
- **Cite Key**: mehta2021pretrain_basin

---

### Train Flat, Then Compress: Sharpness-Aware Minimization Learns More Compressible Models
- **Source**: https://arxiv.org/abs/2205.12694
- **Authors**: Clara Na, Sanket Vaibhav Mehta, Emma Strubell
- **Date**: 2022-05-25 (EMNLP 2022)
- **Summary**: Combines sharpness-aware minimisation (SAM) with model compression (IMP, structured pruning, quantisation), showing that flatter minima lead to more compressible and transferable subnetworks. SAM-trained models' winning tickets transfer better across tasks.
- **Key Claims**:
  - Flatter loss basins produce more robust and transferable subnetworks — directly relevant to whether gradient-routing-induced structure survives fine-tuning.
  - If gradient routing produces flat basins, the subnetwork structure should be more robust to perturbation.
  - Connection between flat minima and subnetwork transferability is empirically demonstrated.
- **Relevance**: MEDIUM — Provides the link between loss basin geometry (sharpness) and subnetwork robustness that is central to the loss-basin hypothesis.
- **Cite Key**: na2022sam_compress

---

### Editing Models with Task Arithmetic
- **Source**: https://arxiv.org/abs/2212.04089
- **Authors**: Gabriel Ilharco, Marco Tulio Ribeiro, Mitchell Wortsman, Suchin Gururangan, Ludwig Schmidt, Hannaneh Hajishirzi, Ali Farhadi
- **Date**: 2022-12-08 (ICLR 2023)
- **Summary**: Introduces task vectors (the difference between pretrained and fine-tuned weights) and shows they can be combined via arithmetic operations to steer model behaviour. Negating a task vector decreases performance on the target task; adding task vectors improves multi-task performance.
- **Key Claims**:
  - Fine-tuning creates structured directions in weight space (task vectors) that capture capability changes.
  - These directions are composable and reversible via arithmetic — implying that fine-tuning changes are not arbitrary but have geometric structure.
  - Relevance to gradient routing: if RL fine-tuning after mask removal creates a task vector that is orthogonal to the gradient-routing task vector, the subnetwork separation should survive. If they are aligned, it could either reinforce or erode structure.
- **Relevance**: MEDIUM — Task arithmetic provides the weight-space geometry framework for understanding how successive fine-tuning steps (gradient routing then RL) interact in the loss landscape.
- **Cite Key**: ilharco2022task_arithmetic

---

### Lottery Ticket Adaptation: Mitigating Destructive Interference in LLMs
- **Source**: https://arxiv.org/abs/2406.16797
- **Authors**: Ashwinee Panda, Berivan Isik, Xiangyu Qi, Sanmi Koyejo, Tsachy Weissman, Prateek Mittal
- **Date**: 2024-06-24
- **Summary**: Proposes LoTA, a sparse adaptation method that identifies and fine-tunes only a sparse subnetwork to mitigate destructive interference between tasks. Demonstrates that fine-tuning only the identified sparse subnetwork enables good performance on multiple tasks without catastrophic forgetting.
- **Key Claims**:
  - Sparse subnetworks can be identified and fine-tuned in isolation while maintaining performance on held-out tasks.
  - This mirrors the gradient routing goal: RL fine-tuning should ideally update only the RL subnetwork, not the entire model.
  - Provides a practical reference point for what selective subnetwork fine-tuning achieves and at what cost.
- **Relevance**: MEDIUM — Adjacent work on sparse subnetwork fine-tuning in LLMs; provides methodological and empirical comparators.
- **Cite Key**: panda2024lota

---

### The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks
- **Source**: https://arxiv.org/abs/1803.03635
- **Authors**: Jonathan Frankle, Michael Carlin
- **Date**: 2018 (ICLR 2019) — 4,078 citations
- **Summary**: Introduces the lottery ticket hypothesis: dense networks contain sparse subnetworks ("winning tickets") that, when trained in isolation from their original initialisation, match the performance of the full network. Iterative magnitude pruning is used to find these tickets.
- **Key Claims**:
  - Sparse subnetworks can be identified that match full-network performance — subnetworks are real and functional.
  - Winning tickets depend on initialisation; training the subnetwork from scratch with random initialisation fails.
  - The hypothesis establishes the foundational idea that meaningful structure exists within the weight space of trained networks.
  - Gradient routing can be seen as a forward version of the lottery ticket procedure: instead of finding the subnetwork after training, it designates it before training.
- **Relevance**: MEDIUM — Foundational paper for the subnetwork persistence literature; provides theoretical grounding for gradient routing's approach.
- **Cite Key**: frankle2019lottery_ticket

---

### Playing the Lottery with Rewards and Multiple Languages: Lottery Tickets in RL and NLP
- **Source**: https://arxiv.org/abs/1906.02768
- **Authors**: Haonan Yu, Sergey Edunov, Yuandong Tian, Ari S. Morcos
- **Date**: 2019-06-06 (ICLR 2020)
- **Summary**: Extends the lottery ticket hypothesis to RL and NLP settings. Confirms that winning ticket initializations exist in RL tasks (discrete action spaces, classic control, pixel control) and in Transformer models for NLP. Winning tickets at extreme pruning rates outperform matched random initialisations.
- **Key Claims**:
  - Lottery ticket phenomenon extends to RL networks and Transformer models.
  - Sparse subnetworks found via RL training exhibit the same persistence properties as in supervised settings.
  - Winning tickets for Transformers enable one-third the size models to achieve near-equivalent performance.
- **Relevance**: MEDIUM — Establishes that the lottery ticket / subnetwork persistence phenomenon applies in RL settings, which is directly relevant to the question of whether gradient-routing structure survives RL fine-tuning.
- **Cite Key**: yu2019lottery_rl

---

### Compressed Sensing for Capability Localization in Large Language Models
- **Source**: https://arxiv.org/abs/2603.03335
- **Authors**: Anna Bair, Yixuan Even Xu, Mingjie Sun, J. Zico Kolter
- **Date**: 2026-02-11
- **Summary**: Shows that many LLM capabilities (mathematical reasoning, code generation, linguistic behaviours) are highly localised to small subsets of attention heads. Zeroing as few as five task-specific heads degrades capability by up to 65% while largely preserving other capabilities. Introduces a compressed sensing approach to identify these heads efficiently.
- **Key Claims**:
  - Transformer language models have naturally emerging capability localisation — gradient routing may be making explicit what is already partially implicit.
  - Capability-specific subsets of heads (sparse functional circuits) can be identified efficiently.
  - This suggests that even without gradient routing, some degree of subnetwork separation may naturally emerge and could be reinforced by gradient routing.
  - After RL fine-tuning, the compressed sensing methodology could be used to test whether gradient-routing-assigned subregions remain capability-specific.
- **Relevance**: MEDIUM-HIGH — Provides measurement methodology and evidence of natural capability localisation in LLMs, directly relevant to testing whether gradient routing amplifies an existing tendency.
- **Cite Key**: bair2026capability_localization

---

### Position: Capability Control Should be a Separate Goal From Alignment
- **Source**: https://arxiv.org/abs/2602.05164
- **Authors**: Shoaib Ahmed Siddiqui, Eleni Triantafillou, David Krueger
- **Date**: 2026-02 (1 citation; cites Cloud et al.)
- **Summary**: Position paper arguing that controlling what capabilities a model has (capability control) should be treated as a separate safety objective from behavioural alignment. Discusses gradient routing as a mechanism for capability control.
- **Key Claims**:
  - Capability control and alignment are distinct objectives requiring separate technical approaches.
  - Gradient routing is identified as a capability control technique.
  - The paper raises the question of whether capability control achieved during pretraining survives alignment fine-tuning — directly stating the research question.
- **Relevance**: HIGH — Provides the safety framing for the research question and explicitly raises the persistence problem.
- **Cite Key**: siddiqui2026capability_control

---

### Mitigating Forgetting Between Supervised and Reinforcement Learning Yields Stronger Reasoners
- **Source**: https://arxiv.org/abs/2510.04454
- **Authors**: Xiangchi Yuan, Xiang Chen, Tong Yu, Dachuan Shi, Can Jin, Wenke Lee, Saayan Mitra
- **Date**: 2025-10-06
- **Summary**: Studies catastrophic forgetting when combining SFT and RL, finding that RL skills are forgotten during SFT and vice versa. Proposes freezing parameters identified as critical for RL and selecting high-entropy tokens for SFT loss to prevent forgetting.
- **Key Claims**:
  - Catastrophic forgetting between SFT and RL is bidirectional and measurable.
  - Critical parameters for RL can be identified and frozen during subsequent SFT to prevent forgetting.
  - The approach of freezing "critical for RL" parameters is structurally similar to using gradient routing masks.
  - This provides a practical reference for how parameter-level interventions can prevent forgetting during sequential fine-tuning stages.
- **Relevance**: MEDIUM-HIGH — Directly addresses the forgetting mechanism between RL and supervised training steps, providing a close analogue to the gradient routing + RL fine-tuning setting.
- **Cite Key**: yuan2025mitigating_forgetting

---

### Lifelong Reinforcement Learning with Modulating Masks
- **Source**: https://arxiv.org/abs/2212.11110
- **Authors**: Eseoghene Ben-Iwhiwhu, Saptarshi Nath, Praveen K. Pilly, Soheil Koluri, Andrea Soltoggio
- **Date**: 2022-12-21 (TMLR 2023)
- **Summary**: Adapts modulating masks (binary masks on network weights) for lifelong RL with PPO and IMPALA agents. Masks prevent catastrophic forgetting across tasks by allowing linear combinations of previously learned masks to be used when learning new tasks. Solves tasks with extremely sparse rewards via mask composition.
- **Key Claims**:
  - Binary masks on weights can successfully prevent catastrophic forgetting in RL settings.
  - Previously learned mask subnetworks remain functional after subsequent RL training on new tasks.
  - Linear combination of masks enables transfer and knowledge reuse.
  - This is the closest prior work to "what happens when a gradient-routing mask is kept in place during RL fine-tuning" — it shows masks can be maintained through RL.
- **Relevance**: HIGH — Uses binary masks in RL contexts to prevent forgetting; most similar prior work to the gradient routing + RL persistence question, though from the continual RL direction.
- **Cite Key**: beniwhiwhu2022lifelong_masks

---

### From Dormant to Deleted: Tamper-Resistant Unlearning Through Weight-Space Regularization
- **Source**: https://arxiv.org/abs/2505.22310
- **Authors**: Shoaib Ahmed Siddiqui, Adrian Weller, David Krueger, Gintare Karolina Dziugaite, Michael Curtis Mozer, Eleni Triantafillou
- **Date**: 2025-05-28
- **Summary**: Studies relearning attacks on unlearned models, showing that forget-set accuracy can recover to ~100% from ~50% by fine-tuning only on the retain set. Demonstrates that resistance to relearning is predicted by weight-space properties (L2-distance and linear mode connectivity between original and unlearned models).
- **Key Claims**:
  - Linear mode connectivity between original and unlearned models predicts robustness to relearning attacks.
  - Weight-space distance measures predict whether unlearning is structurally stable.
  - These same measures could be used to assess whether gradient routing creates a stable structural basin — i.e., whether the post-routing model is far enough in mode connectivity terms from models without routing.
- **Relevance**: MEDIUM-HIGH — Provides the measurement framework (linear mode connectivity, L2 distance) for assessing structural stability of gradient-routing-induced subnetwork separation.
- **Cite Key**: siddiqui2025tamper_resistant

---

### PAFT: A Parallel Training Paradigm for Effective LLM Fine-Tuning
- **Source**: https://arxiv.org/abs/2406.17923
- **Authors**: Shiva Kumar Pentyala, Zhichao Wang, Bin Bi, Kiran Ramnath, Xiang-Bo Mao, Regunathan Radhakrishnan, Sitaram Asur
- **Date**: 2024-06-25
- **Summary**: Proposes parallel SFT and DPO fine-tuning with subsequent model merging. Crucially finds that DPO naturally results in a sparse model (sparse delta parameters) while SFT leads to a dense model. Sparsifying the delta parameters before merging reduces interference.
- **Key Claims**:
  - DPO preference alignment produces sparse weight updates — most parameters are unchanged.
  - This sparsity is natural and emerges without explicit regularisation, consistent with Mukherjee et al. (2505.11711).
  - The DPO-induced sparsity is at the delta parameter level, not at the level of the pretrained weights, suggesting DPO concentrates its updates in a subregion of weight space.
  - If gradient routing pre-specifies a subregion, the question becomes whether DPO's natural update sparsity concentrates within or outside that subregion.
- **Relevance**: MEDIUM — Confirms that DPO produces sparse weight changes, supporting the possibility that gradient-routing-induced structure survives DPO fine-tuning.
- **Cite Key**: pentyala2024paft

---

### Distillation Robustifies Unlearning
- **Source**: https://arxiv.org/abs/2506.06278
- **Authors**: Bruce Lee, Addie Foote, Alex Infanger
- **Date**: 2025-06 (8 citations; cites Cloud et al.)
- **Summary**: Shows that current LLM unlearning methods are not robust — a few fine-tuning steps revert their effects. Tests whether distillation on retain examples can make unlearning structurally robust. Notes that even idealized unlearning (training to imitate a model retrained without the forget set) is vulnerable to relearning.
- **Key Claims**:
  - Shallow unlearning is not structurally stable — fine-tuning reverts it quickly.
  - Distillation on retain data improves robustness.
  - This contrasts with SGTM (Shilov et al.), which achieves 7x more robust unlearning via gradient routing — suggesting gradient routing creates deeper structural change than unlearning methods.
  - Provides a comparison baseline for the structural robustness that gradient routing should achieve.
- **Relevance**: MEDIUM-HIGH — Establishes the landscape of unlearning robustness against which gradient routing's structural stability should be measured.
- **Cite Key**: lee2025distillation_unlearning

---

### Shared Parameter Subspaces and Cross-Task Linearity in Emergently Misaligned Behavior
- **Source**: https://arxiv.org/abs/2511.02022
- **Authors**: Daniel Aarao Reis Arturi, Eric Zhang, Andrew Ansah, Kevin Zhu, Ashwinee Panda, Aishwarya Balwani
- **Date**: 2025-11-03
- **Summary**: Studies emergent misalignment (EM) — models developing broadly misaligned behaviours after narrow harmful fine-tuning — through a geometric lens. Finds that EM parameters across tasks share low-dimensional subspaces, with high cosine similarities in fine-tuned weight updates. Shows linear mode connectivity across tasks that cause misalignment.
- **Key Claims**:
  - Misaligned behaviours are organised into specific, predictable regions of weight space — structured in the same way that gradient routing aims to structure capabilities.
  - Linear mode connectivity between models fine-tuned on different narrow harmful tasks shows they share the same structural subspace.
  - This suggests capability "containment" (gradient routing's goal) may create similar predictable weight-space regions for safe behaviours.
  - Provides a geometric framework for thinking about how RL fine-tuning might disturb these regions.
- **Relevance**: MEDIUM — Adjacent geometric analysis of parameter subspaces in fine-tuning contexts; methodologically relevant for measuring gradient routing structure persistence.
- **Cite Key**: arturi2025emergent_misalignment

---

## Themes Identified

- **RL-Induced Parameter Update Sparsity**: Mukherjee et al. (2505.11711) and Pentyala et al. (2406.17923) both find that RL fine-tuning (PPO, GRPO, DPO) intrinsically updates only 5-30% of parameters, with updates concentrating in a stable sparse subnetwork across seeds and algorithms. This is the single most important empirical context for the research question: if RL already concentrates its updates in a subnetwork, the question becomes whether gradient routing's subregion and RL's natural subregion overlap.

- **Loss Landscape Basin and Subnetwork Stability**: Mehta et al. (2112.09153), Na et al. (2205.12694), Lubana et al. (2211.08422), and Rame et al. (2401.12187) establish that flat loss basins (created by pre-training or SAM) are directly associated with reduced forgetting and subnetwork persistence. The loss-basin hypothesis for gradient routing has strong theoretical and empirical precedent in these works.

- **Capability Localisation as a Natural Property of LLMs**: Bair et al. (2603.03335), Michaud et al. (2505.15811), and Ghosal et al. (2507.09937) show that capability localisation is partially an intrinsic property of transformer architectures, which gradient routing makes explicit. This suggests gradient routing may be reinforcing existing structural tendencies rather than creating entirely new ones.

- **Structural Persistence of Gradient-Mask Interventions After Optimisation**: Ben-Iwhiwhu et al. (2212.11110), Shilov et al. (2512.05648), and Siddiqui et al. (2505.22310) all provide evidence that mask-based structural interventions can survive continued optimisation, supporting the loss-basin hypothesis. Shilov et al. in particular (7x more fine-tuning steps required to recover) provides the strongest quantitative evidence.

- **Geometric/Spectral Methods for Measuring Internal Structure**: Li et al. (2509.23024), Lubana et al. (2211.08422), Arturi et al. (2511.02022), and Golechha et al. (2502.02470) all propose spectral and geometric tools (effective rank, mode connectivity, modular clustering, cosine subspace similarity) that could be used to empirically test whether gradient-routing structure survives RL fine-tuning.

- **DPO as Low-Rank Steering (Not Deep Restructuring)**: Raina et al. (2512.11838) argues that DPO's internal effect is a low-rank activation steering mechanism concentrated in upper layers, suggesting it may not interfere with gradient-routing-induced deeper structure.

- **Alignment Tax and Representation Drift**: Lin et al. (2309.06256) and Li et al. (2509.23024) quantify how RLHF changes pretrained representations. The alignment tax literature shows RL fine-tuning does cause measurable structural drift, but the extent depends on the RL algorithm and the regularisation strength (KL penalty).

---

## Gaps

- **No paper directly studies gradient routing subnetwork persistence after RL fine-tuning without routing constraints.** This is the primary open question. The closest existing work is Mukherjee et al. (2505.11711) on RL update sparsity and Shilov et al. (2512.05648) on SGTM robustness, but neither explicitly tests the mask-removal + RL scenario.

- **No paper has used probing classifiers or activation patching to measure gradient-routing-induced subnetwork structure before and after RL fine-tuning.** The measurement methodology exists (compressed sensing, modular clustering, effective rank) but has not been applied to gradient routing + RL sequences.

- **The intersection of the lottery ticket literature and RL fine-tuning of language models is thin.** Yu et al. (1906.02768) covers LTH in RL for small networks; Mukherjee et al. (2505.11711) covers RL update sparsity in LLMs, but no paper directly studies whether gradient-routing tickets survive RL.

- **No paper has tested whether gradient routing creates wider/flatter loss basins using sharpness measures.** The theoretical connection (gradient routing → concentrated gradients → wider basins elsewhere) is implicit but unvalidated.

- **Community discussion of the loss-basin hypothesis specifically for gradient routing is absent from the academic literature** (it appears to be a novel framing for the question). The closest formulation is Mehta et al. (2112.09153) in the continual learning context.

- **Frankle & Carlin (2019) and their follow-on work on subnetwork stability under continued training at scale remains understudied in the LLM + RLHF context.** Most lottery ticket work uses supervised learning; the RL extension is limited to small networks.
