# Success Criteria

## State of the Art

### Current Best Methods
| Method | Source | Key Metric | Value | Year |
|--------|--------|------------|-------|------|
| SGTM (Selective Gradient Masking) | Shilov et al. (arXiv:2512.05648) | Adversarial FT steps to recover ablated capability | 7x more than RMU baseline | 2025 |
| Gradient Routing | Cloud et al. (arXiv:2410.04332) | Capability localisation accuracy (ablation test) | Near-perfect localisation in small nets | 2024 |
| RL sparse subnetwork characterisation | Mukherjee et al. (arXiv:2505.11711) | % parameters modified by RL FT | 5-30% across 10 algorithms | 2025 |
| D-STEER (DPO steering analysis) | Raina et al. (arXiv:2512.11838) | Rank of DPO weight delta | Rank-1 in upper layers | 2025 |
| Lifelong RL with modulating masks | Ben-Iwhiwhu et al. (arXiv:2212.11110) | Task retention under sequential RL | Masks preserve prior task performance | 2022 |
| Pretrain basin width vs. forgetting | Mehta et al. (arXiv:2112.09153) | Catastrophic forgetting reduction | Basin sharpness optimisation outperforms CL methods | 2021 |
| Mode connectivity analysis | Lubana et al. (arXiv:2211.08422) | Linear mode connectivity between FT variants | Different mechanisms break connectivity | 2022 |
| Warm RLHF basin persistence | Rame et al. (2024) | Mode connectivity after RLHF | Models from same pretrain stay in same basin | 2024 |

### SOTA Summary

The field currently exists at the intersection of three mature research lines that have not yet been connected. **Gradient routing** (Cloud et al., 2024; Shilov et al., 2025) has established that training-time gradient masks can reliably localise capabilities into designated subnetworks, and that the resulting structural separation is robust -- SGTM models require 7x more adversarial supervised fine-tuning steps to recover ablated capabilities compared to standard unlearning methods. However, all robustness testing has used supervised fine-tuning with explicit adversarial objectives, not RL fine-tuning with boundary-ignorant reward signals.

**RL fine-tuning sparsity** (Mukherjee et al., 2025; Balashov, 2025) has independently established that RL algorithms consistently modify only 5-30% of model parameters, with strong cross-seed and cross-algorithm overlap in which parameters are selected. This suggests that pretrained model structure heavily constrains where RL updates concentrate. Complementarily, Raina et al. (2025) show that DPO specifically operates as a rank-one steering mechanism in upper layers, suggesting it may be structurally too shallow to disrupt deeper gradient-routing-induced separation.

The **loss basin / continual learning** literature (Mehta et al., 2021; Lubana et al., 2022; Rame et al., 2024) provides the theoretical framework: pretrained weights sit in wide loss basins that resist catastrophic forgetting, models sharing the same pretraining initialisation remain mode-connected after fine-tuning (including RLHF), and linear mode connectivity serves as a diagnostic for whether deep mechanisms have been altered. The critical open question -- which no paper has addressed -- is whether gradient routing creates an *additional* basin-deepening effect that specifically preserves subnetwork boundaries under RL pressure, and whether RL's naturally sparse update subnetwork overlaps with or avoids the gradient-routed region.

## Benchmarks

### Standard Evaluation
| Benchmark/Dataset | Metrics | Typical Range | Notes |
|-------------------|---------|---------------|-------|
| Gradient routing ablation test (Cloud et al.) | Capability retention after subnetwork ablation; localisation score | Near-100% localisation in small nets | Tests whether capabilities remain confined to designated subnetwork |
| Adversarial fine-tuning recovery (Shilov et al.) | Steps to recover ablated capability; % capability recovery vs. FT steps | 7x more steps for SGTM vs. RMU | Standard robustness measure for routing/unlearning |
| RL sparse subnetwork overlap (Mukherjee et al.) | Jaccard index of top-k changed parameters; overlap ratio | 5-30% of params modified; high cross-seed overlap | Must be adapted to measure overlap with routing mask |
| Linear mode connectivity (Lubana et al.) | Loss barrier on interpolation path between models | 0 barrier = same basin; positive barrier = different basins | Standard test for whether fine-tuning changed deep mechanisms |
| Structural persistence metrics | Cosine similarity of weight deltas; CKA of hidden representations; effective rank change | Varies by layer and method | No single established threshold; relative comparisons across conditions |
| Reward model score (for RL quality) | Reward model mean score; win rate vs. base model | Depends on reward model | Needed to confirm RL fine-tuning actually worked (not vacuous) |
| Perplexity on held-out text | Perplexity (lower is better) | Depends on model size and data | Sanity check that model retains language modelling capability |

### Required Baselines
For this work to be publishable, it must compare against:
1. **Standard (non-gradient-routed) model + RL fine-tuning** -- to establish that gradient routing creates measurably different structural outcomes compared to standard pretraining under the same RL pressure. Without this baseline, any observed persistence could be a generic property of pretraining, not specific to gradient routing.
2. **Gradient-routed model + supervised fine-tuning (mask removed)** -- to replicate/extend Shilov et al.'s finding in the same experimental setup, providing a direct comparison between supervised FT and RL FT on the same gradient-routed model. This is the most important baseline because Shilov et al.'s 7x robustness result is the closest existing benchmark.
3. **Gradient-routed model with masks kept active during RL** -- to establish the "ceiling" of structural preservation (masks enforced = maximum separation) and quantify how much structure is lost specifically due to mask removal.
4. **Random subnetwork baseline** -- to confirm that measured overlap/persistence statistics differ from chance. Randomly assign a subnetwork of the same size as the routing mask and measure the same metrics. This controls for trivial explanations.
5. **Gradient-routed model with no further training (snapshot)** -- as the reference point for measuring degradation. All structural persistence metrics should be computed relative to this post-routing, pre-RL checkpoint.

## Publishability Criteria

### Target Venues
- **Primary**: NeurIPS 2026 (main conference) -- combines ML methodology (gradient routing, loss basin geometry) with safety-relevant implications (structural robustness of capability control). NeurIPS has strong tracks in both areas.
- **Secondary**: ICLR 2027 -- strong venue for mechanistic and representation-level analysis of neural networks. The mode connectivity and structural persistence aspects fit well.
- **Alternative primary**: ICML 2027 -- appropriate if the paper emphasises the optimisation dynamics and loss landscape geometry aspects more heavily.
- **Workshop (near-term)**: NeurIPS 2026 SoLaR (Socially Responsible Language Modelling Research) or ICML 2026 Workshop on Mechanistic Interpretability -- for preliminary results or a focused subset of findings.
- **Safety-specific**: AAAI 2027 SafeAI Workshop, or a standalone submission to the Alignment Forum / LessWrong (where the gradient routing community is active) for rapid dissemination before formal peer review.

### Success Thresholds

**Minimum viable (workshop paper)**:
- Demonstrate a working gradient-routing-then-mask-removal-then-RL pipeline on at least one small model (GPT-2 scale or smaller)
- Show at least one quantitative measure of structural persistence (e.g., subnetwork overlap, ablation test, or CKA) comparing the gradient-routed model before and after RL fine-tuning
- Include the standard (non-routed) baseline for comparison
- Provide a preliminary answer to whether structure persists, degrades gradually, or collapses rapidly
- Results on at least two RL algorithms (PPO and DPO)

**Solid contribution (main conference)**:
- Complete characterisation across all five baselines listed above
- Subnetwork overlap measurement between RL's sparse update set and the gradient-routed subnetwork (the core novel measurement identified in the novelty assessment)
- Degradation dynamics: track structural persistence as a function of RL training steps, showing the trajectory (gradual, sudden, or stable)
- Ablation study on routing strength: vary the number of gradient-routing epochs and/or mask strength, showing how initial separation strength predicts post-RL persistence
- Linear mode connectivity test between post-routing and post-RL models
- At least one loss landscape geometry measurement (Hessian eigenspectrum or sharpness metric) showing whether gradient routing creates a measurably different basin than standard pretraining
- Clear articulation of the safety implications with concrete recommendations for practitioners

**Strong contribution (best paper contender)**:
- All of the above, plus:
- Formal characterisation of the "loss basin hypothesis" with theoretical grounding (e.g., connecting routing mask strength to basin curvature via Hessian analysis)
- Scaling analysis across at least 2-3 model sizes (e.g., small transformer, GPT-2 124M, GPT-2 355M if memory permits with gradient checkpointing)
- Mechanistic explanation of why structure persists or collapses (e.g., using attribution graphs or crosscoders to identify which circuits change under RL)
- Discovery of a predictive metric: some measurable property at the end of gradient routing that predicts how much RL training the structure can withstand
- Practical recommendations for how to set gradient routing hyperparameters to maximise post-RL persistence, validated experimentally

### Negative Result Criteria
A negative result is publishable if:
- **The experimental setup is rigorous**: All five baselines are included, metrics are well-justified, and the pipeline is verified to work correctly (RL actually improves reward, gradient routing actually creates separation before mask removal).
- **The negative finding is clearly characterised**: e.g., "structure collapses within N RL steps for all routing strengths tested" with precise quantification of the collapse trajectory.
- **The failure mode is mechanistically explained**: Using overlap measurements, mode connectivity, or interpretability tools to show *why* the structure does not persist (e.g., RL updates concentrate inside the routed subnetwork, or the basin is too shallow to resist policy gradient updates).
- **The implications are clearly stated**: If gradient routing structure does not survive mask removal + RL, this has direct implications for the viability of gradient routing as a practical safety technique in standard RLHF pipelines. This is safety-relevant even (especially) if the answer is negative.
- **The result is not obvious**: Simply showing "RL destroys all structure" without characterising why, when, and how is not sufficient. The paper must add understanding, not just confirmation.

## Minimum Viable Contribution

The smallest valuable outcome from this research is a rigorous empirical measurement -- even on a single small model -- showing whether gradient-routing-induced subnetwork separation persists, degrades gradually, or collapses rapidly after mask removal and RL fine-tuning (PPO or DPO), with at least one structural persistence metric (subnetwork ablation test or weight overlap) compared against a non-routed baseline. This is valuable because:

1. **No such measurement exists.** The overlap between RL's sparse update subnetwork and a gradient-routed subnetwork has never been computed. Even a single data point fills an explicit gap identified by Cloud (2025) and Siddiqui et al. (2026).
2. **The answer directly informs safety practice.** If gradient routing structure survives mask removal + RL, it validates gradient routing as compatible with standard RLHF pipelines (route early, then fine-tune normally). If it does not, practitioners know they must maintain masks throughout training, fundamentally changing how gradient routing would be deployed.
3. **Even partial results are informative.** If PPO destroys structure but DPO preserves it (or vice versa), this reveals something important about the structural footprint of different RL algorithms and is publishable as a comparative finding.

A minimal but well-executed version of this experiment, with clear methodology and honest reporting, would be appropriate for a workshop paper or an Alignment Forum post that the gradient routing community would find directly useful.

## Risks to Success

- **Gradient routing codebase compatibility**: Cloud et al.'s gradient routing implementation may not trivially work with standard RL fine-tuning libraries (e.g., TRL, trlX). Integrating gradient routing pretraining with a subsequent RL pipeline on the same model could require significant engineering. **Mitigation**: Start with Cloud et al.'s released codebase and a minimal RL implementation (e.g., simple PPO from trl or a custom loop). Test integration early in a "smoke test" experiment before investing in full runs.

- **Compute constraints (RTX 3090, 24GB VRAM)**: GPT-2 124M fits comfortably, but RL fine-tuning (especially PPO with value head, reference model, and reward model) can require 2-4x the memory of supervised training. Running all five baselines across multiple routing strengths and RL algorithms could be time-intensive. **Mitigation**: Use gradient checkpointing, mixed precision (fp16/bf16), and small batch sizes. Consider LoRA for the RL fine-tuning stage to reduce memory. DPO is more memory-efficient than PPO (no value head or on-policy generation). Prioritise the most informative experiments first (routed+RL vs. non-routed+RL, with DPO as the first RL algorithm).

- **Measurement validity**: Structural persistence is a multifaceted concept with no single gold-standard metric. Different metrics (ablation test, weight overlap, CKA, mode connectivity, Hessian eigenspectrum) could give conflicting signals, making it hard to draw clean conclusions. **Mitigation**: Use multiple complementary metrics and report all of them honestly. Pre-register the primary metric (subnetwork ablation test -- does the capability remain localised after RL?) before running experiments, and treat others as secondary/exploratory.

- **Confounds from model scale**: Results on GPT-2-scale models may not generalise to larger models where gradient routing is most safety-relevant. Reviewers may question external validity. **Mitigation**: Acknowledge this limitation explicitly. Frame the contribution as "first empirical characterisation" rather than "definitive answer". Note that all existing gradient routing experiments (Cloud et al., Shilov et al.) are also at small scale (up to 254M parameters), so this is a field-wide limitation, not specific to this work. If possible, include at least two model sizes to show a trend.

- **Trivial outcomes**: It is possible that the result is boringly predictable -- e.g., "of course RL destroys structure, it's optimising a different objective" or "of course structure persists, RL only changes 5% of parameters." **Mitigation**: The degradation dynamics (gradual vs. sudden, which layers first, dependence on routing strength) are informative even if the directional result is predictable. The subnetwork overlap measurement is novel regardless of outcome. Frame the paper around the characterisation, not just the binary yes/no answer.

- **Being scooped**: Cloud et al. have an active "Selective Modularity" research agenda and may be pursuing this exact experiment. Siddiqui et al. (2026) explicitly raised the question, potentially signalling ongoing work. **Mitigation**: Move quickly. Publish preliminary results on the Alignment Forum for timestamping. Consider reaching out to Cloud et al. to check for overlap or propose collaboration. A workshop submission at the earliest available venue provides formal priority.

- **RL fine-tuning may not "work" at GPT-2 scale**: PPO/DPO on very small models may produce minimal behavioral change, making it hard to test whether RL pressure is sufficient to threaten structural separation. If RL barely changes the model, persistence is trivially expected. **Mitigation**: Verify that RL fine-tuning produces measurable behavioral change (reward improvement, perplexity shift, win-rate vs. base) before interpreting structural persistence results. If RL effect is too weak, increase training steps or use a stronger reward signal. Report the magnitude of RL effect alongside structural persistence for full context.
