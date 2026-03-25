# Steinhardt Decomposition

## Project Components

This project asks whether gradient-routing-induced structural separation (Cloud et al., 2024) persists after mask removal and RL fine-tuning (PPO/DPO). To answer this, we need to: (1) obtain or implement gradient routing and produce a routed model, (2) integrate the routed model with an RL fine-tuning pipeline, (3) fit the full training pipeline within 24GB VRAM on an RTX 3090, (4) define and compute structural persistence metrics, (5) verify that RL actually changes the model meaningfully, (6) measure whether routed structure survives RL, and (7) run sufficient baselines and controls.

The project has eight testable components. Several are infrastructure prerequisites, some are the core scientific risks, and others are measurement/analysis tasks. The decomposition identifies one component with notably high risk: fitting PPO (with value head + reference model) within 24GB VRAM at GPT-2 124M scale. DPO is the natural fallback, but PPO is important for completeness.

## Lambda Table

| # | Component | P_success | Evidence | T (hrs) | lambda | Quick Test | Dependencies | Status |
|---|-----------|-----------|----------|---------|--------|------------|--------------|--------|
| 1 | PPO fits in 24GB VRAM at GPT-2 124M | 0.35 | PPO needs model + ref model + value head + optimizer states; 124M x4 ~ 2GB params but optimizer states + activations push to ~16-20GB; tight with generation | 1.0 | 1.05 | Load GPT-2 124M in TRL PPOTrainer with ref model, value head, fp16, batch=1; run 1 training step; check peak VRAM | None | PENDING |
| 2 | Gradient routing codebase integration | 0.40 | Cloud et al. released code but it targets their specific architectures/tasks; adapting to GPT-2 + custom tasks requires understanding their mask implementation; no existing integration with HF/TRL exists | 2.0 | 0.46 | Clone Cloud et al. repo, identify mask implementation, apply gradient masks to GPT-2 124M on a toy task for 100 steps, verify parameter divergence in masked vs. unmasked regions | None | PENDING |
| 3 | Gradient routing produces measurable structural separation at GPT-2 scale | 0.55 | Cloud et al. demonstrate localisation in small nets (MLPs, small transformers); GPT-2 124M is larger than their published experiments but still small; SGTM (Shilov et al.) works at Llama 1B+ scale so the method likely scales down | 3.0 | 0.20 | After routing training (from #2), ablate the designated subnetwork and measure capability loss; ablate non-designated region and measure capability retention; pass if >80% capability localisation | #2 | PENDING |
| 4 | RL fine-tuning produces meaningful behavioral change at GPT-2 scale | 0.60 | DPO and PPO are routinely applied to GPT-2 scale models in the TRL library examples; however, "meaningful" change requires a well-defined reward signal and enough training, and very small models sometimes plateau quickly | 2.0 | 0.26 | Fine-tune GPT-2 124M with DPO on a simple preference dataset (e.g., Anthropic HH-RLHF subset) for 500 steps; check reward model score improvement >0.1 nats or perplexity shift >5% | None | PENDING |
| 5 | Subnetwork overlap measurement is computable and discriminative | 0.70 | Mukherjee et al. (2025) provide methodology for identifying RL's sparse subnetwork (top-k changed parameters); Jaccard overlap with a known mask is straightforward to compute; the risk is that the metric is too noisy or non-discriminative (random overlap is already high for large subnetworks) | 1.5 | 0.24 | After running RL on a routed model, compute top-k changed parameters, compute Jaccard overlap with routing mask, compare to Jaccard overlap with a random mask of same size; pass if the difference is >2 standard deviations from random baseline | #2, #4 | PENDING |
| 6 | Structural persistence varies between routed and non-routed models under RL | 0.50 | This is the core scientific hypothesis; theoretical arguments support persistence (flat basins, RL sparsity) but no empirical test exists; if routing does not create meaningfully different structure from standard training, the whole project produces a null result | 4.0 | 0.17 | Run RL (DPO, 1000 steps) on both a gradient-routed model and a standard (non-routed) model; measure ablation-based localisation score before and after RL on both; pass if the routed model shows statistically different persistence than the non-routed model | #2, #3, #4 | PENDING |
| 7 | End-to-end pipeline completes within time budget | 0.75 | 5 experiments x estimated 2-4 hours each = 10-20 hours of GPU time; pipeline automation (checkpointing, metric computation) adds overhead; single RTX 3090 means serial execution | 1.0 | 0.29 | Estimate wall-clock time for one complete run (route 500 steps + RL 1000 steps + metric computation) on the actual hardware; extrapolate to 5 experiments; pass if total estimated time <48 hours | #1 or #4, #2 | PENDING |
| 8 | Loss landscape geometry measurement (Hessian/sharpness) is feasible at GPT-2 scale | 0.60 | Full Hessian is infeasible at 124M params; top-k Hessian eigenvalues via Lanczos iteration are standard (PyHessian library); however, computing Hessian-vector products over the full model is memory-intensive and may not fit alongside model storage | 1.5 | 0.34 | Load GPT-2 124M, compute top-5 Hessian eigenvalues using PyHessian or torch.autograd.functional on a 100-sample batch; check peak VRAM and wall-clock time; pass if completes in <30 min and <20GB VRAM | None | PENDING |

## Component Details

### Component 1: PPO fits in 24GB VRAM at GPT-2 124M [lambda = 1.05]

**What**: PPO fine-tuning requires loading the policy model, a frozen reference model (for KL penalty), a value head, and maintaining optimizer states for all trainable parameters. On-policy generation also requires memory for KV cache during sampling. This must all fit within 24GB VRAM on an RTX 3090.

**Why it might fail**: GPT-2 124M in fp16 is ~250MB for weights, but the reference model doubles this. The value head adds another linear layer. Adam optimizer states require 2x the trainable parameter memory. Activation memory during on-policy generation and gradient computation can be substantial. TRL's PPOTrainer has known memory overhead from its implementation of multiple forward passes per step. Total memory could exceed 24GB at reasonable batch sizes.

**Evidence for P_success = 0.35**: PPO with TRL at GPT-2 124M is at the edge of feasibility on 24GB. Multiple community reports indicate 24GB is tight for PPO even at this scale when using full fine-tuning (not LoRA). The reference model + value head + optimizer states can easily push past 20GB. However, LoRA or gradient checkpointing could make it fit -- but then we are modifying the experimental setup (LoRA changes the nature of parameter updates, which could confound subnetwork overlap measurements). Clamping to 0.35 to reflect genuine uncertainty about whether full-parameter PPO fits cleanly.

**Quick test**:
1. `pip install trl transformers accelerate`
2. Load GPT-2 124M with `AutoModelForCausalLMWithValueHead` in fp16
3. Configure `PPOTrainer` with `batch_size=1, mini_batch_size=1, gradient_accumulation_steps=1`
4. Run 1 PPO training step on a dummy input
5. Print `torch.cuda.max_memory_allocated()`

**Pass criterion**: Peak VRAM < 22GB (leaving 2GB headroom for metric computation), training step completes without OOM.

**Fail criterion**: OOM error, or peak VRAM > 23GB even with batch_size=1.

**If it fails**: DPO becomes the only RL algorithm. This reduces the paper from "PPO vs. DPO comparison" to "DPO only" but is still publishable as a workshop paper. The success criteria document notes DPO is more memory-efficient (no value head or on-policy generation). Alternatively, investigate LoRA-based PPO but acknowledge the confound in subnetwork analysis.

### Component 2: Gradient routing codebase integration [lambda = 0.46]

**What**: Cloud et al.'s gradient routing implementation must be adapted to work with GPT-2 124M from HuggingFace. This requires understanding their gradient mask implementation (how masks are applied to gradients during backprop), adapting it to the GPT-2 architecture (attention heads, MLP blocks, LayerNorm), defining a meaningful capability split (which capabilities go to which subnetwork), and producing a routed checkpoint that can be loaded into standard HF pipelines for subsequent RL fine-tuning.

**Why it might fail**: Cloud et al.'s code may be tightly coupled to their specific model architecture (they use custom small transformers, not HF models). The gradient masking mechanism may require hooks into the training loop that conflict with standard HF Trainer or TRL interfaces. Defining a meaningful "capability" to route at GPT-2 scale may require careful task design. The codebase may be research-quality (undocumented, fragile, version-pinned).

**Evidence for P_success = 0.40**: Cloud et al. released code at https://github.com/cloud-ai/gradient-routing (or similar), but there are no published examples of applying it to HF GPT-2. SGTM (Shilov et al.) reimplemented gradient masking for larger models, suggesting the concept transfers but requires engineering work. The local codebase search found no existing gradient routing code. If the codebase is well-structured, adaptation to GPT-2 is moderate engineering (2-4 hours). If it is tightly coupled to their architecture, it could require reimplementation from scratch (8-12 hours), which would push T beyond the quick-test window.

**Quick test**:
1. Clone Cloud et al.'s gradient routing repository
2. Read their mask implementation (identify the core `apply_gradient_mask` or equivalent function)
3. Write a minimal script: load GPT-2 124M, define a binary mask over 50% of MLP parameters, register backward hooks to zero gradients in masked regions, train for 100 steps on WikiText-2
4. After training, compare parameter change magnitude in masked vs. unmasked regions
5. Pass if masked region parameters changed < 10% as much as unmasked region (confirming mask works)

**Pass criterion**: Gradient masking demonstrably prevents parameter updates in designated regions (< 10% relative change), and the integration takes < 4 hours of engineering effort.

**Fail criterion**: Cloud et al.'s code cannot be adapted within 4 hours, AND reimplementing gradient masking from scratch fails to produce clean separation. (Note: gradient masking is conceptually simple -- zero out gradients via backward hooks -- so reimplementation is a viable fallback even if their code is unusable.)

**If it fails**: This would be surprising given the conceptual simplicity of gradient masking. If both their code and a reimplementation fail, there may be a fundamental issue with applying gradient masks to transformer architectures at this scale (e.g., LayerNorm interactions, attention head coupling). The project would need to fall back to a simpler architecture (MLP) or a different routing method.

### Component 3: Gradient routing produces measurable structural separation at GPT-2 scale [lambda = 0.20]

**What**: After gradient-routed training, the designated subnetwork should contain the routed capability while the rest of the network does not. This must be measurable: ablating the designated subnetwork should remove the capability, while ablating other regions should leave it intact.

**Why it might fail**: GPT-2 124M has highly distributed representations. Even with gradient masks, capabilities may leak across subnetwork boundaries through shared components (LayerNorm, attention key/query interactions, residual stream). Cloud et al.'s results are on smaller, simpler architectures where localisation is easier. At GPT-2 scale, the separation may be partial rather than clean, making subsequent persistence measurements noisy and inconclusive.

**Evidence for P_success = 0.55**: Cloud et al. demonstrate near-perfect localisation in small nets. Shilov et al. (SGTM) achieve strong localisation at Llama 1B+ scale, which is 8x larger than GPT-2 124M, suggesting the method works across scales. Ghosal et al. localise memorisation at pretraining scale. However, these results use specifically designed routing objectives and may have been tuned to their architectures. Applying the same approach to GPT-2 with an ad-hoc capability split introduces uncertainty. Setting P = 0.55 to reflect that localisation is likely but may be partial.

**Quick test**:
1. After gradient-routed training (#2), save checkpoint
2. Define ablation: zero out all parameters in the designated subnetwork
3. Evaluate capability performance on the routed task (expect degradation)
4. Define reverse ablation: zero out all parameters NOT in the designated subnetwork
5. Evaluate capability performance (expect retention)
6. Compute localisation score = (capability_with_reverse_ablation) / (capability_baseline)

**Pass criterion**: Localisation score > 0.8 (at least 80% of capability retained when non-designated parameters are ablated). Capability drops > 50% when designated subnetwork is ablated.

**Fail criterion**: Localisation score < 0.5 or capability drop from designated ablation < 20%. This would indicate insufficient structural separation for the subsequent persistence experiment to be meaningful.

**If it fails**: The routing configuration (mask topology, training duration, capability choice) may need adjustment. Possible mitigations: use a stronger routing signal (more epochs, harder mask), choose a more naturally localisable capability, or reduce to a smaller model where localisation is easier. If localisation fundamentally fails at GPT-2 scale, the project scope narrows to smaller architectures, which weakens the contribution.

### Component 4: RL fine-tuning produces meaningful behavioral change at GPT-2 scale [lambda = 0.26]

**What**: The RL fine-tuning step (PPO or DPO) must actually modify the model's behavior meaningfully. If RL barely changes the model, then "persistence" of routing structure is trivially expected and uninformative. We need to verify that RL applies genuine optimization pressure.

**Why it might fail**: GPT-2 124M is small for RLHF/DPO. Preference datasets (e.g., Anthropic HH-RLHF) are designed for larger instruction-following models. The reward signal may be too noisy or the model too small to learn meaningful preferences. DPO at this scale may produce only trivial weight changes. PPO may be unstable at small scale (known PPO instability issues).

**Evidence for P_success = 0.60**: TRL library documentation includes GPT-2 examples for both PPO and DPO. Multiple tutorials and blog posts demonstrate RL fine-tuning of GPT-2. However, "meaningful behavioral change" is a higher bar than "training loop runs without crashing." Pentyala et al. (2024) successfully apply DPO to models at this scale. Setting P = 0.60 because the infrastructure works but the behavioral effect magnitude is uncertain.

**Quick test**:
1. Fine-tune GPT-2 124M with DPO using TRL on a subset of Anthropic HH-RLHF (1000 preference pairs)
2. After 500 training steps, evaluate: (a) reward model score on held-out prompts, (b) perplexity on validation set, (c) qualitative generation comparison
3. Compute magnitude of weight change: `||theta_after - theta_before|| / ||theta_before||`

**Pass criterion**: Measurable reward improvement (>0.1 nats or >5% win rate improvement vs. base), weight change magnitude > 0.01 (relative L2 norm), and qualitative difference in generations visible.

**Fail criterion**: No reward improvement, weight change magnitude < 0.001, generations indistinguishable from base model.

**If it fails**: Try a simpler reward signal (e.g., length, sentiment, or a synthetic preference based on a known feature). Use a smaller, custom preference dataset specifically designed for GPT-2. If no RL method produces meaningful change, the experiment cannot test the loss basin hypothesis -- the project would need to switch to supervised fine-tuning as the "post-routing perturbation" (losing the RL-specific novelty but still testing mask-removal persistence).

### Component 5: Subnetwork overlap measurement is computable and discriminative [lambda = 0.24]

**What**: The core novel measurement: compute the overlap between RL's naturally sparse update subnetwork (top-k changed parameters after RL) and the gradient-routed subnetwork (the mask used during routing). This overlap tells us whether RL is respecting, avoiding, or invading the routed region.

**Why it might fail**: If the routing mask covers a large fraction of parameters (e.g., 50%), random overlap will be high, making the metric non-discriminative. Conversely, if RL changes are extremely sparse (e.g., 1% of parameters), statistical power for overlap detection is low. The Jaccard index may not be the right metric -- absolute overlap, conditional probability, or mutual information might be more appropriate. There is also the question of granularity: parameter-level vs. neuron-level vs. layer-level overlap may tell different stories.

**Evidence for P_success = 0.70**: Mukherjee et al. (2025) demonstrate that RL's sparse subnetwork is identifiable and consistent. Computing Jaccard overlap between two binary masks is trivially implementable. The main risk is not computation but discrimination -- and this can be tested by comparing against random baselines. The methodology is well-established in the pruning literature (lottery ticket hypothesis). Setting P = 0.70 because the computation is straightforward and the random baseline comparison should make it discriminative.

**Quick test**:
1. After RL fine-tuning of a routed model (#2 + #4), identify top-k changed parameters (by absolute weight delta)
2. Compute Jaccard overlap with the routing mask
3. Generate 100 random masks of the same size as the routing mask
4. Compute Jaccard overlap of RL's sparse subnetwork with each random mask
5. Compare real overlap to random distribution

**Pass criterion**: Real overlap is > 2 standard deviations from the random baseline mean (either above or below -- both are informative). The metric has sufficient statistical power to distinguish routed from random subnetworks.

**Fail criterion**: Real overlap falls within 1 standard deviation of random baseline. The metric cannot distinguish routed from random subnetworks, suggesting it is not discriminative enough to test the hypothesis.

**If it fails**: Switch to alternative metrics: CKA similarity of hidden representations in routed vs. non-routed regions, effective rank change per layer, or ablation-based persistence (does the capability remain localised after RL?). The ablation test is the most robust fallback -- it directly measures capability localisation without relying on parameter-level overlap statistics.

### Component 6: Structural persistence varies between routed and non-routed models under RL [lambda = 0.17]

**What**: This is the core scientific hypothesis. After RL fine-tuning, gradient-routed models should show measurably different structural persistence (either more or less) compared to standard (non-routed) models. This is the comparison that makes the paper publishable.

**Why it might fail**: The null hypothesis is that gradient routing does not create a meaningfully different loss basin from standard pretraining -- i.e., the routing structure is no more resistant to RL perturbation than any other structural feature of the pretrained model. If this is the case, the "loss basin hypothesis" is false, and routed vs. non-routed models show similar structural drift under RL. Note: a well-characterized null result is still publishable (per success criteria), but it is a weaker contribution.

**Evidence for P_success = 0.50**: Theoretical arguments support both directions. In favor of persistence: Shilov et al.'s 7x robustness, RL sparsity (Mukherjee et al.), DPO shallow steering (Raina et al.), flat basin theory (Mehta et al.). Against: RL optimizes a completely different objective with no routing constraint, policy gradients are qualitatively different from supervised gradients, and the routing structure may only be robust against supervised perturbation (which stays closer to the original data distribution). Setting P = 0.50 to reflect genuine equipoise on the scientific question.

**Quick test**:
1. Prepare two GPT-2 124M models: one gradient-routed, one standard (trained on same data without routing)
2. Apply identical DPO fine-tuning (same data, hyperparameters, steps) to both
3. Measure structural persistence via ablation test: localisation score before and after RL for both models
4. Measure weight overlap: fraction of RL's top-k changed parameters falling inside the routed (or equivalent-sized) region

**Pass criterion**: Statistically significant difference (p < 0.05 by permutation test) between routed and non-routed models on at least one structural persistence metric.

**Fail criterion**: No significant difference on any metric, even after 3000+ RL steps. The routed and non-routed models show indistinguishable structural drift.

**If it fails**: Publish as a negative result with mechanistic analysis of why the loss basin hypothesis is false. This is still a valuable safety-relevant finding (per success criteria). Investigate whether the failure is due to: (a) routing not creating a deeper basin, (b) RL updates not being constrained by basin geometry, or (c) the basin existing but being too shallow relative to RL optimization pressure.

### Component 7: End-to-end pipeline completes within time budget [lambda = 0.29]

**What**: The full experimental pipeline (gradient routing training + mask removal + RL fine-tuning + metric computation) for all 5 experiments must complete within a reasonable time budget (~48 hours of GPU time) on a single RTX 3090.

**Why it might fail**: If each experiment takes 6+ hours (routing: 2h, RL: 3h, metrics: 1h), five experiments total 30+ hours. With debugging, reruns, and hyperparameter adjustments, this could easily exceed available time. Additionally, Hessian eigenvalue computation (Component 8) adds significant overhead per experiment.

**Evidence for P_success = 0.75**: GPT-2 124M is a small model; forward/backward passes are fast on RTX 3090. DPO is particularly efficient (no generation step). Gradient routing training with gradient masks adds only a backward hook, negligible overhead. The main bottleneck is PPO's on-policy generation. Setting P = 0.75 because the per-component timing is reasonable, but five experiments with full metric suites push the budget.

**Quick test**:
1. Time one complete pipeline iteration: route (500 steps) + DPO (1000 steps) + ablation metrics + overlap metrics
2. Multiply by 5 for five experiments
3. Add 50% buffer for debugging and reruns

**Pass criterion**: Estimated total time < 48 hours.

**Fail criterion**: Estimated total time > 72 hours, even with optimizations.

**If it fails**: Reduce to 3-4 experiments (drop the masks-on-during-RL baseline or the random subnetwork control, as these are less critical than the core comparison). Reduce routing/RL training steps. Use gradient checkpointing to trade compute for memory and increase batch size for better GPU utilization.

### Component 8: Loss landscape geometry measurement (Hessian/sharpness) is feasible at GPT-2 scale [lambda = 0.34]

**What**: The "loss basin hypothesis" ideally should be tested directly by measuring loss landscape geometry -- specifically, the sharpness or flatness of the basin around the gradient-routed model vs. a standard model. This requires computing top Hessian eigenvalues or a sharpness metric (SAM-style).

**Why it might fail**: Full Hessian computation is O(n^2) in parameters, completely infeasible at 124M. Lanczos-based top-k eigenvalue computation requires many Hessian-vector products, each costing one forward+backward pass. At GPT-2 scale with a reasonable dataset, this could take hours per measurement and require substantial memory for the Lanczos vectors. The PyHessian library may not support HF models out of the box.

**Evidence for P_success = 0.60**: PyHessian and similar tools have been used at ResNet-50 scale (~25M params) routinely. GPT-2 124M is ~5x larger, which increases compute time proportionally but should not be infeasible. SAM-style sharpness (single perturbation + re-evaluation) is much cheaper than full Hessian eigenvalues and provides a useful approximation. However, adapting these tools to HF transformer models requires custom integration. Setting P = 0.60 because the methods exist but integration effort is uncertain.

**Quick test**:
1. Load GPT-2 124M with a 100-sample validation batch
2. Compute top-5 Hessian eigenvalues using `torch.autograd.functional.hvp` in a Lanczos loop (50 iterations)
3. Alternatively, compute SAM sharpness: perturb weights by epsilon in steepest-ascent direction, measure loss increase
4. Record VRAM usage and wall-clock time

**Pass criterion**: Top-5 Hessian eigenvalues (or SAM sharpness) computed in < 30 minutes and < 20GB VRAM.

**Fail criterion**: OOM or > 2 hours per measurement. At this cost, running it for every experiment condition is impractical.

**If it fails**: Drop the Hessian/sharpness measurement from the paper. This is a "nice to have" for the strong contribution tier but is not required for the minimum viable or solid contribution. The loss basin hypothesis can be tested indirectly through structural persistence metrics (ablation test, overlap, mode connectivity) without directly measuring basin geometry. Acknowledge this as a limitation.

## Dependency Graph

```
                    +-------+       +-------+
                    |  #1   |       |  #4   |
                    | PPO   |       | RL    |
                    | VRAM  |       | works |
                    +---+---+       +---+---+
                        |               |
                        v               |
                    +-------+           |
                    |  #7   |<----------+
                    | Time  |           |
                    | budget|           |
                    +-------+           |
                                        |
    +-------+       +-------+           |
    |  #2   |------>|  #3   |           |
    | GR    |       | Separ-|           |
    | code  |       | ation |           |
    +---+---+       +---+---+           |
        |               |              |
        |               v              v
        |           +-------+     +-------+
        +---------->|  #6   |<----|  #5   |
                    | Core  |     |Overlap|
                    | hyp.  |     |metric |
                    +-------+     +-------+

    +-------+
    |  #8   |   (independent)
    | Hess- |
    | ian   |
    +-------+
```

## Parallelisation Plan

**Can run simultaneously (no mutual dependencies)**: [#1, #2, #4, #8]
- These four components have no dependencies on each other and can be tested in parallel. This is the highest-priority parallel batch.

**Must run after #2**: [#3] (needs gradient routing implementation)

**Must run after #2 and #4**: [#5] (needs both a routed model and RL fine-tuning to compute overlap)

**Must run after #1 or #4, and #2**: [#7] (needs timing data from at least one full pipeline component)

**Must run after #2, #3, and #4**: [#6] (the core hypothesis test requires routing that works, separation that is measurable, and RL that produces meaningful change)

**Optimal execution order**:
1. **Batch 1** (parallel): #1 (PPO VRAM), #2 (GR codebase), #4 (RL behavioral change), #8 (Hessian feasibility) -- ~2 hours
2. **Batch 2** (after #2): #3 (structural separation) -- ~3 hours
3. **Batch 3** (after #2, #4): #5 (overlap metric), #7 (time budget) -- ~2 hours
4. **Batch 4** (after #2, #3, #4): #6 (core hypothesis) -- ~4 hours

Total critical path: ~11 hours of testing before the core hypothesis can be assessed.

## Showstoppers

No component has P_success < 0.05. However, two components warrant close attention:

- **Component 1 (PPO VRAM, P = 0.35)**: This is the highest-lambda component. If PPO does not fit in 24GB VRAM, the project loses the PPO vs. DPO comparison. However, DPO alone is sufficient for a publishable result. This is a degradation, not a showstopper.

- **Component 2 (GR codebase, P = 0.40)**: If Cloud et al.'s code is unusable AND reimplementation fails, the project cannot proceed. However, gradient masking is conceptually simple (backward hooks that zero gradients), so reimplementation is highly likely to work even if their code is not usable. The combined probability of both failing is estimated at < 0.05, but since reimplementation is accounted for in the P_success estimate, this is not flagged as a formal showstopper.

**Compound risk**: Components #2 and #3 together form a potential showstopper. If gradient routing cannot be implemented (#2) OR does not produce measurable separation (#3), the project fundamentally cannot proceed. The joint probability of at least one succeeding is 1 - (1-0.40) * (1-0.55) = 1 - 0.27 = 0.73, but these are serial (not parallel alternatives) -- both must succeed. Joint P = 0.40 * 0.55 = 0.22. This dependency chain should be tested first.

## Overall Project P_success

P_project = P_1 * P_2 * P_3 * P_4 * P_5 * P_6 * P_7 * P_8

Using full-scope estimates (all 8 components):
P_project = 0.35 * 0.40 * 0.55 * 0.60 * 0.70 * 0.50 * 0.75 * 0.60 = **0.0097** (roughly 1%)

This is low but expected for a research project with 8 independent components. However, several components have graceful degradation paths:

- If PPO fails (#1), DPO-only is still viable. Effective P_1 with fallback = 0.85 (DPO is well-established).
- If Hessian measurement fails (#8), it is dropped as optional. Effective P_8 = 1.0 (skip).
- If overlap metric is non-discriminative (#5), ablation-based persistence is the fallback. Effective P_5 = 0.85.

With fallback paths: P_project = 0.85 * 0.40 * 0.55 * 0.60 * 0.85 * 0.50 * 0.75 * 1.0 = **0.036** (roughly 4%)

For minimum viable contribution (workshop paper, requiring only #2, #3, #4, and #6 to succeed):
P_minimum = 0.40 * 0.55 * 0.60 * 0.50 = **0.066** (roughly 7%)

These estimates assume independence between components. In practice, some correlations exist (e.g., if gradient routing works well at GPT-2 scale, both #2 and #3 are more likely to succeed), so the actual probability may be somewhat higher.

**Recommendation**: The project is risky but tractable. The fail-fast ordering (test PPO VRAM and GR codebase first) ensures that if the project is doomed, we learn within the first 2-3 hours. The fallback paths (DPO-only, drop Hessian, ablation metrics instead of overlap) provide meaningful degradation rather than binary success/failure. A well-characterized negative result on the core hypothesis (#6) is explicitly publishable per the success criteria.
