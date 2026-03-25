# Assumption Analysis

## Summary

This analysis identified 14 assumptions underlying the research plan, of which 5 are critical (low confidence, high impact), 5 are moderate, and 4 are background. The most dangerous assumptions are not about infrastructure (the decomposition already handles those) but about the conceptual framing: specifically, that RL optimization pressure is qualitatively different from supervised fine-tuning in ways that matter for structural persistence, that "structural separation" at GPT-2 scale is binary enough to measure persistence meaningfully, and that the overlap between RL's sparse update subnetwork and the routed subnetwork is the right quantity to measure. Several critical assumptions are invisible in the current plan -- they are built into the framing rather than stated as testable claims.

## Critical Assumptions (Low confidence, High impact)

### 1. RL fine-tuning applies qualitatively different optimization pressure than supervised fine-tuning on structural separation

- **Category**: Theoretical
- **Confidence**: Low
- **Currently assumed because**: The entire novelty claim rests on the distinction between "RL fine-tuning with boundary-ignorant reward" and "supervised fine-tuning with explicit adversarial objective" (Shilov et al.). The plan treats these as fundamentally different optimization regimes that could produce different structural outcomes. This is never tested or justified -- it is the framing assumption.
- **What changes if wrong**: If RL and supervised fine-tuning affect structural separation through the same mechanism (updating parameters proportional to gradient magnitude, constrained by the same loss landscape geometry), then the Shilov et al. 7x robustness result already answers the question. The proposed work would be measuring an already-known quantity with a cosmetically different optimization algorithm, and the "novel contribution" collapses to a replication of Shilov et al. with DPO/PPO instead of SGD. Reviewers may reject the paper as incremental.
- **How to test**: Before the full experiment, run a direct comparison: take a gradient-routed model, apply supervised fine-tuning (replicating Shilov et al.'s protocol) and DPO fine-tuning with matched parameter update magnitudes (same total L2 norm of weight deltas), then compare structural persistence metrics. If the results are indistinguishable at matched update magnitudes, the "RL vs. supervised" distinction is not the relevant axis -- update magnitude is. This reframes the contribution but also reveals the true question.
- **Relevant evidence**: Raina et al. (2025) show DPO is rank-one steering in upper layers -- this is qualitatively different from supervised fine-tuning, which modifies parameters more broadly. But Mukherjee et al. (2025) show RL modifies 5-30% of parameters, overlapping with the range for supervised fine-tuning. The difference may be in location, not magnitude -- or it may not be a meaningful difference at all at GPT-2 scale.

### 2. The "loss basin" metaphor maps onto a real, measurable property of gradient-routed models that is distinct from generic pretraining basins

- **Category**: Theoretical
- **Confidence**: Low
- **Currently assumed because**: The entire framing -- "loss basin hypothesis" -- assumes gradient routing creates a specific, identifiable basin structure in the loss landscape that goes beyond what standard pretraining produces. This is the core theoretical claim, but it is treated as a hypothesis to test rather than recognized as an assumption baked into the experimental design. The experiment measures persistence (does structure survive RL?) and attributes any persistence to a "loss basin" without directly measuring whether the basin exists or is qualitatively different.
- **What changes if wrong**: If gradient routing does not create a measurably different basin from standard pretraining -- if structural persistence after RL is equal for routed and non-routed models -- then the "loss basin hypothesis" is false, but more importantly, any observed persistence in the routed model cannot be attributed to a routing-specific basin. The plan acknowledges this as a possible null result (Component 6), but does not acknowledge the deeper problem: even if persistence IS observed, it could be due to RL sparsity (Mukherjee et al.) or generic pretraining basin effects (Mehta et al.) rather than a routing-specific basin. The plan has no way to distinguish these explanations.
- **How to test**: The Hessian/sharpness measurement (Component 8) is the only component that could directly test this, but it is treated as optional ("nice to have"). It should be elevated to a required measurement. Without it, the paper can show persistence but cannot support the "loss basin hypothesis" mechanistic claim. Alternatively, measure the curvature of the loss surface specifically along the direction connecting the routed model to a model with disrupted routing structure -- if a basin exists, there should be a loss barrier.
- **Relevant evidence**: Mehta et al. (2021) show pretraining creates wide basins that reduce forgetting. Rame et al. (2024) show models from the same pretraining stay mode-connected after RLHF. But neither shows that routing creates an ADDITIONAL basin effect. The assumption that it does is extrapolation, not established fact.

### 3. Parameter-level overlap (Jaccard index of top-k changed weights) is a meaningful proxy for structural interference between RL updates and routed subnetworks

- **Category**: Methodological
- **Confidence**: Low
- **Currently assumed because**: The plan identifies subnetwork overlap as "the single most novel experimental measurement" and builds the core analysis around it. The assumption is that if RL's top-k changed parameters do not overlap with the routing mask, structure is preserved, and if they do overlap, structure is disrupted.
- **What changes if wrong**: Parameter-level overlap may be deeply misleading. Transformers propagate information through the residual stream, attention patterns, and layer normalization -- a parameter change OUTSIDE the routed subnetwork can still disrupt routed structure if it changes the inputs to the routed subnetwork (e.g., altering key/query projections that feed into routed attention heads, or shifting LayerNorm statistics). Conversely, small changes INSIDE the routed subnetwork may not disrupt the computation if they are in a flat direction of the loss landscape. If the metric is misleading, the paper's central novel measurement is unreliable, and conclusions drawn from it could be wrong in either direction.
- **How to test**: Compute both the parameter-level overlap AND the ablation-based persistence test. If they disagree (e.g., low parameter overlap but the ablation test shows degraded localisation, or high overlap but localisation persists), the parameter-level metric is not a reliable proxy. This comparison should be explicitly planned as a validation of the metric itself, not just treated as "multiple metrics for robustness."
- **Relevant evidence**: The pruning/lottery ticket literature uses parameter-level overlap extensively, but for measuring similarity between two pruned subnetworks, not for measuring causal interference. The mechanistic interpretability literature (Anthropic circuit tracing, attribution graphs) emphasizes that causal contribution is not the same as parameter magnitude. No paper has validated parameter-level overlap as a predictor of structural persistence in gradient-routed models.

### 4. GPT-2 124M with an ad-hoc capability split is a valid testbed for the gradient routing loss basin hypothesis

- **Category**: Scope
- **Confidence**: Low
- **Currently assumed because**: Compute constraints force the use of GPT-2 124M. The plan notes this is a limitation but treats it as an acceptable one because "all existing gradient routing experiments are also at small scale." However, the plan does not address whether GPT-2 124M with an unspecified capability split produces the same kind of structural separation as Cloud et al.'s carefully designed small-net experiments.
- **What changes if wrong**: Cloud et al.'s results use architectures and tasks specifically designed to make gradient routing work well. GPT-2 124M is a general-purpose language model with highly distributed representations. The "capability" to be routed has not been defined in the plan -- this is a major gap. If the capability split is not well-chosen, gradient routing may produce weak or noisy separation (Component 3 addresses this risk), but more subtly, even if ablation tests show "80% localisation," the routed structure may be qualitatively different from Cloud et al.'s clean localisation -- more like a statistical bias than a crisp structural boundary. The "loss basin" around such a fuzzy boundary may not be deep or well-defined, making the experiment a test of a degenerate case rather than the intended hypothesis.
- **How to test**: Before running the full experiment, replicate Cloud et al.'s simplest result on their architecture and task, then progressively scale up: (1) their architecture + their task, (2) GPT-2 + their task, (3) GPT-2 + your chosen capability. If localisation quality degrades significantly at each step, the testbed is not suitable for testing the loss basin hypothesis. Also, explicitly define and justify the capability split before running any experiments.
- **Relevant evidence**: Cloud et al. (2024) demonstrate localisation on small transformers with specific tasks. Shilov et al. (2025) extend to Llama 1B, but with SGTM (a modified variant) and on knowledge removal tasks specifically. Ghosal et al. (2025) work at pretraining scale but on memorisation (a simpler form of localisation). No published work demonstrates gradient routing localisation on GPT-2 124M with arbitrary capabilities.

### 5. Mask removal is the correct operationalization of "removing the routing constraint"

- **Category**: Methodological
- **Confidence**: Low
- **Currently assumed because**: The plan frames the experiment as "gradient routing then mask removal then RL fine-tuning." This treats mask removal as a clean transition from "constrained" to "unconstrained" training. But gradient masks during training are not just constraints on the current step -- they shape the loss landscape that subsequent optimization traverses.
- **What changes if wrong**: Abruptly removing masks may cause an immediate gradient shock -- the model suddenly receives gradients it has never seen in the masked regions, which could produce a transient period of instability unrelated to the loss basin hypothesis. The plan would measure this instability and potentially attribute it to "RL destroying routing structure" when in fact it is an artifact of the mask removal procedure. The results would conflate "does the basin persist?" with "does abrupt mask removal cause instability?" A more careful operationalization might involve gradual mask relaxation, or measuring persistence starting from a stabilized post-mask-removal checkpoint (after a few steps of unmasked training to let the model re-equilibrate).
- **How to test**: Run a control: after mask removal, do a small number of supervised training steps on the SAME data used during routing (but without masks), then measure structural separation. If separation is preserved after this equilibration but lost after RL, the RL is genuinely the cause. If separation is already degraded just from the equilibration step, the mask removal itself is the problem, not RL. Also compare abrupt vs. gradual mask removal (e.g., linearly interpolating mask values from 0 to 1 over 100 steps).
- **Relevant evidence**: Ben-Iwhiwhu et al. (2022) keep masks active throughout RL, explicitly avoiding the mask removal problem. No paper has studied what happens at the moment of mask removal. Cloud et al. (2024) do not study mask removal. This is a genuine gap in the plan's design.

## Moderate Assumptions (Medium confidence or Medium impact)

### 6. DPO and PPO provide a meaningful comparison for "RL fine-tuning" as a category

- **Category**: Scope
- **Confidence**: Medium
- **Currently assumed because**: The plan uses "RL fine-tuning (PPO/DPO)" as the post-routing perturbation, treating PPO and DPO as two representatives of "RL." But DPO is an offline method that computes a closed-form loss over preference pairs (essentially supervised), while PPO is an on-policy method with policy gradients, value functions, and KL penalties. They are profoundly different optimization algorithms.
- **What changes if wrong**: If DPO and PPO produce different structural persistence results (which is likely, given Raina et al.'s finding that DPO is shallow rank-one steering), the paper cannot conclude anything about "RL fine-tuning" as a category -- only about each specific algorithm. This is not a failure per se, but it weakens the headline claim. More importantly, if PPO fails to fit in VRAM (P=0.35) and the paper is DPO-only, and DPO is essentially a supervised method, then the paper is testing "supervised fine-tuning with a different loss function" rather than "RL," which undermines the novelty claim vs. Shilov et al.
- **How to test**: If DPO is the only viable algorithm, explicitly compare DPO with standard supervised fine-tuning (cross-entropy on the same data) to establish that DPO produces qualitatively different structural effects. If DPO and supervised FT look similar, the "RL" framing is misleading.
- **Relevant evidence**: Raina et al. (2025) show DPO is rank-one steering. Mukherjee et al. (2025) show PPO and DPO modify different proportions of parameters. Pentyala et al. (2024) confirm DPO produces sparse weight deltas. These papers collectively suggest DPO and PPO are structurally very different, which makes them a poor pair of representatives for a unified "RL" category.

### 7. The ablation test (zero out subnetwork weights) is a valid measure of "structural separation" in transformers

- **Category**: Methodological
- **Confidence**: Medium
- **Currently assumed because**: The plan uses ablation as the primary measure of localisation (Component 3) and as the gold standard for persistence. Ablation is the standard evaluation in the gradient routing literature (Cloud et al., Shilov et al.).
- **What changes if wrong**: Zeroing out a subnetwork in a transformer is a harsh intervention. Due to the residual stream, zeroing out parameters in one layer sends zero (or biased) inputs to all subsequent layers, potentially causing cascading failures that are artifacts of the ablation procedure rather than evidence of localisation. A capability might be partially distributed but still produce high ablation scores because the cascading failure destroys the entire computation, not just the localised capability. Conversely, a well-localised capability might show low ablation scores if the routing mask does not perfectly align with the computation graph (e.g., the capability also uses some shared attention heads not included in the mask).
- **How to test**: Use multiple ablation methods: zero ablation, mean ablation (replace with mean activations), and noise ablation. If they give different localisation scores, the metric is measuring the ablation method as much as the localisation. Also compare with activation patching (from the mechanistic interpretability literature), which is more causally grounded.
- **Relevant evidence**: The mechanistic interpretability community (Anthropic, Neel Nanda et al.) has extensively documented that naive ablation (zeroing) can be misleading in transformers due to distribution shifts. Mean ablation or resample ablation is preferred. Cloud et al. use simple ablation, but their architectures are simpler (no residual stream in some cases).

### 8. A single routing strength and mask topology is sufficient to characterize the loss basin

- **Category**: Scope
- **Confidence**: Medium
- **Currently assumed because**: The compute budget (5 experiments, RTX 3090) constrains the number of conditions. The plan mentions "ablation study on routing strength" as a solid-contribution target, but the minimum viable plan uses a single routing configuration. The implicit assumption is that if the loss basin exists, it will be detectable with one well-chosen configuration.
- **What changes if wrong**: The loss basin depth may depend critically on routing strength, mask topology (which layers are routed), and the number of routing epochs. A single configuration might happen to sit at a degenerate point (too weak to create a basin, or so strong it creates an artifact). Results from one configuration do not establish the hypothesis -- they establish one data point that could be anywhere on the curve. A null result at one configuration does not disprove the hypothesis; a positive result at one configuration does not establish it robustly.
- **How to test**: Even within the 5-experiment budget, dedicate 2 experiments to different routing strengths (e.g., 500 vs. 2000 routing steps, or 30% vs. 70% mask coverage) and compare persistence. This trades one baseline condition for a routing-strength comparison, which may be more informative.
- **Relevant evidence**: Cloud et al. (2024) show that routing effectiveness depends on mask strength and training duration. Shilov et al. (2025) use a specific SGTM configuration that was tuned for robustness. The plan does not specify how the routing configuration will be chosen, which is a significant design gap.

### 9. The research question is stable against concurrent work from Cloud et al. and related groups

- **Category**: Independence
- **Confidence**: Medium
- **Currently assumed because**: The plan acknowledges scooping risk but treats it as a timing issue ("move quickly"). The deeper assumption is that the research question as framed will still be novel by the time experiments complete and a paper is written. Cloud (2025) explicitly identifies this as an open question in their research agenda, meaning they or their collaborators may already be working on it.
- **What changes if wrong**: If Cloud et al. publish results on gradient routing persistence under RL before this paper is submitted, the contribution collapses from "first empirical test" to "replication/extension." The novelty assessment explicitly depends on no existing paper combining the three elements. A single preprint could invalidate this. Given that this plan operates on a local RTX 3090 with limited scale, a well-resourced lab doing the same experiment at larger scale would comprehensively supersede this work.
- **How to test**: Monitor arXiv, the gradient routing GitHub repo, and Cloud et al.'s publication profiles weekly. Reach out to Cloud directly to ask about ongoing work (the plan recommends this but does not make it a prerequisite). If overlapping work is discovered, pivot the contribution: focus on the specific measurements they do not include (e.g., the subnetwork overlap measurement, Hessian characterization, or DPO-specific analysis).
- **Relevant evidence**: Cloud (2025) Selective Modularity agenda explicitly identifies RL robustness as an open question. Siddiqui et al. (2026) raise it as a position paper question. The explicit identification as open may mean it is being actively pursued.

### 10. The non-routed baseline provides a valid counterfactual for measuring routing-specific effects

- **Category**: Baseline
- **Confidence**: Medium
- **Currently assumed because**: The plan uses "standard (non-gradient-routed) model + RL fine-tuning" as the primary baseline. The implicit assumption is that any difference in structural persistence between the routed and non-routed model is attributable to gradient routing.
- **What changes if wrong**: The routed and non-routed models differ in more than just routing. The routed model was trained with gradient masks, which means it saw different effective learning rates across parameters, different gradient distributions, and potentially converged to a different region of parameter space for reasons other than structural separation. Any observed difference in post-RL persistence could be due to the training procedure difference (masked vs. unmasked gradients) rather than the resulting structural separation. The confound is that routing changes both the structure AND the training trajectory.
- **How to test**: Add a "gradient noise" baseline: train a model with random gradient masks (50% of gradients zeroed randomly each step, different mask each step). This model has the same training procedure perturbation (zeroed gradients) without producing structural separation. If this model shows similar persistence to the routed model, then the training procedure (not the structure) explains the result.
- **Relevant evidence**: This is a standard confound in the ML fairness and causal inference literature -- the treatment (gradient routing) affects both the mediator (structural separation) and the outcome (persistence) through multiple paths. No paper in the gradient routing literature has used a "random mask" control to isolate the structural separation mechanism from the training procedure effect.

## Background Assumptions (High confidence, Low impact)

### 11. The gradient routing concept is sound and the published results are reproducible

- **Category**: Theoretical
- **Confidence**: High
- **Currently assumed because**: Cloud et al. (2024) and Shilov et al. (2025) provide the foundational results. The plan builds entirely on their work.
- **What changes if wrong**: If gradient routing does not actually produce structural separation (i.e., the published results do not reproduce), the entire project is invalidated. However, this is unlikely given independent replications and extensions (Shilov et al., Ghosal et al., community reports).
- **How to test**: Component 3 of the decomposition directly tests this.
- **Relevant evidence**: Multiple independent confirmations exist. SGTM (Shilov et al.) is from a different lab. Ghosal et al. extend the concept to a different domain. Community replications are noted in the synthesis.

### 12. PyTorch backward hooks provide correct gradient masking

- **Category**: Data/Resource
- **Confidence**: High
- **Currently assumed because**: The reimplementation fallback for gradient routing relies on backward hooks to zero gradients. This is a standard PyTorch API.
- **What changes if wrong**: If backward hooks do not correctly intercept and modify gradients (e.g., due to torch.compile, AMP, or gradient accumulation interactions), the gradient masking would be incorrect and routing would fail silently. This would be subtle because training would still proceed, but without actual routing.
- **How to test**: Component 2's quick test directly validates this by checking parameter divergence in masked vs. unmasked regions.
- **Relevant evidence**: Backward hooks are a well-established PyTorch feature. Cloud et al. presumably use them or an equivalent mechanism. The main risk is interaction with mixed precision or newer PyTorch features.

### 13. HuggingFace GPT-2 124M is a standard, well-understood model

- **Category**: Data/Resource
- **Confidence**: High
- **Currently assumed because**: GPT-2 124M from HuggingFace is used as the base model. It is assumed to be a well-behaved starting point for gradient routing and RL fine-tuning.
- **What changes if wrong**: If the HF GPT-2 checkpoint has any idiosyncrasies (unusual weight initialization, tokenizer issues, or architecture differences from the original GPT-2), they could confound results. However, GPT-2 is one of the most studied models in the literature.
- **How to test**: Verify basic perplexity on WikiText-2 matches published baselines before starting experiments.
- **Relevant evidence**: GPT-2 124M has been used in thousands of papers and is the default small-scale testbed for NLP research.

### 14. Standard preference datasets (e.g., Anthropic HH-RLHF) provide a viable reward signal for GPT-2

- **Category**: Data/Resource
- **Confidence**: High
- **Currently assumed because**: The plan uses existing preference datasets for DPO/PPO fine-tuning. Component 4 tests whether RL produces meaningful behavioral change, but assumes the dataset is at least usable.
- **What changes if wrong**: If the preference dataset is entirely mismatched with GPT-2's capabilities (e.g., preferences require instruction-following ability that GPT-2 lacks), RL training may produce degenerate behavior rather than meaningful alignment. However, the plan includes a synthetic reward fallback.
- **How to test**: Component 4's quick test covers this.
- **Relevant evidence**: TRL documentation includes GPT-2 + DPO examples. Community implementations exist.

## Assumption Dependency Map

```
Assumption 1 (RL vs. supervised is different)
  |
  +-- If false --> Assumption 6 (DPO vs. PPO comparison) becomes irrelevant
  |                (both are "supervised-like" and the paper is incremental vs. Shilov et al.)
  |
  +-- If false --> Assumption 5 (mask removal operationalization) matters less
                   (the question simplifies to "does any further training disrupt routing?")

Assumption 2 (loss basin is real and routing-specific)
  |
  +-- If false --> Assumption 8 (single routing strength sufficient) is moot
  |                (there is no basin to characterize at any strength)
  |
  +-- Partially depends on --> Assumption 4 (GPT-2 is a valid testbed)
                                (the basin may exist but not be detectable at GPT-2 scale)

Assumption 3 (parameter overlap is meaningful)
  |
  +-- Independent of other assumptions, but if wrong:
      conclusions from the "core novel measurement" are unreliable,
      though ablation-based fallback partially compensates

Assumption 4 (GPT-2 + ad-hoc split is valid)
  |
  +-- If false --> Assumption 2 (loss basin) cannot be tested here
  |
  +-- If false --> Assumption 8 (single config sufficient) is moot

Assumption 5 (mask removal is correct operationalization)
  |
  +-- If false --> All persistence measurements are confounded by
      mask removal artifacts, making Assumptions 2, 3, and 8 untestable

Assumption 10 (non-routed baseline is valid counterfactual)
  |
  +-- If false --> Assumption 2 (routing-specific basin) cannot be
      distinguished from generic training procedure effects
```

The most dangerous dependency chain is: **5 -> 2 -> 8**. If mask removal creates artifacts (Assumption 5), the loss basin cannot be tested (Assumption 2), and routing strength comparisons are meaningless (Assumption 8). This entire chain is currently invisible in the decomposition.

The second most dangerous chain is: **1 -> 6**. If RL is not qualitatively different from supervised FT (Assumption 1), the DPO/PPO comparison (Assumption 6) is irrelevant, and the paper's novelty claim over Shilov et al. is fragile.

## Recommendations

### Must test before proceeding

1. **Assumption 5 (mask removal operationalization)**: Add an explicit "post-mask-removal equilibration" control. After removing the mask, run a small number of unmasked supervised training steps on the routing data before proceeding to RL. If structural separation degrades during equilibration, the experiment is measuring mask removal artifacts, not RL effects. This test costs essentially zero additional compute (a few minutes of training) and protects against a fundamental confound.

2. **Assumption 1 (RL vs. supervised distinction)**: In the first experiment, include a supervised fine-tuning condition with matched parameter update magnitude alongside the DPO condition. If they produce indistinguishable structural persistence, reframe the paper around "optimization pressure magnitude" rather than "RL vs. supervised," which is still a valid contribution but requires different framing.

3. **Assumption 4 (GPT-2 validity)**: Define and justify the capability split before running any experiments. Do not leave this as an implementation detail -- it is a design choice that determines whether the experiment is testing the intended hypothesis or a degenerate case.

### Suggest plan revision

4. **Assumption 2 (loss basin is real)**: Elevate the Hessian/sharpness measurement from "optional nice-to-have" to a core requirement. Without direct evidence that gradient routing creates a measurably different loss landscape, the paper can only show persistence (or lack thereof) without supporting the mechanistic "loss basin" claim. If Hessian measurement is infeasible (Component 8), use the cheaper SAM sharpness metric instead, but do not drop it entirely. Alternatively, rename the hypothesis -- "structural persistence hypothesis" rather than "loss basin hypothesis" -- and position the paper as purely empirical rather than mechanistic.

5. **Assumption 3 (parameter overlap validity)**: Pre-register the ablation test as the primary metric and treat parameter-level overlap as an exploratory/secondary metric. Explicitly plan a metric validation analysis comparing ablation-based persistence with overlap-based predictions. If they disagree, report the disagreement as a finding rather than sweeping it aside.

6. **Assumption 10 (baseline validity)**: Add a random-mask-during-training control to the baseline set. This isolates the effect of structured gradient masking (routing) from unstructured gradient perturbation (training procedure artifact). This is more informative than the current "random subnetwork control" (Baseline 4 in success criteria), which applies a random mask at evaluation time but not during training.

### Acceptable risks

7. **Assumption 6 (DPO vs. PPO as RL representatives)**: Accept that if PPO fails, the paper becomes DPO-focused. Mitigate by explicitly comparing DPO with supervised FT to establish that DPO adds something beyond what supervised methods provide.

8. **Assumption 8 (single routing strength)**: Accept for the minimum viable contribution. If results are promising, use the remaining experiment budget to vary routing strength rather than adding another baseline.

9. **Assumptions 9, 11-14 (scooping, reproducibility, tooling)**: These are standard research risks with no plan-specific mitigation needed beyond what the decomposition already identifies. Monitor arXiv for concurrent work but do not delay execution.
