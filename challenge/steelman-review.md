# Steelman Review

## Overall Assessment

This is a well-motivated research plan attacking a genuinely open question at the intersection of gradient routing, RL fine-tuning, and loss landscape geometry -- a question explicitly identified as unresolved by the gradient routing authors themselves. Its biggest strength is the careful literature triangulation: three independent research lines (gradient routing robustness, RL sparsity, loss basin theory) converge to make the hypothesis plausible and the experiment informative regardless of outcome. Its biggest weakness is that the "loss basin hypothesis" framing promises a mechanistic explanation (basin geometry causes persistence) while the experimental design mostly measures a symptom (persistence happens or it does not), with the only tool that could bridge that gap -- Hessian/sharpness measurement -- relegated to optional status.

## What a Senior Researcher Would Do Differently

**1. Define the capability split first, not last.** The entire experimental pipeline depends on routing a specific capability into a designated subnetwork, yet the plan never specifies what this capability is. An experienced researcher would recognise this as the single most consequential design decision and pin it down before writing a line of code. Concretely: use a task with an established behavioral evaluation at GPT-2 scale -- toxicity generation is the obvious choice because (a) Cloud et al. use a related capability (hazardous knowledge) in their original experiments, (b) toxicity classifiers provide cheap, reliable automated evaluation, (c) it maps directly to the safety motivation (route toxic capabilities to a designated subnetwork, then test if they stay localised after RLHF). Alternatively, use a simpler synthetic task (e.g., route knowledge of a specific factual domain using the approach from Ghosal et al.) where localisation is easier to verify. But make this choice explicitly and justify it in the experiment design document.

**2. Use mean ablation, not zero ablation.** The plan relies on zero ablation (zeroing out subnetwork weights) as the primary structural separation metric. In transformers with residual streams, zero ablation causes distributional shift in downstream layers -- you are not measuring whether the capability is localised, you are measuring whether the residual stream can absorb a catastrophic input perturbation. An experienced researcher would use mean ablation (replace activations with their dataset mean) or resample ablation (replace with activations from a different input) as the primary metric, with zero ablation as a secondary check. This is standard practice in the mechanistic interpretability community and directly addresses Assumption 7 from the assumption analysis.

**3. Elevate the mask removal control to a first-class experiment.** The assumption analysis correctly identifies that abrupt mask removal could cause gradient shock that confounds all subsequent measurements. A senior researcher would not treat this as a side note -- they would make the "equilibration control" one of the five experiments. Specifically: after mask removal, run 200 steps of unmasked supervised training on the same data, then measure structural separation. If separation is already degraded, every subsequent RL persistence measurement is measuring the wrong thing. This experiment costs almost nothing in compute and provides critical interpretive protection.

**4. Match update magnitude, not training steps, across conditions.** The plan compares routed vs. non-routed models after "identical DPO fine-tuning (same data, hyperparameters, steps)." But the relevant comparison is at matched optimisation pressure, not matched step count. RL on a gradient-routed model might produce different per-step parameter deltas than RL on a non-routed model (different curvature leads to different effective learning rates). A senior researcher would normalise by total parameter update magnitude (L2 norm of weight delta) and report persistence as a function of cumulative update magnitude, not step count. This is the standard approach in the continual learning literature for comparing forgetting across conditions.

**5. Use Fisher Information or EWC-style per-parameter importance rather than raw Jaccard overlap.** The plan's "core novel measurement" -- Jaccard overlap between RL's top-k changed parameters and the routing mask -- treats all parameter changes as equally important. But a small change to a high-curvature (high Fisher information) parameter matters more than a large change to a low-curvature parameter. Computing the Fisher Information Matrix diagonal for the routed model and weighting the overlap by Fisher importance would produce a much more meaningful metric. This is computationally cheap (one extra gradient pass) and directly connects the overlap measurement to the loss basin hypothesis: high-Fisher parameters are the ones where the basin walls are steep.

## What We're Avoiding Looking At

**The uncomfortable truth about DPO.** If PPO does not fit in VRAM (P=0.35), the entire paper runs on DPO only. Raina et al. (2025) have already shown that DPO is rank-one steering in upper layers. If the paper then shows that "DPO preserves gradient routing structure," the most parsimonious explanation is not "the loss basin is deep" but "DPO does not modify deep structure in any model, routed or not." The non-routed baseline partially controls for this, but the plan does not grapple with the possibility that a DPO-only result tells us nothing about the loss basin and everything about DPO being shallow. If the paper's DPO results match Raina et al.'s predictions exactly, a reviewer will (correctly) ask: "What did we learn that we did not already know from D-STEER?" The plan needs a specific answer to this question in advance.

**The capability split problem is not a detail, it is the experiment.** The plan discusses gradient routing as if the method automatically produces clean structural separation when applied to any model and any capability. In reality, Cloud et al.'s results use carefully designed tasks where routing is natural. Applying gradient routing to GPT-2 with an ad-hoc capability split could produce weak, noisy, or artifactual separation that looks like localisation under ablation but does not represent the kind of crisp subnetwork structure that would exhibit basin dynamics. If the capability split is poorly chosen, the experiment is testing a degenerate case and the results (positive or negative) do not generalise. This is the most important unaddressed design decision in the entire plan.

**The 1% overall success probability is being hand-waved.** The decomposition honestly computes P_project at 1% (full scope) and 7% (minimum viable). These are remarkably low numbers. The plan's response is to cite graceful degradation paths, which is appropriate engineering, but the underlying message is that this project has a 93% chance of not producing even a minimum viable result. An experienced researcher would either (a) reduce scope further to push the minimum viable probability above 20%, or (b) acknowledge that this is a high-risk exploratory investigation and set expectations accordingly. The current plan occupies an awkward middle ground -- scoped ambitiously enough to have a low success probability, but not ambitious enough (given the RTX 3090 constraint) to produce a strong conference paper if everything works.

## Simpler Alternatives

**The simplest version of this experiment that would be genuinely informative:**

1. Take GPT-2 124M. Apply gradient routing on a toxicity-generation task for N steps. Save checkpoint.
2. Measure localisation via mean ablation. (Must pass: >70% capability retention with reverse ablation.)
3. Remove masks. Run 200 steps of unmasked supervised training. Re-measure localisation. (Equilibration control.)
4. Run DPO for 500, 1000, 2000, 4000 steps on a standard preference dataset. Measure localisation at each checkpoint.
5. Repeat steps 1-4 with a non-routed model (same training data, no masks).
6. Plot localisation score vs. DPO steps for both conditions.

This is three experiments (routed + DPO, non-routed + DPO, equilibration control), uses a single RL algorithm (DPO), a single structural metric (ablation-based localisation), and produces a clear curve showing persistence dynamics. It tests the core hypothesis directly. No Hessian, no Jaccard overlap, no PPO, no mode connectivity. If the curves diverge, the loss basin hypothesis has empirical support. If they converge, it does not.

Everything else in the current plan -- PPO, Hessian eigenvalues, subnetwork overlap, mode connectivity, multiple routing strengths -- is valuable but secondary. The simpler version should be the minimum viable scope, with additional measurements added only if the basic result is clean and time permits.

This simpler design also raises the minimum viable success probability. It requires only Components 2, 3, 4, and 6, and drops the PPO VRAM risk and Hessian feasibility risk entirely. Estimated P_minimum for this simpler design: 0.40 * 0.55 * 0.70 * 0.50 = 0.077, or about 8% -- modestly higher and achievable faster.

## Can We Skip to the Conclusion?

**Partially, yes.** Given the existing evidence, the most likely outcome is: DPO preserves gradient routing structure substantially (because DPO is shallow and RL is sparse), PPO erodes it more but does not destroy it completely (because RL sparsity limits the damage), and both show more persistence than a non-routed control (because routing creates real structural separation that generic optimisation avoids). This prediction follows directly from combining Raina et al. (DPO is shallow), Mukherjee et al. (RL is sparse), and Shilov et al. (routing is robust to 7x more supervised FT).

**What would genuinely surprise us:**
- Gradient routing structure collapses immediately and completely under DPO (would contradict both Raina et al. and Shilov et al.).
- RL's sparse update subnetwork concentrates heavily INSIDE the routed subnetwork (would suggest routing creates an "attractor" for RL updates, the opposite of the basin hypothesis).
- Persistence is HIGHER for the non-routed control than the routed model (would suggest routing creates fragile, not robust, structure).
- Structure persists after RL but the loss landscape measurements show NO difference in basin geometry between routed and non-routed models (would suggest persistence is explained by something other than basin effects).

The experiment is still worth running because: (1) the quantitative characterisation (how many steps, how much degradation, which layers first) is genuinely unknown and practically important, (2) the subnetwork overlap measurement has never been computed and could reveal surprising structure in how RL interacts with pre-existing routing, and (3) a negative result (rapid collapse) would be more informative than the positive result everyone expects. The key is to frame the paper around the quantitative characterisation and degradation dynamics, not the binary yes/no question.

## Assumption Review

The assumption analysis is thorough and well-structured. From a senior researcher's perspective, the most serious flagged assumptions are:

**Assumption 5 (mask removal operationalization) -- Agree, this is the most dangerous.** This is the kind of confound that can invalidate an entire paper. If mask removal itself causes structural degradation, every subsequent measurement is confounded. The assumption analysis's recommendation (equilibration control) is exactly right and must be implemented. I would go further: the equilibration control should be run FIRST, before any RL experiments. If separation degrades significantly just from mask removal, the research question needs to be reframed from "does structure survive RL?" to "does structure survive mask removal?" which is a different (and arguably more fundamental) question.

**Assumption 1 (RL vs. supervised distinction) -- Agree, this is serious but manageable.** The assumption analysis correctly identifies that if RL and supervised FT produce the same structural effects at matched update magnitudes, the novelty claim over Shilov et al. is fragile. The recommended control (matched-magnitude supervised FT alongside DPO) is the right response. However, even if the effects are similar, the paper can be reframed as "characterising how optimisation pressure magnitude (not algorithm choice) affects gradient routing persistence" -- still a valid contribution, just with different framing.

**Assumption 4 (GPT-2 validity) -- Agree, but I think the analysis understates the problem.** The issue is not just that GPT-2 might not exhibit the same basin dynamics as larger models -- it is that nobody has defined what capability to route. Without a specific, justified capability split, the experiment cannot be evaluated. This is not a risk to manage; it is a prerequisite to define.

**Assumption 3 (parameter overlap as proxy) -- Agree, but the mitigation is clear.** Pre-register ablation as the primary metric. Treat overlap as exploratory. The assumption analysis already recommends this. I endorse the recommendation and add: use Fisher-weighted overlap rather than raw Jaccard if computing overlap at all.

**One additional assumption the analysis missed:**

**Assumption 15 (implicit): The routing mask topology remains the correct unit of analysis after mask removal.** During gradient routing, the mask defines the subnetwork boundary. After mask removal, the model is free to reorganise its internal structure -- capabilities might migrate, spread, or restructure in ways that make the original mask boundary irrelevant. The plan measures persistence relative to the original mask, but if the model reorganises during unmasked training (even before RL), the original mask is no longer the right reference. This is related to Assumption 5 but conceptually distinct: even if structural separation persists, it might persist in a reorganised form that the original mask does not capture. Activation-based metrics (CKA, probing) would detect this; parameter-level metrics (Jaccard overlap with original mask) would miss it.

## Key Recommendations

1. **Define the capability split before any experiments.** Choose toxicity generation or a synthetic factual domain. Justify the choice explicitly. Run a quick pilot (100 routing steps) to verify that the chosen capability can be meaningfully localised in GPT-2 124M. This is not an implementation detail -- it is the most consequential design decision in the project.

2. **Run the equilibration control as the first experiment after achieving gradient routing.** Remove masks, run 200 steps of unmasked supervised training, re-measure localisation. If separation degrades significantly (>30% drop in localisation score), stop and reframe the research question before investing in RL experiments. This costs almost nothing and protects against the most dangerous confound.

3. **Simplify the minimum viable scope to three experiments: routed + DPO, non-routed + DPO, and equilibration control.** Use mean ablation (not zero ablation) as the primary localisation metric. Plot localisation vs. DPO training steps. This produces a clean, interpretable result. Add PPO, Hessian, overlap measurements, and additional baselines only if the basic pipeline works and time permits.

## Verdict

MINOR_REVISIONS

The research question is genuinely novel, the literature review is thorough, the decomposition is honest about risks, and the assumption analysis is strong. The core plan is sound. The revisions needed are important but not structural: (1) define the capability split, (2) add the equilibration control, (3) switch from zero to mean ablation, and (4) simplify the minimum viable scope. These changes make the experiment more interpretable and raise the success probability without changing the fundamental research direction. None of them require rethinking the approach -- they sharpen a plan that is already pointed in the right direction.
