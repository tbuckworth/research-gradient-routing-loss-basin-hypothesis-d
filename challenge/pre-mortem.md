# Pre-Mortem Analysis

## Setting

It is six months from now. The research on "Gradient routing loss basin hypothesis: does early structural separation persist through RL?" has been completed. It failed. The paper was not published and the results were inconclusive or negative.

## Failure Scenarios (ranked by priority)

### 1. The DPO Trap: Positive Results That Prove Nothing New [Likelihood: High | Severity: High]

**The story**: PPO did not fit within 24GB VRAM on the RTX 3090, as the decomposition's P=0.35 predicted. The project fell back to DPO as the sole RL algorithm. DPO fine-tuning was applied to the gradient-routed GPT-2 124M model, and the results looked promising: structural separation persisted through thousands of DPO steps. The localisation score dropped only 8% after 4000 DPO steps, while the non-routed baseline showed a 25% drop. The researcher drafted a paper claiming empirical support for the loss basin hypothesis.

The first reviewer dismantled the paper in a single paragraph. Raina et al. (2025) had already demonstrated that DPO operates as rank-one steering concentrated in upper layers -- it does not restructure deep representations in any model, routed or not. The persistence of gradient routing structure under DPO was not evidence of a "loss basin" but simply evidence that DPO is too shallow to disrupt anything deep. The reviewer pointed out that the non-routed baseline also showed minimal deep-layer structural change under DPO (which was true, buried in the appendix), and that the observed "routing-specific" persistence was an artifact of the localisation metric being sensitive to the specific layers where DPO concentrates its updates. The paper was rejected as "a replication of D-STEER (Raina et al.) applied to a gradient-routed model, with no additional insight."

The researcher did not see this coming because the positive results were genuinely positive -- the measurements showed what the hypothesis predicted. But the measurements were not discriminative enough to distinguish "the loss basin resists RL pressure" from "DPO does not apply enough pressure to test any basin." The failure became inevitable when PPO was dropped and no compensating experimental condition was added to establish that DPO actually challenged the routing structure. The matched-magnitude supervised fine-tuning control (recommended by the assumption analysis) was never implemented, so there was no way to show that DPO behaved differently from supervised FT on the routed model.

**Root cause**: The experiment could not distinguish between "the loss basin is deep" and "the perturbation is shallow." Without a perturbation strong enough to plausibly disrupt routing structure, positive results are uninformative.

**Early warning signs**:
- **DPO weight deltas concentrate in upper layers (week 1-2)**: If the layer-wise distribution of DPO parameter changes shows >70% of updates in the top 3 layers, DPO is not testing deep routing structure at all.
- **Non-routed baseline also shows minimal deep-layer change under DPO (week 2-3)**: If the non-routed model's deep layers are similarly unaffected by DPO, the result is about DPO, not about routing.
- **Localisation score barely changes even without routing (week 2-3)**: If a randomly-initialised "localisation" metric applied to the non-routed model shows similar persistence, the metric is measuring DPO's shallowness, not routing's robustness.

**Mitigation**:
- Before starting RL experiments, run DPO on a non-routed model and measure deep-layer structural change. If DPO barely touches deep layers in any model, it cannot test the loss basin hypothesis for deep-layer routing.
- Include a matched-magnitude supervised fine-tuning condition (as recommended by assumption analysis, Critical Assumption 1). If DPO and supervised FT produce identical persistence, the "RL" framing adds nothing.
- If PPO fails, invest the saved time in a stronger perturbation: full supervised fine-tuning on a task that conflicts with the routed capability, with enough steps to match the update magnitude that PPO would have produced. This tests the basin more aggressively than DPO.
- Prepare the "DPO is shallow" counter-argument in advance. The paper must show DPO's effect on the routed model exceeds what D-STEER predicts, or it must reframe the contribution entirely.

**Kill criterion**: If DPO weight deltas on the routed model show >80% of parameter change concentrated in the top 3 layers (matching Raina et al.'s prediction for non-routed models), and the non-routed baseline shows a similar pattern, stop the DPO-only approach. Either find a way to run PPO (LoRA-based, accepting the confound), or pivot to supervised fine-tuning as the perturbation and reframe the paper as "structural persistence under optimisation pressure" rather than "persistence under RL."

**Related findings**: This scenario directly instantiates Critical Assumption 1 from the assumption analysis ("RL fine-tuning applies qualitatively different optimization pressure than supervised fine-tuning") and confirms the steelman review's central warning: "The uncomfortable truth about DPO... the most parsimonious explanation is not 'the loss basin is deep' but 'DPO does not modify deep structure in any model, routed or not.'" The steelman review explicitly asked: "What did we learn that we did not already know from D-STEER?" This scenario is what happens when that question has no good answer.

---

### 2. The Capability Split Quagmire: Routing Produces Weak, Noisy Separation That Makes Everything Downstream Inconclusive [Likelihood: High | Severity: High]

**The story**: The researcher cloned Cloud et al.'s gradient routing codebase and adapted it to GPT-2 124M. The integration took longer than expected (3 days instead of 4 hours) because the codebase was designed for custom small transformers and required significant modification for HuggingFace models. The researcher chose toxicity generation as the capability to route, following the steelman review's suggestion.

The routing training ran for 2000 steps. The ablation test showed a localisation score of 0.62 -- above the 0.50 fail criterion but well below the 0.80 pass criterion from Component 3. The researcher was in an uncomfortable middle ground: the routing "sort of worked" but the separation was fuzzy. Ablating the designated subnetwork reduced toxic generation by 45%, and ablating the non-designated region reduced it by 30%. The capability was partially localised but far from the "near-perfect localisation" Cloud et al. report in their smaller architectures.

The researcher pressed ahead, reasoning that partial localisation was enough to test persistence. But every downstream measurement was noisy and inconclusive. The localisation score after DPO was 0.55, down from 0.62 -- a drop, but within the noise margin of the measurement itself. The subnetwork overlap metric showed no significant difference from random baselines. The non-routed control showed a localisation score of 0.48 that fluctuated between 0.42 and 0.54 across random seeds. No comparison between conditions reached statistical significance. After three months of experiments and analysis, the researcher had a collection of noisy, inconclusive measurements that supported no clear conclusion. The paper was never submitted because the results could not support any definitive claim -- neither "the basin holds" nor "the basin collapses."

The failure trace leads back to the first week, when the capability split was chosen without a pilot study. Toxicity generation in GPT-2 124M turned out to be too distributed across the model to be cleanly routed into a subnetwork with a simple binary mask. Cloud et al.'s clean results used simpler tasks (factual recall, hazardous knowledge classification) on architectures without the deep residual connections of GPT-2. The researcher assumed that the method would transfer to any capability on any architecture, but gradient routing's effectiveness depends critically on the match between capability, architecture, and mask topology.

**Root cause**: The experiment's measurement sensitivity was destroyed at the foundation by weak structural separation. All downstream measurements (persistence, overlap, degradation dynamics) require a strong initial signal to detect changes. A localisation score of 0.62 with high variance leaves insufficient headroom to detect degradation.

**Early warning signs**:
- **Localisation score below 0.75 after initial routing (week 1)**: The threshold in the decomposition is 0.80, but even 0.75 should trigger concern. Anything below 0.80 means the signal-to-noise ratio for persistence measurements will be poor.
- **Reverse ablation (keeping only routed subnetwork) shows degraded general capabilities (week 1)**: If ablating non-routed parameters causes broad capability loss, the routing mask is too aggressive or poorly targeted -- the capability is leaking through shared components.
- **Cloud et al.'s codebase requires >1 day of adaptation (week 1)**: Longer adaptation suggests the method is more architecture-specific than expected, meaning results at GPT-2 scale may not match their published findings.

**Mitigation**:
- Define and pilot-test the capability split before committing to the full experiment, as the steelman review emphatically recommends. Run 100-step routing pilots with 3 different capability choices (toxicity, factual domain, sentiment) and 3 mask topologies (MLP-only, attention-only, mixed) to find the combination that produces the cleanest separation.
- Set a hard localisation threshold: if the ablation-based localisation score does not reach 0.80 with any capability/topology combination within the pilot budget, consider switching to a simpler architecture (2-layer transformer, MLP) where routing demonstrably works, accepting the weaker external validity.
- Use mean ablation rather than zero ablation (as the steelman review recommends) to avoid distributional shift artifacts that inflate noise.
- Pre-compute the statistical power of the persistence comparison: given the variance of the localisation metric at a given separation level, how many RL steps / random seeds are needed to detect a 10% degradation at p < 0.05? If the required sample size exceeds the compute budget, the experiment design is infeasible regardless of downstream execution.

**Kill criterion**: If, after testing 3 capability splits and 3 mask topologies (9 pilot conditions, each ~100 routing steps), no combination achieves a localisation score above 0.75 via mean ablation on GPT-2 124M, pivot to a simpler architecture. If no architecture produces clean separation within 1 week, the gradient routing + GPT-2 testbed is not viable for this experiment.

**Related findings**: This scenario instantiates Critical Assumption 4 from the assumption analysis ("GPT-2 124M with an ad-hoc capability split is a valid testbed") and directly confirms the steelman review's most emphatic warning: "The capability split problem is not a detail, it is the experiment." It also connects to Moderate Assumption 8 (single routing configuration may be insufficient) -- the failure here is not just about one bad configuration but about the systematic difficulty of making gradient routing work well on GPT-2.

---

### 3. The Mask Removal Confound: Structural Degradation Happens Before RL Even Starts [Likelihood: Medium | Severity: High]

**The story**: Gradient routing worked beautifully. The researcher found a toxicity-generation task that produced a clean localisation score of 0.88 on GPT-2 124M. The codebase integration was smooth. The researcher was optimistic and moved directly to the RL phase: removed the gradient mask and began DPO fine-tuning.

After 2000 DPO steps, the localisation score had dropped to 0.61. The researcher was excited -- this was a clear degradation trajectory, and the non-routed baseline showed less degradation (from 0.50 to 0.44). It looked like routing structure was actively being eroded by RL. The paper was drafted with a "gradual collapse under RL pressure" narrative, complete with degradation curves.

Then, during the revision process, a collaborator suggested running the equilibration control that the assumption analysis had recommended. The researcher added it as an afterthought: after mask removal, they ran 200 steps of unmasked supervised training on the original routing data (no RL, no preference data) and measured localisation. The score had already dropped to 0.67 -- most of the degradation attributed to RL had actually occurred during or immediately after mask removal, before any RL optimisation. The "RL degrades routing structure" story was largely an artifact of mask removal itself.

The diagnosis was devastating. During gradient routing, the mask prevented gradients from flowing into the designated subnetwork for non-routed capabilities. This created a discontinuity: the masked parameters had never been updated to be consistent with the model's current representation in the unmasked parameters. When the mask was removed, the first few gradient steps "corrected" this inconsistency by updating the masked parameters to match the rest of the model, partially undoing the structural separation. This was not RL eroding a loss basin -- it was the model re-equilibrating from an artificially maintained configuration. The RL phase added some additional degradation on top of this equilibration, but the signal was small and noisy compared to the mask removal effect.

The paper could not be salvaged. The "RL degrades routing" claim was wrong -- "mask removal degrades routing" was the actual finding, and it was not the research question. Reframing as "mask removal dynamics" would have been a different (and potentially interesting) paper, but the experiments were not designed for that question and the baselines were wrong.

**Root cause**: Mask removal is not a clean transition. It introduces an immediate gradient shock that is confounded with any subsequent optimisation effect. The experimental design implicitly assumed mask removal was a neutral operation, but it is an intervention that changes the model's structural configuration independently of RL.

**Early warning signs**:
- **Large parameter changes in the first 10-50 unmasked training steps, even on the original routing data (week 2-3)**: If the model's parameters change substantially immediately after mask removal, the post-removal model is already different from the post-routing model, and subsequent measurements are confounded.
- **Localisation score drops within the first 50 unmasked steps before RL begins (week 2-3)**: If measured, this would directly reveal the confound. The problem is that the plan as designed does not measure this.
- **Gradient norms spike at the moment of mask removal (week 2)**: Unusually large gradients in previously-masked parameters indicate that the model is in a non-equilibrium state that mask removal exposes.

**Mitigation**:
- Run the equilibration control FIRST, as the steelman review and assumption analysis both recommend. This is the single most important experiment to run before committing to the full RL pipeline. After mask removal, run 200 steps of unmasked supervised training on the routing data and measure localisation score at each checkpoint. If degradation exceeds 10% of the initial localisation score during equilibration, the mask removal effect dominates and the experiment must be redesigned.
- If equilibration degradation is significant, consider gradual mask removal: linearly interpolate the mask from 0 (fully masked) to 1 (fully unmasked) over 500 training steps. This allows the model to adapt smoothly rather than experiencing a gradient shock.
- Alternatively, reframe the experiment: instead of "does structure persist after mask removal + RL," ask "does the equilibrated post-removal structure persist under RL?" This adds one step but removes the confound.
- Report all measurements relative to the post-equilibration checkpoint, not the post-routing checkpoint. This ensures that any observed RL effect is genuinely attributable to RL, not to mask removal.

**Kill criterion**: If the equilibration control shows >25% localisation score degradation within 200 unmasked supervised steps (e.g., from 0.85 to 0.63), mask removal is the dominant effect and the original research question ("does structure persist through RL?") cannot be cleanly answered. Pivot to studying mask removal dynamics themselves, or to testing persistence with gradual mask removal / with masks left partially active.

**Related findings**: This is the direct materialisation of Critical Assumption 5 from the assumption analysis ("mask removal is the correct operationalization of removing the routing constraint"), which the assumption analysis identifies as the single most dangerous assumption. The steelman review independently elevates this to the #2 recommendation ("Run the equilibration control as the first experiment after achieving gradient routing"). Both the assumption analysis and steelman review flag that no paper has studied what happens at the moment of mask removal -- this scenario demonstrates why that gap is dangerous.

---

### 4. The Incremental Result: Everything Works But Nobody Cares [Likelihood: Medium | Severity: Medium]

**The story**: Against the odds, the experiment worked well. Gradient routing on GPT-2 124M produced clean separation (localisation 0.84). DPO fine-tuning produced meaningful behavioral change. The equilibration control showed modest degradation (8%). The core finding was clear: structural separation persisted through 4000 DPO steps with only 15% localisation degradation, while the non-routed baseline showed 35% degradation. The loss basin appeared to be real and routing-specific.

The paper was submitted to NeurIPS 2026. Two of three reviewers scored it 5 (borderline). The unanimous concern: the result was unsurprising and incremental. Reviewer 1 wrote: "Given that Shilov et al. already demonstrate 7x robustness of SGTM against supervised fine-tuning, and Raina et al. show DPO is rank-one steering in upper layers, and Mukherjee et al. show RL modifies only 5-30% of parameters, the finding that gradient routing structure persists under DPO is not surprising. The paper empirically confirms what the existing literature strongly predicts." Reviewer 2 added: "The contribution would be stronger if it revealed an unexpected mechanism or provided a predictive theory. The loss basin hypothesis is invoked but not directly tested -- no Hessian measurements, no mode connectivity analysis, no basin geometry characterisation. The paper shows persistence happens but does not explain why beyond citing the literature."

The paper was resubmitted to the NeurIPS SoLaR workshop and accepted, but the full conference contribution was dead. The researcher had spent four months on a result that the community viewed as a "well-executed confirmation of the obvious."

The failure was predictable in hindsight. The steelman review had explicitly warned: "Given the existing evidence, the most likely outcome is: DPO preserves gradient routing structure substantially... This prediction follows directly from combining Raina et al., Mukherjee et al., and Shilov et al." The positive result was predicted by the prior literature. A positive result that confirms predictions is a replication, not a contribution, unless it adds quantitative precision, mechanistic insight, or unexpected nuance.

**Root cause**: The research question, as framed, was binary ("does structure persist?") and the most likely answer ("yes, at least partially") was already strongly predicted by existing work. The contribution required either an unexpected answer or significant depth beyond the yes/no question, and the experiment as executed provided neither.

**Early warning signs**:
- **The predicted outcome matches the observed outcome exactly (month 2-3)**: If preliminary results align perfectly with the prediction from combining Raina et al. + Mukherjee et al. + Shilov et al., the paper's news value is low.
- **The Hessian/sharpness measurement is dropped as infeasible (month 1)**: Without direct loss landscape evidence, the "loss basin hypothesis" cannot be tested -- only the symptom (persistence) can be measured. This removes the mechanistic depth that would distinguish the paper from a predictable confirmation.
- **The degradation dynamics show a smooth, monotonic curve with no surprising features (month 2-3)**: If persistence decays smoothly and predictably as a function of RL steps, there is no story beyond "gradual erosion, as expected."

**Mitigation**:
- Design the experiment to maximise the probability of a surprising finding. Specifically: measure degradation dynamics at fine temporal resolution (every 50 RL steps) to look for phase transitions, sudden collapses, or non-monotonic behavior. If the degradation curve has interesting features (a plateau followed by sudden collapse, or initial increase in localisation before decay), these are publishable findings that go beyond the binary question.
- Invest in the Hessian/sharpness measurement even if it is computationally expensive. The SAM sharpness metric (a single perturbation + re-evaluation) is much cheaper than full Hessian eigenvalues and provides direct evidence about basin geometry. If this measurement shows a difference between routed and non-routed models, it elevates the paper from "persistence happens" to "here is why persistence happens."
- Plan the paper around the quantitative characterisation, not the binary question, as the steelman review recommends. The most publishable version of a positive result is: "here is the precise relationship between routing strength, RL algorithm, RL training steps, and structural persistence, with a predictive model that allows practitioners to estimate how much RL their routed model can withstand."
- Seek the unexpected result. If initial DPO experiments confirm the prediction, pivot remaining experiments toward conditions where the prediction might fail: very long RL training (10000+ steps), adversarial reward signals that explicitly target the routed capability, or RL on tasks that directly require the routed capability (forcing RL to invade the routed subnetwork).

**Kill criterion**: If after completing the core experiment, the only finding is "DPO preserves structure moderately, non-routed model preserves less" with no surprising quantitative features, degradation dynamics, or mechanistic insight, do not submit to a main conference. Submit to a workshop and invest remaining time in designing a follow-up experiment that targets a more surprising question.

**Related findings**: The steelman review's "Can We Skip to the Conclusion?" section explicitly predicts this outcome and warns that "the key is to frame the paper around the quantitative characterisation and degradation dynamics, not the binary yes/no question." The assumption analysis's Moderate Assumption 8 (single routing strength) is also relevant: with only one routing configuration, there is no dose-response curve, and the paper is a single data point rather than a characterisation.

---

### 5. The Integration Doom Spiral: Codebase Incompatibilities Consume All Available Time [Likelihood: Medium | Severity: High]

**The story**: The researcher began with the first parallel batch: PPO VRAM test, gradient routing codebase integration, RL behavioral change test, and Hessian feasibility. PPO immediately failed (OOM at batch_size=1), confirming the P=0.35 estimate. The Hessian test worked but took 45 minutes per measurement, making it impractical for repeated use. These were expected setbacks with known fallbacks.

The gradient routing codebase, however, became a trap. Cloud et al.'s code was written for JAX, not PyTorch, and targeted a custom architecture with explicit routing layers. Adapting it to a PyTorch HuggingFace GPT-2 model was not a matter of changing imports -- the gradient masking mechanism relied on JAX's functional transformation API, which has no direct PyTorch equivalent. The researcher decided to reimplement from scratch using PyTorch backward hooks. The basic implementation took 2 days and appeared to work: parameter divergence in masked vs. unmasked regions was confirmed.

But then edge cases emerged. PyTorch's autograd engine interacts non-trivially with gradient masking when mixed precision (fp16) is enabled -- the hooks operated on fp32 master weights while gradients were accumulated in fp16, causing subtle numerical inconsistencies. LayerNorm parameters, which are shared across the entire model, could not be cleanly assigned to one subnetwork. The attention mechanism's key-query dot product created implicit gradient flow between masked and unmasked attention heads through shared position embeddings. Each issue took 1-3 days to diagnose and fix.

By the end of week 3, the researcher had a gradient routing implementation that produced some structural separation (localisation 0.71) but was not confident it was correct -- the separation was weaker than expected and could be partially artifactual. The debugging had consumed the entire first month. The RL fine-tuning phase had not begun. By month 2, with a shaky gradient routing implementation and only DPO as the RL algorithm, the researcher rushed through the remaining experiments without the equilibration control, without the matched-magnitude supervised baseline, and with only 2 of the 5 planned baselines. The results were presented in a paper that reviewers found methodologically incomplete.

**Root cause**: The project's critical path ran through a software engineering bottleneck (gradient routing implementation) that was underestimated in both difficulty and downstream impact. The 4-hour estimate for codebase integration (Component 2) was based on the assumption that Cloud et al.'s code was PyTorch-based and modularly adaptable. When this assumption failed, the reimplementation absorbed time budgeted for experimental design and execution.

**Early warning signs**:
- **Cloud et al.'s codebase is not in PyTorch (day 1)**: If the code is in JAX, TensorFlow, or a custom framework, the estimated integration time should be immediately tripled or quadrupled.
- **Gradient masking requires more than simple backward hooks (day 2-3)**: If mixed precision, LayerNorm, or attention head coupling introduce complications, the reimplementation is more complex than expected.
- **Localisation score after reimplemented routing is below 0.75 (week 1-2)**: If the reimplemented routing produces weaker separation than Cloud et al. report for comparable architectures, the implementation may be incorrect or incomplete.

**Mitigation**:
- Before cloning Cloud et al.'s repo, check the framework (JAX vs. PyTorch) and architecture assumptions. If it is not PyTorch + HuggingFace compatible, immediately budget 1 week for reimplementation, not 4 hours.
- Write the gradient routing reimplementation as an isolated module with comprehensive unit tests: verify that gradients are exactly zero in masked regions after each backward pass, that mixed precision does not corrupt the masking, that LayerNorm gradients are handled consistently, and that localisation on a trivial synthetic task (e.g., route "even numbers" vs. "odd numbers" in a tiny 2-layer transformer) works before scaling to GPT-2.
- Set a hard time limit: if gradient routing is not producing clean separation (localisation > 0.75) on GPT-2 124M within 10 days, abandon the GPT-2 testbed and use Cloud et al.'s original architecture and tasks directly. This sacrifices external validity but ensures the experiment can test the loss basin hypothesis on a testbed where routing demonstrably works.
- If reimplementation delays push the project behind schedule, protect the equilibration control and the non-routed baseline at all costs -- these are the two most important experiments and should not be cut for time.

**Kill criterion**: If gradient routing reimplementation is not producing localisation > 0.75 on GPT-2 124M within 10 working days, or if the total time spent on codebase integration exceeds 15 working days (3 calendar weeks), pivot to Cloud et al.'s original architecture. If their architecture also proves intractable, the project lacks the software infrastructure to proceed and should be shelved.

**Related findings**: The decomposition assigns P=0.40 to Component 2 (gradient routing codebase integration) and identifies it as the second-highest lambda component, confirming it as a key uncertainty. The assumption analysis's Background Assumption 12 (PyTorch backward hooks provide correct gradient masking) notes the risk of interactions with mixed precision and gradient accumulation. The steelman review's recommendation to "define the capability split first" is indirectly relevant: if the capability split were defined and pilot-tested early, integration problems would surface sooner.

---

## Cross-Cutting Themes

Three common threads run through these failure scenarios:

**1. The experiment's discriminative power is systematically weaker than assumed.** Scenarios 1, 2, and 4 all share the same deep problem: the experiment, as designed, cannot distinguish between the intended explanation (loss basin causes persistence) and simpler alternative explanations (DPO is shallow, separation was noisy, the result was predictable). The project's framing promises a mechanistic test of the "loss basin hypothesis," but the actual measurements are mostly symptomatic -- they detect persistence without explaining it. The Hessian/sharpness measurement is the only tool that could bridge this gap, and it is treated as optional.

**2. Under-specified design decisions propagate through the entire pipeline.** Scenarios 2 and 5 trace back to design decisions (capability split, implementation strategy) that were deferred rather than resolved. In a project where the overall P_success is 7% for minimum viable and each component's margin is thin, deferring consequential design choices is especially dangerous because there is no slack to absorb the consequences of a poor choice.

**3. The most likely outcome is the least publishable one.** Scenario 4 highlights that the positive result (DPO preserves structure) is strongly predicted by existing literature, while the more publishable outcomes (rapid collapse, surprising non-monotonic dynamics, quantitative basin characterisation) require either luck (the phenomenon behaves unexpectedly) or additional experimental investment (Hessian measurements, multiple routing strengths, adversarial RL). The project as currently scoped is optimised for efficiency, not for the likelihood of producing a surprising result.

## Summary Risk Profile

| Scenario | Likelihood | Severity | Priority | Mitigable? |
|----------|-----------|----------|----------|------------|
| 1. The DPO Trap | High | High | Critical | Partially -- requires either PPO or matched-magnitude supervised FT control |
| 2. The Capability Split Quagmire | High | High | Critical | Yes -- pilot testing before committing to full experiments |
| 3. The Mask Removal Confound | Medium | High | High | Yes -- equilibration control costs almost nothing |
| 4. The Incremental Result | Medium | Medium | Medium | Partially -- requires investing in Hessian measurements and designing for surprise |
| 5. The Integration Doom Spiral | Medium | High | High | Partially -- hard time limits and architecture fallbacks |

## Top Recommendations

1. **Run the equilibration control as experiment zero.** After achieving gradient routing with clean separation, remove the mask and run 200 steps of unmasked supervised training. Measure localisation at every checkpoint. If degradation exceeds 15%, redesign the mask removal procedure before touching RL. This costs 30 minutes of GPU time and protects against Scenario 3 (the most preventable failure mode).

2. **Pilot-test the capability split with 9 conditions (3 capabilities x 3 mask topologies) before committing to the full experiment.** Each pilot is 100 routing steps (~10 minutes of GPU time). Require a localisation score above 0.80 via mean ablation before proceeding. This protects against Scenario 2 and also surfaces integration issues early (Scenario 5).

3. **If PPO fails, do not simply proceed with DPO-only. Add a matched-magnitude supervised fine-tuning control.** Apply supervised fine-tuning (cross-entropy on preference-chosen responses) to the routed model with the same total L2 weight delta as DPO. If DPO and supervised FT produce identical persistence profiles, the paper must be reframed -- or the contribution is dead. This protects against Scenario 1 and costs one additional experiment.

## Residual Risk

After all mitigations, two categories of risk remain:

**Irreducible scientific risk (Scenario 4, partial).** Even with Hessian measurements, multiple routing strengths, and adversarial RL conditions, the result may be boringly confirmatory. The loss basin may hold exactly as predicted, with smooth degradation dynamics and no surprising features. This is an inherent risk of testing a well-motivated hypothesis -- the literature already provides strong theoretical grounds for the expected outcome. The mitigation (designing for surprise, fine-grained degradation tracking) reduces but does not eliminate this risk. If the community's prior is already "yes, structure probably persists," confirming that prior at GPT-2 scale on a single architecture may not clear the publishability bar for a main conference. A workshop paper or Alignment Forum post would still be a useful contribution, but the return on four months of work would be modest.

**Irreducible scale limitation.** All experiments are constrained to GPT-2 124M on a single RTX 3090. Even if results are clean and surprising, reviewers will question whether they generalise to the scales where gradient routing is safety-relevant (7B+ parameter models with complex capability structure). This limitation cannot be mitigated within the compute budget. The best response is honest framing: "first empirical characterisation at small scale, consistent with prior gradient routing work, with specific predictions for larger-scale experiments." This is acceptable for a workshop paper or initial contribution but may not satisfy main conference reviewers seeking practical impact.

**Net assessment**: The residual risk is substantial but acceptable for an exploratory investigation. The project has roughly a 50% chance of producing a clean workshop-quality contribution (if Scenarios 2, 3, and 5 are avoided through mitigations), a 15-20% chance of producing a main conference contribution (if the results are surprising or the quantitative characterisation is deep enough), and a 30-35% chance of producing no publishable output (if the capability split fails, the integration spiral consumes all time, or the results are simultaneously predictable and noisy). The mitigations recommended above shift probability mass from the third category to the first, but the ceiling on contribution quality is set by the compute constraint and the binary nature of the core research question.
