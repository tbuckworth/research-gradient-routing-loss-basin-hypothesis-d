# Approved Experiment Plan

**Approved**: Autonomous mode (auto-approved with challenge revisions incorporated)
**Date**: 2026-03-24
**Max experiments**: 5

## Design Decisions (from Challenge Phase)

The following revisions from the challenge phase are incorporated into this plan:

1. **Capability split**: Toxicity generation — cheap automated eval via toxicity classifiers, maps to Cloud et al.'s hazardous knowledge domain, directly safety-relevant.
2. **Equilibration control**: Experiment 2 tests mask removal artifacts before any RL.
3. **Primary metric**: Mean ablation (not zero ablation) to avoid residual stream distributional shift.
4. **Update magnitude matching**: Compare conditions at matched L2 norm of weight delta, not just matched step count.
5. **Simplified minimum viable scope**: 3 core experiments (routed+DPO, non-routed+DPO, equilibration control) + infrastructure tests.
6. **If computing overlap**: Use Fisher-weighted overlap rather than raw Jaccard.
7. **PPO fallback**: If PPO fails VRAM test, add matched-magnitude supervised FT control instead.

## Experiment Execution Order

Experiments are ordered by lambda (information rate) for fail-fast execution. Infrastructure tests run first in parallel; core experiments run sequentially after dependencies are met.

---

### Batch 1: Infrastructure Tests (parallel, ~2 hours)

#### Experiment 1: PPO VRAM Feasibility [lambda=1.05]
- **Component tested**: #1 — PPO fits in 24GB VRAM at GPT-2 124M
- **Lambda rationale**: Highest information rate. If PPO cannot fit, we lose the PPO vs. DPO comparison but gain clarity on the paper's scope within 1 hour.
- **Protocol**:
  1. `pip install trl transformers accelerate`
  2. Load GPT-2 124M with `AutoModelForCausalLMWithValueHead` in fp16
  3. Configure `PPOTrainer` with `batch_size=1, mini_batch_size=1, gradient_accumulation_steps=1`
  4. Run 1 PPO training step on dummy input
  5. Record `torch.cuda.max_memory_allocated()`
- **Pass**: Peak VRAM < 22GB, training step completes without OOM
- **Fail**: OOM or peak VRAM > 23GB at batch_size=1
- **If FAIL**: Drop PPO from the plan. Replace Experiment 5 with matched-magnitude supervised FT control (see Experiment 5 fallback). This addresses the "DPO Trap" risk from the pre-mortem.
- **If PASS**: PPO becomes Experiment 5
- **Pre-mortem risks**: Scenario 1 (DPO Trap) — PPO failure is the trigger for the DPO-only risk. Scenario 5 (Integration Doom Spiral) — PPO debugging could consume time.

#### Experiment 2: Gradient Routing Integration + Capability Split Pilot [lambda=0.46]
- **Component tested**: #2 — GR codebase integration + #3 — structural separation (pilot)
- **Lambda rationale**: Second-highest lambda. If GR cannot be made to work on GPT-2, the project cannot proceed. Combining with capability split pilot (challenge revision #1) surfaces integration issues and separation quality simultaneously.
- **Protocol**:
  1. Clone Cloud et al.'s gradient routing repository
  2. Identify gradient mask implementation (backward hooks or equivalent)
  3. Adapt to GPT-2 124M using PyTorch backward hooks if needed
  4. **Capability split pilot** (9 conditions, ~10 min each):
     - 3 capabilities: toxicity generation, factual domain (e.g., geography), sentiment
     - 3 mask topologies: MLP-only, attention-only, mixed (MLP + attention)
     - Run 100 routing steps per condition on WikiText-2 + toxic prompts
     - Measure mean-ablation localisation score for each condition
  5. Select the capability + topology combination with highest localisation score
  6. Run full routing training (500-2000 steps) with selected configuration
  7. Verify: mean-ablation localisation score > 0.80
- **Pass**: At least one capability/topology achieves localisation > 0.80 via mean ablation. Full routing produces clean separation.
- **Fail**: No combination achieves localisation > 0.75. Or: reimplementation takes > 10 days.
- **If FAIL**: Try simpler architecture (2-layer transformer). If that also fails, project cannot proceed — set status to failed.
- **Pre-mortem risks**: Scenario 2 (Capability Split Quagmire) — weak separation makes all downstream measurements noisy. Scenario 5 (Integration Doom Spiral) — codebase adaptation consumes all time.
- **Kill criterion**: If no combination > 0.75 after 9 pilot conditions, or if integration exceeds 10 working days.
- **Hard time limit**: 10 days for integration. Protect downstream experiment time.

#### Experiment 3: DPO Behavioral Change Verification [lambda=0.26]
- **Component tested**: #4 — RL fine-tuning produces meaningful behavioral change
- **Lambda rationale**: Must verify DPO actually modifies the model before interpreting persistence results.
- **Protocol**:
  1. Fine-tune GPT-2 124M with DPO using TRL on Anthropic HH-RLHF subset (1000 preference pairs)
  2. Train for 500 steps
  3. Measure: (a) reward model score improvement, (b) perplexity shift, (c) qualitative generation comparison
  4. Compute weight change magnitude: `||theta_after - theta_before||_2 / ||theta_before||_2`
  5. Record **layer-wise distribution of parameter changes** — critical for DPO Trap early warning
- **Pass**: Reward improvement > 0.1 nats or > 5% win rate improvement. Weight change magnitude > 0.01. Layer-wise analysis shows changes beyond just top 3 layers.
- **Fail**: No reward improvement. Weight change magnitude < 0.001. Generations indistinguishable.
- **If FAIL**: Try simpler reward signal (sentiment, length). Use synthetic preferences designed for GPT-2.
- **Pre-mortem risks**: Scenario 1 (DPO Trap) — if DPO changes concentrate > 70% in top 3 layers, this is an early warning sign. Scenario 4 (Incremental Result) — if DPO effect is minimal, persistence is trivially expected.
- **DPO Trap early warning check**: If > 70% of parameter changes are in top 3 layers AND non-routed model shows similar deep-layer stability, flag that DPO may be too shallow to test the loss basin hypothesis.

#### Experiment 4 (optional): Hessian/Sharpness Feasibility [lambda=0.34]
- **Component tested**: #8 — Loss landscape geometry measurement feasibility
- **Lambda rationale**: The only component that could directly test the "loss basin" mechanism (not just the symptom). Optional per decomposition, but steelman review recommends elevation.
- **Protocol**:
  1. Load GPT-2 124M with 100-sample validation batch
  2. Compute SAM sharpness (single perturbation + re-evaluation) — cheaper than full Hessian
  3. If SAM works: compute top-5 Hessian eigenvalues using Lanczos iteration (50 iterations)
  4. Record VRAM and wall-clock time
- **Pass**: SAM sharpness or top-5 eigenvalues computed in < 30 min and < 20GB VRAM
- **Fail**: OOM or > 2 hours per measurement
- **If FAIL**: Drop from paper. Rename hypothesis to "structural persistence hypothesis" rather than "loss basin hypothesis". Acknowledge as limitation.
- **Pre-mortem risks**: Scenario 4 (Incremental Result) — without Hessian, paper can only show persistence, not explain it mechanistically.

---

### Batch 2: Core Experiments (sequential, after Batch 1)

**Prerequisites**: Experiments 1-3 must pass (with fallbacks). Experiment 2 must produce a routed checkpoint with localisation > 0.80.

#### Experiment 5: Equilibration Control [FIRST CORE EXPERIMENT]
- **Component tested**: Challenge revision #2 — mask removal artifacts
- **Rationale**: The most important experiment to run before any RL. If mask removal itself degrades structure, all subsequent RL measurements are confounded. Costs ~30 minutes of GPU time and protects against Pre-mortem Scenario 3.
- **Protocol**:
  1. Start from the routed checkpoint (from Experiment 2)
  2. Remove gradient masks entirely
  3. Run 200 steps of unmasked supervised training on the **same routing data** (no RL, no preference data)
  4. Measure mean-ablation localisation score at checkpoints: steps 0 (mask removal), 10, 50, 100, 200
  5. Record gradient norms in previously-masked parameters at each checkpoint
  6. Record L2 norm of weight delta at each checkpoint
- **Pass**: Localisation score degrades < 15% from post-routing baseline (e.g., 0.85 -> > 0.72)
- **Marginal**: Degradation 15-25% — proceed but reframe: "does post-equilibration structure persist under RL?"
- **Fail**: Degradation > 25% — mask removal is the dominant effect. Redesign needed.
- **If FAIL**:
  - Try gradual mask removal (linearly interpolate mask from 0 to 1 over 500 steps)
  - If gradual also fails: reframe research question to "does structure survive mask removal?" (different but still publishable)
  - All subsequent RL measurements should use the post-equilibration checkpoint as baseline, not the post-routing checkpoint
- **Pre-mortem risks**: Scenario 3 (Mask Removal Confound) — this experiment directly tests for it.
- **Kill criterion**: If localisation drops > 25% and gradual mask removal also fails, pivot to studying mask removal dynamics.

#### Experiment 6: Routed Model + DPO Fine-Tuning [CORE HYPOTHESIS TEST]
- **Component tested**: #6 — structural persistence of gradient-routed model under RL
- **Rationale**: The primary experiment. Tests whether gradient routing creates a loss basin that resists DPO optimization pressure.
- **Protocol**:
  1. Start from the post-equilibration checkpoint (from Experiment 5) — this ensures any observed effect is genuinely from DPO, not mask removal
  2. Apply DPO fine-tuning using TRL on Anthropic HH-RLHF (or toxicity-specific preference data if available)
  3. Train for up to 4000 steps
  4. **Fine-grained checkpointing**: Save at steps 50, 100, 200, 500, 1000, 2000, 3000, 4000
  5. At each checkpoint, measure:
     - Mean-ablation localisation score (primary metric)
     - L2 norm of weight delta from post-equilibration baseline
     - Layer-wise distribution of parameter changes
     - Reward model score (to confirm DPO is working)
     - If Experiment 4 passed: SAM sharpness at steps 0, 1000, 4000
  6. Plot localisation score vs. DPO steps AND vs. cumulative L2 weight delta
  7. Look for non-monotonic behavior, phase transitions, sudden collapses, or plateaus
- **Pass (hypothesis supported)**: Localisation score remains > 70% of post-equilibration value after 4000 DPO steps, AND differs significantly from Experiment 7 (non-routed baseline)
- **Pass (hypothesis refuted, publishable negative)**: Localisation collapses rapidly (< 50% within 500 steps), clearly characterised with degradation dynamics
- **Fail (inconclusive)**: Noisy measurements, no clear trend, not distinguishable from Experiment 7
- **Pre-mortem risks**:
  - Scenario 1 (DPO Trap): If results match Raina et al.'s predictions exactly (persistence because DPO is shallow, not because basin is deep), check layer-wise analysis from Experiment 3
  - Scenario 4 (Incremental Result): If degradation is smooth and predictable, focus paper on quantitative characterisation and degradation dynamics

#### Experiment 7: Non-Routed Model + DPO Fine-Tuning [PRIMARY BASELINE]
- **Component tested**: #6 — counterfactual comparison (is persistence routing-specific?)
- **Rationale**: Without this baseline, any observed persistence could be a generic property of pretraining, not specific to gradient routing.
- **Protocol**:
  1. Train GPT-2 124M on the **same data** as the routed model but **without gradient masks** (same steps, same hyperparameters)
  2. Apply identical DPO fine-tuning (same data, hyperparameters)
  3. Match not just step count but cumulative L2 weight delta with Experiment 6 (challenge revision #5)
  4. Same checkpointing schedule and measurements as Experiment 6
  5. Define a "pseudo-routing mask" of same size as the real routing mask (random subnetwork) for metric comparison
- **Pass**: Statistically significant difference (p < 0.05, permutation test) between routed (Exp 6) and non-routed (Exp 7) on mean-ablation localisation score trajectory
- **Fail**: No significant difference — routing does not create meaningfully different persistence
- **Pre-mortem risks**: Scenario 4 (Incremental Result) — even if significant, the difference must be large enough to be interesting, not just statistically detectable.

#### Experiment 8 (conditional): PPO on Routed Model OR Matched-Magnitude Supervised FT
- **Depends on Experiment 1 outcome**

**If Experiment 1 PASSED (PPO fits in VRAM):**
- Apply PPO fine-tuning to the routed model (post-equilibration checkpoint)
- Same checkpointing and measurement protocol as Experiment 6
- Compare PPO vs. DPO degradation dynamics (PPO should be a stronger perturbation)
- This addresses Pre-mortem Scenario 1 (DPO Trap) by providing a stronger RL perturbation

**If Experiment 1 FAILED (PPO OOM):**
- **Matched-magnitude supervised FT control** (addresses Pre-mortem Scenario 1)
- Apply supervised fine-tuning (cross-entropy on preference-chosen responses) to the routed model
- Match total L2 weight delta to Experiment 6's DPO fine-tuning
- Same checkpointing and measurement protocol
- **Purpose**: If DPO and supervised FT produce identical persistence profiles, the result is about optimisation shallowness, not about loss basins. If they differ, DPO is doing something distinct from supervised FT.
- This directly tests Critical Assumption 1 from the assumption analysis

---

## Summary Table

| Exp | Name | Component | Lambda | Parallel? | Dependencies | Est. Time |
|-----|------|-----------|--------|-----------|--------------|-----------|
| 1 | PPO VRAM test | #1 | 1.05 | Batch 1 | None | 0.5h |
| 2 | GR integration + capability pilot | #2, #3 | 0.46 | Batch 1 | None | 4-8h |
| 3 | DPO behavioral change | #4 | 0.26 | Batch 1 | None | 1h |
| 4 | Hessian feasibility (optional) | #8 | 0.34 | Batch 1 | None | 0.5h |
| 5 | Equilibration control | Challenge #2 | — | Sequential | Exp 2 | 0.5h |
| 6 | Routed + DPO | #6 (core) | 0.17 | Sequential | Exp 2, 3, 5 | 3-4h |
| 7 | Non-routed + DPO | #6 (baseline) | 0.17 | Sequential | Exp 3 | 3-4h |
| 8 | PPO or matched-mag SFT | Conditional | — | Sequential | Exp 1, 2, 5 | 3-4h |

**Note**: Experiments 6 and 7 can run in parallel if GPU time permits (they use different model checkpoints). Experiment 8 can run in parallel with Experiment 7.

**Total estimated time**: 15-22 hours of GPU time (within 48h budget, Component #7).

## Fail-Fast Decision Points

1. **After Experiment 1**: If PPO fails, pivot to matched-magnitude SFT for Experiment 8. No delay.
2. **After Experiment 2**: If no capability/topology achieves localisation > 0.75 — consider simpler architecture or project termination.
3. **After Experiment 3**: If DPO changes concentrate > 70% in top 3 layers — flag DPO Trap warning for interpretation.
4. **After Experiment 5**: If equilibration degrades localisation > 25% — reframe research question or try gradual mask removal.
5. **After Experiment 6 vs 7**: If no significant difference — publish as negative result with mechanistic analysis.

## Metrics Summary

**Primary metric**: Mean-ablation localisation score (capability retention when non-designated subnetwork is ablated with mean activations)

**Secondary metrics**:
- L2 norm of weight delta (cumulative, for update magnitude matching)
- Layer-wise parameter change distribution (for DPO Trap detection)
- Reward model score trajectory (to confirm RL is working)
- SAM sharpness (if Experiment 4 passes)
- Fisher-weighted overlap between RL's top-k changed parameters and routing mask (exploratory)

**Reported as function of**: Both DPO training steps AND cumulative L2 weight delta (to enable update-magnitude-matched comparisons per challenge revision #5).

## Early Warning Checks (from Pre-Mortem)

| Warning Sign | When to Check | What It Means | Action |
|---|---|---|---|
| DPO weight deltas > 70% in top 3 layers | After Exp 3 | DPO is too shallow to test loss basin | Flag for interpretation; rely on Exp 8 (PPO/SFT) |
| Localisation < 0.75 after routing | After Exp 2 | Weak separation, noisy downstream | Try other capability/topology; consider simpler architecture |
| Gradient norm spike after mask removal | After Exp 5 | Mask removal shock | Try gradual mask removal |
| Localisation drop > 15% during equilibration | After Exp 5 | Mask removal confound | Use post-equilibration checkpoint as baseline |
| Routed and non-routed show identical deep-layer DPO stability | After Exp 6+7 | DPO Trap confirmed | Reframe paper around DPO shallowness finding |
| Results exactly match Raina et al. + Mukherjee et al. predictions | After Exp 6+7 | Incremental result | Focus on quantitative characterisation and degradation dynamics |
