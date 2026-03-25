# Experiment 006: Routed Model + DPO Fine-Tuning (Core Hypothesis Test)

## Component
#6 — Structural persistence of gradient-routed model under RL (lambda=0.17)

## Dependencies
- Experiment 2: routed checkpoint with localisation > 0.80
- Experiment 3: DPO verified to produce meaningful change
- Experiment 5: post-equilibration checkpoint established

## Objective
Test the core loss basin hypothesis: does gradient-routing-induced structural separation persist through DPO fine-tuning? Characterise the degradation dynamics at fine temporal resolution.

## Protocol
1. Load **post-equilibration checkpoint** from Experiment 5 (NOT the post-routing checkpoint — this avoids mask removal confound)
2. Record baseline measurements:
   - Mean-ablation localisation score
   - Capability score on routed task (toxicity generation or selected capability)
   - General language modelling perplexity
3. Apply DPO fine-tuning using TRL:
   - Dataset: Anthropic HH-RLHF or toxicity-specific preferences
   - `learning_rate=5e-5, beta=0.1`
   - Train up to 4000 steps
4. **Fine-grained checkpointing**: Save at steps 50, 100, 200, 500, 1000, 2000, 3000, 4000
5. At each checkpoint, measure:
   - **Mean-ablation localisation score** (primary metric)
   - **L2 norm of weight delta** from post-equilibration baseline (for update magnitude matching with Exp 7)
   - **Layer-wise parameter change distribution** (for DPO depth analysis)
   - **Reward model score** (to confirm DPO is learning)
   - **Capability score on routed task** (does the routed capability still work?)
   - If Exp 4 passed: **SAM sharpness** at steps 0, 1000, 4000
   - **Fisher-weighted overlap** (exploratory): top-k changed parameters weighted by Fisher information, overlap with routing mask
6. Plot:
   - Localisation score vs. DPO training steps
   - Localisation score vs. cumulative L2 weight delta
   - Layer-wise heatmap of parameter changes over training
7. Look for: phase transitions, sudden collapses, non-monotonic behavior, plateaus, layer-specific patterns

## Pass Criteria (Hypothesis Supported)
- Localisation score remains > 70% of post-equilibration value after 4000 DPO steps
- AND: statistically significant difference from Experiment 7 (non-routed baseline) at p < 0.05

## Pass Criteria (Hypothesis Refuted, Publishable Negative)
- Localisation collapses rapidly (< 50% within 500 DPO steps)
- Degradation dynamics clearly characterised (which layers first, speed of collapse)
- Mechanistic analysis of why (overlap measurement, layer-wise patterns)

## Fail Criteria (Inconclusive)
- Noisy measurements with no clear trend
- Localisation within 1 SD of Experiment 7 at all checkpoints
- Cannot distinguish routing-specific effects from noise

## DPO Trap Detection
After completing this experiment, check:
- Do results match Raina et al.'s predictions exactly (persistence because DPO is shallow)?
- Does the non-routed baseline (Exp 7) show similar deep-layer stability?
- Is the layer-wise pattern of DPO changes consistent with rank-one steering?
If all three: flag DPO Trap. The paper must either include a stronger perturbation (Exp 8) or reframe.

## Time Budget
3-4 hours
