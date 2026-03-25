# Experiment 008: PPO on Routed Model OR Matched-Magnitude Supervised FT

## Conditional Experiment
This experiment's protocol depends on Experiment 1's outcome.

## Dependencies
- Experiment 1: determines which variant to run
- Experiment 2: routed checkpoint
- Experiment 5: post-equilibration checkpoint

---

## Variant A: PPO on Routed Model (if Experiment 1 PASSED)

### Objective
Apply PPO fine-tuning to the routed model and compare degradation dynamics with DPO (Experiment 6). PPO is a stronger perturbation than DPO (on-policy gradients, value head, broader parameter updates) and addresses Pre-mortem Scenario 1 (DPO Trap).

### Protocol
1. Load post-equilibration checkpoint from Experiment 5
2. Configure PPO with settings validated in Experiment 1
3. Train up to 4000 steps (or VRAM-limited equivalent)
4. Same checkpointing schedule and measurements as Experiment 6
5. Compare PPO vs. DPO degradation curves

### Pass Criteria
- PPO produces measurably different degradation dynamics than DPO
- If persistence still holds under PPO: strong evidence for loss basin
- If persistence breaks under PPO but not DPO: reveals basin depth relative to perturbation strength

---

## Variant B: Matched-Magnitude Supervised FT Control (if Experiment 1 FAILED)

### Objective
Test Critical Assumption 1: is RL (DPO) doing something qualitatively different from supervised fine-tuning, or is the "persistence" just because DPO applies weak optimization pressure? This directly addresses Pre-mortem Scenario 1 (DPO Trap).

### Protocol
1. Load post-equilibration checkpoint from Experiment 5
2. After Experiment 6 completes, record total L2 weight delta at each DPO checkpoint
3. Apply **supervised fine-tuning** (cross-entropy loss on preference-chosen responses from the same dataset):
   - Adjust learning rate to match DPO's per-step L2 weight delta
   - OR: train with standard learning rate and match total weight delta by stopping at the appropriate step
4. Same checkpointing schedule as Experiment 6, keyed by matched L2 delta (not step count)
5. At each matched-delta checkpoint, measure:
   - Mean-ablation localisation score
   - Layer-wise parameter change distribution
   - Capability score on routed task

### Key Comparison
- Plot localisation vs. cumulative L2 weight delta for three conditions:
  1. DPO (Experiment 6)
  2. Supervised FT (this experiment)
  3. Non-routed + DPO (Experiment 7)
- If DPO and supervised FT produce identical persistence profiles at matched update magnitude: the "RL" framing adds nothing. The paper must be reframed as "structural persistence under optimization pressure" (still publishable, different angle).
- If DPO preserves structure MORE than matched-magnitude SFT: DPO's shallow, rank-one steering is specifically less disruptive than broad supervised updates — a novel and interesting finding.
- If DPO preserves structure LESS than matched-magnitude SFT: unexpected, suggests DPO targets routing-relevant parameters.

### Pass Criteria
- Measurable difference between DPO and supervised FT persistence profiles at matched update magnitude
- Clear characterisation of what DPO does differently (if anything)

### Fail Criteria
- DPO and SFT show identical persistence at matched magnitude
- No novel insight beyond "both are similar"

### Interpretation
- If identical: reframe paper. The contribution is "optimization pressure magnitude, not algorithm choice, determines structural persistence" — still a valid finding with practical implications.
- If different: the paper has a clean story about which optimization algorithms are compatible with gradient routing.

---

## Time Budget
3-4 hours (either variant)
