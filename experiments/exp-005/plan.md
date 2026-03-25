# Experiment 005: Equilibration Control

## Rationale
**This is the most important experiment to run before any RL.** Both the assumption analysis (Assumption 5) and steelman review (#2 recommendation) identify mask removal artifacts as the most dangerous confound. If mask removal itself degrades structure, all subsequent RL measurements are confounded.

Pre-mortem Scenario 3 (Mask Removal Confound) describes exactly how failing to run this control could invalidate the entire paper.

## Dependencies
- Experiment 2 must produce a routed checkpoint with localisation > 0.80

## Objective
Measure whether removing gradient masks causes structural degradation *before* any RL fine-tuning, and establish the post-equilibration checkpoint as the correct baseline for Experiments 6-8.

## Protocol
1. Load routed checkpoint from Experiment 2
2. Record baseline mean-ablation localisation score (with masks still conceptually in place)
3. **Remove gradient masks entirely** (delete backward hooks)
4. Run 200 steps of unmasked supervised training on the **same data used during routing** (no RL, no preference data)
5. At each checkpoint (steps 0, 10, 20, 50, 100, 150, 200), measure:
   - **Mean-ablation localisation score** (primary)
   - **Gradient norms in previously-masked parameters** (gradient shock detector)
   - **L2 norm of weight delta from routed checkpoint**
   - **Per-layer parameter change distribution**
6. Save the step-200 checkpoint as the **post-equilibration checkpoint** (baseline for Experiments 6-8)

## Pass Criteria
- Localisation score degrades < 15% from post-routing baseline
  - e.g., if post-routing = 0.85, post-equilibration must be > 0.72
- Gradient norms stabilise within 50 steps (no persistent shock)

## Marginal Outcome (15-25% degradation)
- Proceed but reframe: measure RL effects relative to post-equilibration baseline
- Note mask removal effect as a finding in itself
- Adjust interpretation: "does post-equilibration structure persist under RL?"

## Fail Criteria
- Localisation degrades > 25% within 200 steps
- Gradient norms remain elevated (> 2x pre-removal) at step 200

## Fallback (on fail)
1. **Try gradual mask removal**: Linearly interpolate mask strength from 0 (fully masked) to 1 (fully unmasked) over 500 steps. Re-measure localisation.
2. **If gradual also fails**: Reframe research question to "does structure survive mask removal?" (different but publishable as it fills an explicit gap — no paper has studied mask removal dynamics).
3. **Regardless**: All subsequent experiments use the post-equilibration checkpoint as baseline, not the post-routing checkpoint.

## Kill Criterion
If localisation drops > 25% during equilibration AND gradual mask removal also shows > 25% degradation: the mask removal effect dominates and the original "RL persistence" question cannot be cleanly answered. Pivot to studying mask removal dynamics.

## Time Budget
30 minutes
