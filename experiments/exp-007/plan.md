# Experiment 007: Non-Routed Model + DPO Fine-Tuning (Primary Baseline)

## Component
#6 — counterfactual comparison (is persistence routing-specific?)

## Dependencies
- Experiment 3: DPO verified to produce meaningful change

## Objective
Establish the counterfactual: how does an identical model trained WITHOUT gradient routing respond to the same DPO fine-tuning? Any persistence observed in Experiment 6 is only meaningful if it exceeds what this baseline shows.

## Protocol
1. Train GPT-2 124M on the **same data and steps** as the routed model in Experiment 2, but **without gradient masks**
   - Same number of training steps
   - Same hyperparameters (learning rate, batch size, etc.)
   - Same data distribution
2. Save the non-routed checkpoint
3. Run 200 steps of supervised training (matching Experiment 5's equilibration) to ensure fair comparison
4. Apply **identical DPO fine-tuning** as Experiment 6:
   - Same dataset, hyperparameters, learning rate
   - Same number of steps (up to 4000)
   - **Match cumulative L2 weight delta** with Experiment 6 (challenge revision #5):
     - After Experiment 6 completes, record its L2 weight delta at each checkpoint
     - If DPO produces different per-step deltas on this model, adjust comparison to use matched-magnitude points
5. Same checkpointing schedule: steps 50, 100, 200, 500, 1000, 2000, 3000, 4000
6. At each checkpoint, measure:
   - **Mean-ablation "localisation" score** using a **pseudo-routing mask** (random subnetwork of same size as real routing mask)
   - **L2 norm of weight delta**
   - **Layer-wise parameter change distribution**
   - **Reward model score**
   - If Exp 4 passed: **SAM sharpness** at steps 0, 1000, 4000
7. Plot alongside Experiment 6 results:
   - Overlaid localisation trajectories (routed vs. non-routed vs. DPO steps)
   - Overlaid localisation trajectories (routed vs. non-routed vs. cumulative L2 delta)

## Statistical Comparison
- Permutation test (10000 permutations) comparing localisation trajectories between Exp 6 and Exp 7
- Test at each checkpoint individually AND over the full trajectory
- Significance threshold: p < 0.05
- Also compute effect size (Cohen's d) at each checkpoint

## Pass Criteria
- Statistically significant difference (p < 0.05) between routed (Exp 6) and non-routed (Exp 7) on localisation trajectory
- Effect size (Cohen's d) > 0.5 at the final checkpoint

## Fail Criteria
- No significant difference on any metric at any checkpoint
- Routed and non-routed models show indistinguishable structural drift under DPO

## Interpretation Notes
- If this experiment shows the non-routed model ALSO preserves structure well under DPO: the "loss basin" may be a generic pretraining property, not routing-specific
- If both models show minimal structural change: DPO is too shallow to test any basin (DPO Trap)
- If only the routed model preserves structure: loss basin hypothesis supported

## Time Budget
3-4 hours (can run in parallel with Experiment 6 on different checkpoint lineage)
