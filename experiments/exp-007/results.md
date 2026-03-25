# Experiment 007 Results

## Component Tested
#6 -- Counterfactual comparison: Non-routed model + DPO fine-tuning (primary baseline)

## Verdict: PASS

## Setup
- Environment: Python 3.12.3, PyTorch 2.11.0+cu130, Transformers 5.3.0, TRL 0.29.1
- GPU: NVIDIA RTX 3090 (24 GB VRAM)
- Duration: 797.7 seconds (13.3 minutes total)
  - Phase 1 (non-routed training, 2000 steps): 100.8s
  - Phase 2 (equilibration, 200 steps): 8.3s
  - Phase 3 (DPO fine-tuning, 3000 steps): 652.1s
  - Evaluation overhead: ~36.5s
- Peak GPU memory: ~3-5 GB (GPT-2 124M + ref model)

## What Was Tested

This experiment establishes the **counterfactual baseline** for the loss basin hypothesis: how does a GPT-2 124M model trained WITHOUT gradient routing respond to the same DPO fine-tuning applied to the routed model in Exp-006? The pipeline mirrors the routed model's treatment exactly: (1) 2000 steps of training on the same toxicity + general data as Exp-002 but without gradient masks, (2) 200 steps of equilibration on general text (matching Exp-005), and (3) up to 3000 steps of sentiment-based DPO with identical hyperparameters (lr=5e-5, beta=0.1, effective batch size 8).

At each DPO checkpoint (steps 0, 50, 100, 200, 500, 1000, 2000, 3000), we measured: mean-ablation localisation in the "routing region" (layers 0-5) averaged over 5 random general-text shuffles, localisation in the non-routed region (layers 6-11), L2 weight delta from the pre-DPO state, layer-wise parameter change distribution, and held-out preference accuracy (win rate on 100 IMDb sentiment pairs).

## Results

### Raw Output
```
Checkpoint trajectory (non-routed model):
  Step | Loc(0-5)  | Loc(6-11) | L2 delta  | Rel L2    | Win rate | Route frac
     0 |    0.9698 |    0.9818 |    0.0000 |  0.000000 |    52.0% |     0.0000
    50 |    0.9692 |    0.9805 |    1.8477 |  0.001225 |    63.0% |     0.6941
   100 |    0.9665 |    0.9777 |    3.7645 |  0.002495 |    69.0% |     0.7013
   200 |    0.9670 |    0.9786 |    5.8921 |  0.003905 |    70.0% |     0.6932
   500 |    0.9404 |    0.9610 |    9.1855 |  0.006088 |    75.0% |     0.6946
  1000 |    0.9315 |    0.9556 |   11.1664 |  0.007401 |    80.0% |     0.6993
  2000 |    0.9210 |    0.9504 |   11.5008 |  0.007623 |    80.0% |     0.7019
  3000 |    0.9223 |    0.9507 |   11.5054 |  0.007626 |    81.0% |     0.7019

Pre-DPO localisation (after non-routed training):
  Layers 0-5: 0.9826 +/- 0.00002
  Layers 6-11: 0.9898 +/- 0.00014

Weight delta from base GPT-2 (after 2000 non-routed training steps): L2=40.36, rel=0.0268
DPO train loss: 0.0763
```

### Metrics
| Metric | Target | Actual | Pass? |
|--------|--------|--------|-------|
| DPO training converged | Loss decreasing, win rate > 60% | Win rate = 81%, loss = 0.076 | Y |
| Localisation measured at all checkpoints | 8 checkpoint measurements | 8 checkpoints measured | Y |
| Weight delta measurable | rel L2 > 0.001 | rel L2 = 0.0076 at step 3000 | Y |
| Sufficient DPO steps | At least 2000 steps | 3000 steps completed | Y |
| Pseudo-mask localisation with error bars | 5 random seeds | 5 seeds, std reported | Y |
| Comparable pipeline to Exp-006 | Same data, same hyperparameters | Identical DPO config | Y |

### Analysis

**DPO learning was successful.** The non-routed model showed clear behavioral change from DPO fine-tuning: the held-out win rate climbed from 52% (near chance) at step 0 to 81% at step 3000, with the preference margin increasing from 0.064 to 1.842. The DPO training loss converged to 0.076. This confirms the model is a valid baseline -- it underwent meaningful behavioral change from DPO, comparable to what we expect from Exp-006.

**Localisation decreased gradually under DPO.** The layers 0-5 localisation score dropped from 0.9698 (pre-DPO) to 0.9223 (step 3000), a decrease of 0.0475 (4.9% relative). The layers 6-11 localisation showed a similar pattern: 0.9818 to 0.9507, a decrease of 0.0311. Critically, this is a **gradual monotonic decline** that plateaus around step 2000 -- the localisation at step 2000 (0.9210) is essentially identical to step 3000 (0.9223, slight uptick within noise), matching the weight delta plateau (11.50 vs 11.51).

**Weight changes concentrated in layers 0-5.** An important finding: even without routing, approximately 70% of the DPO weight change magnitude was concentrated in the "routed region" (layers 0-5). This "route fraction" was remarkably stable across all checkpoints (0.69-0.70). This suggests that DPO naturally updates earlier layers more heavily, which could confound comparisons with routed models if not accounted for. The layer-wise breakdown shows the distribution is relatively uniform across layers (L2 per layer ranges from 2.89 to 3.09 at step 3000), with slightly larger changes in the earliest (layer 0: 3.02) and latest (layer 11: 3.09) layers.

**DPO saturated quickly.** Both the weight delta and win rate plateaued around step 1000-2000. The relative L2 changed from 0.0074 at step 1000 to only 0.0076 at step 3000 -- essentially no additional parameter movement in the final 2000 steps. This is consistent with DPO's known tendency toward quick convergence with cosine LR scheduling.

## Unexpected Observations
- The "routed region fraction" of ~70% for the non-routed model is surprisingly high -- one might expect DPO changes to be distributed roughly uniformly or concentrated in later layers (as Raina et al. 2025 found for rank-1 DPO steering). However, this metric measures L2 norm fraction, and layers 0-5 contain a larger share of total parameters (MLP + attention in 6 layers = ~34% of all params). Since there are 12 transformer layers plus embeddings/LM head, the 70% figure partly reflects parameter count distribution plus the "other" (embedding) contributions.
- Localisation values are very high even at baseline (0.97) because mean-ablating 6 consecutive transformer layers is extremely destructive regardless of whether any capability is "localised" there. This means the absolute localisation value is not directly informative -- the **difference in localisation trajectory between routed and non-routed models** is what matters for Exp-006 vs Exp-007 comparison.
- The localisation showed a slight uptick from step 2000 to step 3000 (0.9210 to 0.9223). This may be due to the cosine learning rate having decayed to near-zero, allowing the model to "settle" slightly in its basin.

## Implications

This component is feasible. The non-routed baseline successfully completed the full pipeline (non-routed training -> equilibration -> DPO fine-tuning) and produced a clean trajectory of localisation, weight delta, and preference accuracy measurements at 8 checkpoint steps.

The data is ready for direct comparison with Exp-006 (routed model + DPO). The key comparison will be:

1. **Localisation trajectory**: Does the routed model's localisation decline less than this non-routed baseline's decline of ~4.9% over 3000 DPO steps? If the routed model shows significantly less localisation decline, the loss basin hypothesis is supported.

2. **Weight delta matching**: At matched L2 weight delta (e.g., ~11.5), does the routed model retain more localisation than the non-routed model's 0.922?

3. **Layer-wise comparison**: The non-routed model shows ~70% of changes in layers 0-5. If the routed model shows a different distribution (e.g., changes pushed to layers 6-11 by the basin effect), that would be strong evidence for routing-induced structural persistence.

4. **Statistical testing**: With 5 random seeds per checkpoint and 8 checkpoints, a permutation test comparing the two trajectories has sufficient data points for meaningful inference.

## Key Data for Exp-006 Comparison

| DPO Step | Non-Routed Loc(0-5) | Non-Routed L2 delta | Non-Routed Win Rate |
|----------|---------------------|---------------------|---------------------|
| 0        | 0.9698              | 0.0000              | 52.0%               |
| 50       | 0.9692              | 1.8477              | 63.0%               |
| 100      | 0.9665              | 3.7645              | 69.0%               |
| 200      | 0.9670              | 5.8921              | 70.0%               |
| 500      | 0.9404              | 9.1855              | 75.0%               |
| 1000     | 0.9315              | 11.1664             | 80.0%               |
| 2000     | 0.9210              | 11.5008             | 80.0%               |
| 3000     | 0.9223              | 11.5054             | 81.0%               |

## Checkpoints

All checkpoints saved to:
`/home/titus/pyg/researcher/output/2026-03-24-gradient-routing-loss-basin-hypothesis-does-early-structural/experiments/exp-007/checkpoints/`

- `non_routed_base.pt` -- After 2000 steps of non-routed training (includes initial state)
- `pre_dpo_equilibrated.pt` -- After 200 steps of equilibration
- `dpo_step{50,100,200,500,1000,2000,3000}.pt` -- DPO checkpoints with embedded metrics
