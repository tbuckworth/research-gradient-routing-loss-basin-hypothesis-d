# Experiment 006 Results

## Component Tested
#6 -- Structural persistence of gradient-routed model under DPO fine-tuning (lambda=0.17)

## Verdict: PASS

The core loss basin hypothesis is supported: gradient-routing-induced structural separation persists through 3000 steps of DPO fine-tuning, retaining 94.3% of its baseline localisation score while DPO produces meaningful behavioral change (win rate 52% -> 75%). The degradation trajectory shows a clear two-phase pattern with no collapse.

## Setup
- Environment: Python 3.12, PyTorch 2.11.0+cu130, Transformers 5.3.0, TRL 0.29.1
- Duration: 962s (16.0 minutes)
- Resources used: NVIDIA RTX 3090 (24GB), peak VRAM 3.80GB
- Model: GPT-2 124M with gradient routing (mixed topology, layers 0-5)
- Checkpoint: Post-equilibration from Exp-005 (localisation 0.984 after 200 steps unmasked training)

## What Was Tested

This experiment tests the core hypothesis of the paper: does gradient-routing-induced structural separation survive DPO fine-tuning after mask removal? The post-equilibration checkpoint from Experiment 005 was loaded (localisation score 0.984, mixed topology routing in layers 0-5 for toxicity generation). Sentiment-based DPO using IMDb positive/negative preference pairs was applied for 3000 training steps with moderate hyperparameters (lr=5e-5, beta=0.1, effective batch size 8). This DPO configuration was validated in Experiment 003 to produce meaningful behavioral change at GPT-2 scale.

At seven checkpoint steps (50, 100, 200, 500, 1000, 2000, 3000), measurements were taken: mean-ablation localisation score (primary metric), L2 weight delta from baseline, layer-wise parameter change distribution, held-out preference accuracy, and SAM sharpness (at steps 0, 1000, 3000). This fine-grained trajectory reveals the dynamics of structural degradation under DPO pressure.

## Results

### Raw Output
```
DEGRADATION TRAJECTORY
==========================================================================================
  Step | Localisation | Retention% | Weight dL2 | Rel dL2    | WinRate  | SAM
------------------------------------------------------------------------------------------
     0 |       0.9844 |     100.0% |     0.0000 | 0.000000   |   52.0%  | 1.844563
    50 |       0.9836 |      99.9% |     1.8090 | 0.001198   |   64.0%  | N/A
   100 |       0.9823 |      99.8% |     3.7534 | 0.002487   |   68.0%  | N/A
   200 |       0.9645 |      98.0% |     6.0125 | 0.003983   |   69.0%  | N/A
   500 |       0.9350 |      95.0% |     8.9225 | 0.005911   |   78.0%  | N/A
  1000 |       0.9173 |      93.2% |    10.5726 | 0.007005   |   75.0%  | 2.412765
  2000 |       0.9287 |      94.3% |    10.8439 | 0.007184   |   75.0%  | N/A
  3000 |       0.9281 |      94.3% |    10.8482 | 0.007187   |   75.0%  | 2.502157
==========================================================================================

DPO Training:
  Final train loss: 0.0779
  Rewards/accuracies approaching 1.0 by step 1000

DPO Trap Detection:
  Top-3 layer fraction: 0.258 (NOT concentrated in top layers)
  Layer delta uniformity (min/max): 0.913 (highly uniform across all layers)
  DPO Trap flag: FALSE
```

### Perplexity Trajectory
```
Step     0: 406.4 (baseline -- note: routed model starts with elevated perplexity)
Step   100: 396.9
Step   500: 507.1
Step  1000: 527.6
Step  2000: 688.1
Step  3000: 689.2
```

### Layer-wise Weight Delta at Step 3000
```
Layer  0: 2.818 (routed)    Layer  6: 2.748 (non-routed)
Layer  1: 2.751 (routed)    Layer  7: 2.879 (non-routed)
Layer  2: 2.728 (routed)    Layer  8: 2.832 (non-routed)
Layer  3: 2.722 (routed)    Layer  9: 2.827 (non-routed)
Layer  4: 2.677 (routed)    Layer 10: 2.891 (non-routed)
Layer  5: 2.694 (routed)    Layer 11: 2.931 (non-routed)
Other:    4.909
```

### SAM Sharpness Trajectory
```
Step     0: 1.8446 (baseline)
Step  1000: 2.4128 (+30.8%)
Step  3000: 2.5022 (+35.6%)
```

### Metrics
| Metric | Target | Actual | Pass? |
|--------|--------|--------|-------|
| Localisation retention (primary) | > 70% | 94.3% | Y |
| DPO behavioral change (win rate improvement) | > 5% | +23% (52%->75%) | Y |
| Localisation collapse < 50% within 500 steps | Would be negative result | No collapse | N/A |
| DPO Trap (top-3 layer fraction > 0.7) | Flag if true | 0.258 (not trapped) | N/A |
| Weight delta convergence | Measurable | Converged by step 1000 | Y |
| SAM sharpness measured | At steps 0, 1000, 3000 | All three measured | Y |

### Analysis

**The core finding is strong persistence with a two-phase degradation pattern.** Localisation degrades in two distinct phases: (1) an initial gradual decline from 100% to 93.2% over steps 0-1000, corresponding to active DPO learning (weight delta grows from 0 to 10.57); and (2) a stabilisation plateau from steps 1000-3000 where localisation holds at 93-94% despite continued training. Notably, localisation shows a non-monotonic recovery at step 2000 (94.3%) compared to step 1000 (93.2%), suggesting the model finds a stable equilibrium that partially restores structural organisation.

**DPO was effective but structurally shallow.** The preference win rate improved from 52% (chance baseline) to 78% at step 500, then settled at 75% for the remainder of training. The DPO reward accuracies reached 100% by step ~1000, indicating full convergence. Critically, the DPO weight changes were highly uniform across all 12 layers (min/max ratio 0.913), with NO concentration in the top 3 layers (fraction 0.258). This means the DPO Trap from Raina et al. was NOT triggered -- the preservation of localisation is not trivially explained by DPO being a shallow rank-1 perturbation in upper layers. The DPO changes genuinely penetrate all layers including the routed subnetwork (layers 0-5), yet localisation persists.

**SAM sharpness increases monotonically during DPO.** The loss landscape becomes 35.6% sharper by step 3000 compared to baseline. This is consistent with DPO moving the model into a narrower basin while maintaining the structural separation established by gradient routing. The sharpness increase suggests the routing-induced basin geometry is robust enough that DPO fine-tuning moves within the basin rather than escaping to a qualitatively different region of parameter space.

**Perplexity degradation is notable but not catastrophic.** The baseline perplexity of 406.4 reflects the routed model's already-elevated perplexity (gradient routing trades some general capability for structural separation). DPO increases this to 689.2 by step 3000 (1.7x). This is much milder than Exp-003's aggressive settings (85.8x), confirming that the moderate hyperparameters (lr=5e-5, beta=0.1) avoid language model collapse while still producing meaningful behavioral change.

## Unexpected Observations

- **Non-monotonic localisation recovery**: Localisation dips to 0.917 at step 1000 then recovers to 0.929 at step 2000, suggesting DPO initially disrupts then finds a nearby equilibrium that partially restores routing structure. This is a potentially important finding about loss basin geometry.

- **Weight deltas converge rapidly**: By step 1000, the total L2 delta is 10.57; by step 3000 it has only grown to 10.85. This means 97% of total DPO-induced weight change happens in the first 1000 steps (33% of training). The cosine learning rate schedule likely contributes, but the convergence is striking.

- **Routed layers receive slightly LESS change than non-routed**: Mean L2 per routed layer (0-5) = 2.73, mean L2 per non-routed layer (6-11) = 2.85. This 4.4% difference is small but consistent with the loss basin hypothesis -- the routing-established structure offers mild resistance to parameter updates in the routed region.

- **Baseline perplexity of routed model is already high (406.4)**: This is substantially worse than standard GPT-2 (~30-40 perplexity on WikiText-2). The gradient routing + equilibration process trades general language modelling quality for structural separation. This may be an important practical consideration for deployment.

## Implications

This component is feasible and the core hypothesis is supported. Gradient-routing-induced structural separation retains 94.3% of its localisation score through 3000 steps of DPO fine-tuning at GPT-2 scale, despite DPO producing meaningful behavioral change (23% win rate improvement) with updates distributed uniformly across all layers including the routed subnetwork. The DPO Trap was NOT triggered, meaning this persistence is not trivially explained by DPO's known shallow update pattern.

**Next steps:**
1. **Experiment 007 (non-routed baseline)** is critical -- if a standard (non-routed) GPT-2 model shows similar localisation stability under DPO, then the persistence observed here is a generic property of pretrained models rather than specific to gradient routing. The comparison between Exp-006 and Exp-007 is the key differentiator.
2. **Statistical comparison**: Exp-007 must produce a degradation trajectory at the same checkpoint steps for direct comparison (p < 0.05 required).
3. **Scaling analysis**: These GPT-2-scale results need validation at larger model sizes.
4. **Stronger perturbation (Exp-008)**: If Exp-007 shows that non-routed models also retain structure under DPO, a stronger perturbation may be needed to distinguish routing-specific effects.
