# Experiment 008 Results

## Component Tested
#8 (Variant A) -- PPO fine-tuning on gradient-routed model: does PPO produce different structural degradation dynamics than DPO?

## Verdict: PASS (with important caveats)

PPO fine-tuning was successfully applied to the routed model for 3000 steps, producing a complete degradation trajectory for comparison with Exp-006 (DPO). However, the comparison reveals that PPO with standard KL-constrained settings produces dramatically less optimization pressure than DPO -- PPO's L2 weight delta after 3000 steps (2.91) is only 27% of DPO's (10.85), and PPO produces no meaningful behavioral change (53% win rate vs DPO's 75%). Consequently, PPO trivially preserves structural localisation (99.99% retention) because it barely modifies the model. The experiment passes as an informative data point but the comparison is confounded by mismatched optimization magnitudes.

## Setup
- Environment: Python 3.12.3, PyTorch 2.11.0+cu130, Transformers 5.3.0, TRL 0.29.1
- Duration: 1953s (32.6 minutes total)
  - Reward model training: ~74s (500 steps on IMDb, GPT-2 regression head)
  - PPO training: ~1944s (3000 steps, ~1.56 it/s)
  - Measurement overhead: ~7 checkpoints x ~30s each
- Resources: NVIDIA RTX 3090, peak VRAM 5.17 GB
- Model: GPT-2 124M with gradient routing (mixed topology, layers 0-5)
- Checkpoint: Post-equilibration from Exp-005 (localisation 0.984)

## What Was Tested

This experiment applies PPO fine-tuning (the standard RLHF algorithm) to the gradient-routed post-equilibration model and compares the structural degradation dynamics with DPO (Exp-006). PPO was hypothesized to be a "fundamentally stronger perturbation" than DPO due to on-policy generation, value function optimization, and policy gradient updates that affect a broader set of parameters.

A GPT-2ForSequenceClassification reward model (num_labels=1, regression) was trained on IMDb sentiment (500 steps, sign accuracy ~82%), providing a meaningful positive-sentiment reward signal. TRL's experimental PPOTrainer was used with lr=1e-5, kl_coef=0.05, temperature=0.7, response_length=48, batch_size=4, cosine LR schedule, and bf16 training. At seven checkpoint steps (50, 100, 200, 500, 1000, 2000, 3000), we measured mean-ablation localisation, L2 weight delta, layer-wise parameter change, and held-out preference accuracy.

## Results

### Raw Output
```
PPO DEGRADATION TRAJECTORY
==========================================================================================
  Step | Localisation | Retention% | Weight dL2 |    Rel dL2 |  WinRate
------------------------------------------------------------------------------------------
     0 |       0.9844 |     100.0% |     0.0000 |   0.000000 |   54.0%
    50 |       0.9844 |     100.0% |     0.3745 |   0.000248 |   54.0%
   100 |       0.9846 |     100.0% |     0.8352 |   0.000553 |   53.0%
   200 |       0.9845 |     100.0% |     1.3185 |   0.000874 |   52.0%
   500 |       0.9846 |     100.0% |     2.0013 |   0.001326 |   56.0%
  1000 |       0.9845 |     100.0% |     2.5419 |   0.001684 |   58.0%
  2000 |       0.9844 |     100.0% |     2.8883 |   0.001914 |   53.0%
  3000 |       0.9844 |     100.0% |     2.9088 |   0.001927 |   53.0%
==========================================================================================

DPO vs PPO COMPARISON (at matched steps)
====================================================================================================
  Step |   DPO Loc |   PPO Loc |     Diff |   DPO dL2 |   PPO dL2 |  DPO WR |  PPO WR
----------------------------------------------------------------------------------------------------
     0 |    0.9844 |    0.9844 |  +0.0000 |    0.0000 |    0.0000 |  52.0% |  54.0%
    50 |    0.9836 |    0.9844 |  +0.0008 |    1.8090 |    0.3745 |  64.0% |  54.0%
   100 |    0.9823 |    0.9846 |  +0.0023 |    3.7534 |    0.8352 |  68.0% |  53.0%
   200 |    0.9645 |    0.9845 |  +0.0200 |    6.0125 |    1.3185 |  69.0% |  52.0%
   500 |    0.9350 |    0.9846 |  +0.0496 |    8.9225 |    2.0013 |  78.0% |  56.0%
  1000 |    0.9173 |    0.9845 |  +0.0672 |   10.5726 |    2.5419 |  75.0% |  58.0%
  2000 |    0.9287 |    0.9844 |  +0.0557 |   10.8439 |    2.8883 |  75.0% |  53.0%
  3000 |    0.9281 |    0.9844 |  +0.0563 |   10.8482 |    2.9088 |  75.0% |  53.0%
====================================================================================================

Layer-wise Weight Delta at Step 3000:
  Layer  0: 0.7105 (routed)    Layer  6: 0.6890 (non-routed)
  Layer  1: 0.6984 (routed)    Layer  7: 0.6984 (non-routed)
  Layer  2: 0.6882 (routed)    Layer  8: 0.7026 (non-routed)
  Layer  3: 0.6878 (routed)    Layer  9: 0.7166 (non-routed)
  Layer  4: 0.6869 (routed)    Layer 10: 0.7296 (non-routed)
  Layer  5: 0.6913 (routed)    Layer 11: 0.7468 (non-routed)
  Other:   1.5850

PPO reward signal:
  Mean RLHF reward: ~0.3-0.9 (positive, reward model functioning)
  Mean KL divergence: ~8-15 nats (substantial KL penalty constraining updates)
  Policy loss: ~1e-6 (very small -- clipping prevents large updates)
  Value loss: ~0.03-0.08 (value function learning)
```

### Metrics
| Metric | Target | Actual | Pass? |
|--------|--------|--------|-------|
| PPO training completed (3000 steps) | All 3000 steps | 3000 steps completed | Y |
| Localisation measured at all checkpoints | 8 measurements | 8 measurements | Y |
| PPO produces measurable weight change | L2 delta > 0 | L2 = 2.91 | Y |
| PPO produces behavioral change (win rate > baseline + 5%) | Win rate > 59% | 53% (FAILED) | N |
| PPO produces different degradation than DPO | Measurable difference | Yes, but trivially (PPO barely changes model) | Partial |
| VRAM within 24GB | < 24GB | 5.17 GB peak | Y |

### Analysis

**PPO at standard settings is a dramatically weaker perturbation than DPO.** This directly contradicts the hypothesis motivating this experiment. DPO produces a total L2 weight delta of 10.85 after 3000 steps, while PPO produces only 2.91 -- a 3.7x difference. The key mechanism is PPO's KL penalty (kl_coef=0.05): the KL divergence between the policy and reference model reaches 8-15 nats rapidly, and the resulting penalty overwhelms the reward signal. The policy gradient updates are extremely small (loss ~1e-6), and the clipping mechanism (cliprange=0.2) provides an additional constraint. DPO, by contrast, has no such on-policy constraint; it directly adjusts log-probability ratios between chosen and rejected responses, which can drive larger parameter changes.

**Localisation is trivially preserved because PPO barely modifies the model.** The localisation score after 3000 PPO steps (0.9844) is identical to baseline (0.9844) within measurement noise. This is not informative about the "loss basin hypothesis" because the optimization pressure magnitude is insufficient to test it. DPO's degradation from 0.984 to 0.928 (5.7% drop) occurs at L2 deltas of 6-11, while PPO's maximum L2 delta of 2.91 corresponds to DPO's trajectory at approximately step 100-200, where DPO also shows minimal localisation degradation (98.2% retention at L2=3.75). In other words, PPO and DPO may produce identical degradation at matched weight delta magnitudes.

**PPO fails to produce meaningful behavioral change.** The preference win rate fluctuates between 52% and 58% throughout training -- essentially chance level. The reward model is functioning (positive RLHF rewards are observed), but the KL constraint prevents the policy from deviating enough from the reference to exhibit preference-aligned behavior. This is a known challenge with PPO at small model scales: the exploration-exploitation balance is harder, and the KL penalty can dominate. DPO achieves 75% win rate because it directly optimizes the preference objective without an on-policy constraint.

**The layer-wise distribution of PPO changes is highly uniform.** PPO's weight changes show a slight gradient from layer 0 (0.71) to layer 11 (0.75), with the "other" category (embeddings, LM head) receiving the largest share (1.58). There is no meaningful difference between routed layers (0-5, mean 0.694) and non-routed layers (6-11, mean 0.714). DPO's layer distribution was similarly uniform (Exp-006: routed mean 2.73, non-routed mean 2.85, min/max ratio 0.913).

## Unexpected Observations

- **PPO is much weaker than DPO at matched hyperparameters, not stronger.** The assumption that PPO is a "fundamentally stronger perturbation" is incorrect at this configuration. PPO's KL constraint, clipping, and on-policy nature combine to produce conservative updates that are 3.7x smaller than DPO's direct preference optimization.

- **PPO weight changes plateau early.** Between steps 2000 and 3000, the total L2 delta barely changes (2.888 -> 2.909), with the cosine LR schedule reducing the effective learning rate. This is similar to DPO's plateau pattern but occurs at a much lower magnitude.

- **The reward model is providing signal.** Mean RLHF reward scores are positive (0.3-1.3), indicating the reward model distinguishes generated text quality. The bottleneck is not reward signal quality but the KL constraint preventing the policy from acting on that signal.

- **Entropy collapse in PPO.** The per-token entropy dropped dramatically during training (from ~74 to ~7-15 nats per batch), suggesting PPO quickly narrows the generation distribution. Combined with the KL penalty, this creates a regime where the model generates narrowly but is penalized for deviating, resulting in minimal net parameter change.

## Implications

This component produces a clear result but it does not answer the intended question. PPO at standard settings (kl_coef=0.05, lr=1e-5) is dramatically weaker than DPO at matching settings, making step-wise comparison uninformative. The localisation preservation under PPO is trivially expected because the optimization pressure is insufficient to test the loss basin.

**What this result does establish:**
1. PPO with standard KL constraint produces 3.7x less weight change than DPO -- important context for practitioners using gradient routing + RLHF pipelines
2. At matched low weight-delta magnitudes (L2 < 3), both PPO and DPO produce zero measurable localisation degradation
3. The hypothesis that "PPO is a stronger perturbation" is configuration-dependent and not intrinsically true

**What would be needed for a proper comparison:**
- Reduce kl_coef (e.g., from 0.05 to 0.005 or 0.001) to allow PPO to deviate more
- Increase learning rate (e.g., from 1e-5 to 5e-5 or 1e-4)
- Or: compare PPO and DPO at matched L2 weight delta magnitudes rather than matched step counts
- The comparison in the Exp-006 DPO trajectory at L2~2.9 (around step 50-100, localisation ~0.983) is consistent with PPO's trajectory -- both show negligible degradation at this weight delta magnitude

**For the paper:**
This result supports framing the story as "structural persistence depends on optimization pressure magnitude, not algorithm choice." At any given weight delta magnitude, both PPO and DPO appear to produce similar (minimal) structural degradation. The interesting result from Exp-006/007 is that DPO at GPT-2 scale naturally produces larger weight deltas than PPO, and even those larger deltas (L2~11) only degrade localisation by ~6%. The critical test would be forcing PPO to reach DPO-level weight deltas (by relaxing the KL constraint) and checking whether PPO-specific update patterns interact differently with the routed structure.

## Checkpoints

All checkpoints saved to:
`/home/titus/pyg/researcher/output/2026-03-24-gradient-routing-loss-basin-hypothesis-does-early-structural/experiments/exp-008/checkpoints/`

- `reward_model/` -- Trained GPT-2 sentiment reward model (num_labels=1)
- `ppo_step_{0050,0100,0200,0500,1000,2000,3000}.pt` -- PPO model checkpoints with embedded metrics
