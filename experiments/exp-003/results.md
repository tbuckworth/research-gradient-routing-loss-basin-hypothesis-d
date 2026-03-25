# Experiment 003 Results

## Component Tested
#4 -- RL fine-tuning produces meaningful behavioral change (lambda=0.26)

## Verdict: FAIL

## Setup
- Environment: Python 3.12.3, PyTorch 2.11.0+cu130, Transformers 5.3.0, TRL 0.29.1
- GPU: NVIDIA RTX 3090 (24GB VRAM), peak usage 3.72 GB
- Duration: 270.5 seconds total (217.9s training, ~53s analysis)
- Model: GPT-2 124M (base, not fine-tuned), loaded in float32
- Training: bf16 mixed precision, gradient checkpointing enabled

## What Was Tested

DPO fine-tuning was applied to GPT-2 124M using 1000 preference pairs from the Anthropic HH-RLHF dataset, with a held-out set of 100 pairs for evaluation. Training ran for 500 steps with DPOTrainer from TRL (learning_rate=5e-5, beta=0.1, effective batch_size=8 via gradient accumulation, max_length=256). At checkpoints (steps 100, 200, 300, 400, 500), we measured: (1) relative L2 norm of weight changes, (2) layer-wise parameter change distribution for DPO Trap early warning, (3) perplexity on WikiText-2 validation set, and (4) reward proxy metrics (log-probability margin between chosen and rejected completions on held-out data, plus win rate vs. base model). We also generated 20 sample completions for qualitative comparison.

The experiment tests whether DPO fine-tuning at GPT-2 scale produces sufficient behavioral change to serve as a meaningful perturbation for the loss basin hypothesis experiments. If DPO changes are too small, trivial structural persistence is expected and uninformative.

## Results

### Raw Output
```
EXPERIMENT 003 SUMMARY
  Total duration: 270.5s (4.5 min)
  Training duration: 217.9s
  Training loss: 0.2775
  Base perplexity: 3098.29
  Final perplexity: 9171.85
  Weight change (relative L2): 0.004953
  Top-3 layer fraction: 0.229
  DPO Trap flag: False
  Reward improvement: 0.0708
  Win rate: 45.00%
  Peak GPU memory: 3.72 GB
```

### Checkpoint Progression
| Step | Weight Change | Top-3 Fraction | Perplexity | Reward Improvement | Win Rate | Train Loss |
|------|--------------|----------------|------------|-------------------|----------|------------|
| 0    | 0.0000       | N/A            | 3098       | 0.000             | 50%      | ~0.69      |
| 100  | 0.00278      | 21.9%          | 2137       | 0.018             | 50%      | ~0.76      |
| 200  | 0.00403      | 22.5%          | 5385       | 0.022             | 52%      | ~0.67      |
| 300  | 0.00474      | 22.8%          | 6836       | 0.039             | 52%      | ~0.70      |
| 400  | 0.00494      | 22.9%          | 8393       | 0.060             | 40%      | ~0.12      |
| 500  | 0.00495      | 22.9%          | 9172       | 0.057             | 42%      | ~0.05      |

### Layer-wise Weight Change Distribution (Step 500)
| Layer | L2 Norm | Fraction |
|-------|---------|----------|
| 0     | 1.779   | 6.7%     |
| 1     | 1.868   | 7.0%     |
| 2     | 1.940   | 7.3%     |
| 3     | 1.953   | 7.3%     |
| 4     | 1.965   | 7.4%     |
| 5     | 1.965   | 7.4%     |
| 6     | 1.990   | 7.5%     |
| 7     | 2.017   | 7.6%     |
| 8     | 2.035   | 7.6%     |
| 9     | 2.035   | 7.6%     |
| 10    | 2.031   | 7.6%     |
| 11    | 2.037   | 7.7%     |
| Other | 3.009   | 11.3%    |

### Metrics
| Metric | Target | Actual | Pass? |
|--------|--------|--------|-------|
| Weight change (relative L2) | > 0.01 | 0.00495 | N |
| Reward improvement (nats) | > 0.1 | 0.071 | N |
| Win rate vs. base | > 55% | 45% | N |
| Weight change > 0.001 (fail threshold) | > 0.001 | 0.00495 | Y (not catastrophic) |
| DPO Trap (top-3 fraction > 70%) | < 70% | 22.9% | Y (not trapped) |

### Analysis

DPO fine-tuning on GPT-2 124M with Anthropic HH-RLHF did not produce sufficient behavioral change to meet the experiment's pass criteria. The weight change at step 500 was 0.00495, roughly half the 0.01 target. Critically, the model's perplexity nearly tripled (3098 to 9172), indicating that DPO degraded general language modeling capability without producing a corresponding improvement in preference alignment on held-out data. The held-out reward improvement was only 0.071 nats and the win rate was actually *below* 50% (45%), meaning the DPO model was *worse* than the base model at distinguishing chosen from rejected on held-out prompts.

The training loss dropped from ~0.69 to ~0.05 and the internal DPO metrics showed rewards/accuracies reaching 0.94 and reward margins of 8-9 by the end of training, indicating severe overfitting to the 1000 training examples. The model learned to assign extreme log-probability differences between chosen and rejected responses on training data, but this did not generalize. This is consistent with the known difficulty of running preference optimization on small models (GPT-2 124M) with a dataset designed for much larger models.

The DPO Trap early warning check was clearly negative: the top-3 layer fraction was 22.9%, far below the 70% threshold. Remarkably, DPO parameter changes were distributed almost uniformly across all 12 transformer layers (each contributing 6.7-7.7% of total change), with a mild gradient from lower to upper layers. This contradicts the Raina et al. (2025) prediction of rank-one upper-layer concentration, possibly because their analysis was on larger, instruction-tuned models. For GPT-2 at this scale, DPO changes are broadly distributed and do not exhibit the shallow "upper-layer steering" pattern.

## Unexpected Observations
- **Uniform layer distribution**: The layer-wise weight change distribution was remarkably uniform (6.7-7.7% per layer), contradicting the hypothesis from Raina et al. that DPO concentrates changes in upper layers. This may be scale-dependent.
- **Perplexity catastrophe**: Perplexity increased monotonically from step 100 onwards (2137 -> 5385 -> 6836 -> 8393 -> 9172), indicating progressive destruction of language modeling capability. DPO is not merely "steering" GPT-2 but actively degrading it.
- **Overfitting without generalization**: Training reward accuracy reached 94% while held-out win rate dropped to 42%. The 1000-sample HH-RLHF subset was insufficient for DPO to generalize at this model scale.
- **Weight changes plateau early**: Most weight change happened in the first 200 steps (0.00403 of the final 0.00495), with diminishing returns thereafter. This suggests the model quickly reached a local optimum within the small-change regime.
- **"Other" category (embeddings/layer norm)**: Non-layer parameters contributed 11.3% of total change, which is proportionally larger than any single layer. This includes the token embedding and final layer norm, suggesting DPO also modifies the representation space itself.
- **Qualitative differences exist but are incoherent**: Both base and DPO completions are largely incoherent (GPT-2 124M struggles with the conversational HH-RLHF format), but they are noticeably different, suggesting the model's distribution has shifted even if not toward better preference alignment.

## Implications

This component failed because DPO fine-tuning at GPT-2 124M scale does not produce meaningful behavioral change on Anthropic HH-RLHF preference data. The weight changes are real but small (0.005, half the target), and the model overfits catastrophically to the training set without improving held-out preference alignment. This means:

1. **For the loss basin hypothesis project**: Using DPO as the RL perturbation at this scale is insufficient. The weight changes are too small (0.005 relative L2) to provide a meaningful test of whether gradient routing creates structural persistence -- even without routing, changes this small would trivially preserve structure.

2. **DPO Trap is NOT a concern**: Layer-wise analysis shows uniformly distributed changes (22.9% in top-3 layers vs. the 70% threshold), so there is no evidence of the shallow upper-layer concentration predicted by Raina et al. at this scale.

3. **Recommended mitigations** (from plan):
   - **Use PPO instead of DPO**: PPO with on-policy generation may produce larger weight changes due to more diverse gradient signals. This should be tested in Experiment 8.
   - **Use supervised fine-tuning as perturbation**: SFT on a specific task (e.g., sentiment, toxicity avoidance) would likely produce larger, more controlled weight changes.
   - **Try a simpler reward signal**: Sentiment classification or text length as reward may work better at GPT-2 scale than HH-RLHF preferences.
   - **Use a custom preference dataset**: Create synthetic preferences within GPT-2's capability range (e.g., shorter vs. longer completions, more vs. less repetitive text).
   - **Increase training scale**: More training data (full HH-RLHF instead of 1000 samples) and more steps may help, though overfitting dynamics suggest a fundamental model-scale limitation.

4. **Key positive finding**: The uniform layer-wise distribution of DPO changes is an informative result for the broader project. If DPO changes are uniform, then overlap between the DPO update subnetwork and any gradient-routed subnetwork would be roughly proportional to the routed subnetwork's size (no selective avoidance or concentration). This provides a useful baseline expectation for Experiments 6-8.
