# Experiment 003: DPO Behavioral Change Verification

## Component
#4 — RL fine-tuning produces meaningful behavioral change (lambda=0.26)

## Objective
Verify that DPO fine-tuning at GPT-2 124M scale produces meaningful behavioral change, and characterise the layer-wise distribution of parameter changes (critical for DPO Trap early warning).

## Protocol
1. Load GPT-2 124M (base, not routed) in fp16
2. Prepare DPO dataset: Anthropic HH-RLHF subset (1000 preference pairs)
3. Configure TRL DPOTrainer:
   - `learning_rate=5e-5, beta=0.1, max_steps=500`
   - fp16 enabled
   - Save checkpoints at steps 100, 200, 300, 400, 500
4. At each checkpoint, measure:
   - **Reward model score** on 100 held-out prompts
   - **Perplexity** on WikiText-2 validation set
   - **Weight change magnitude**: `||theta_t - theta_0||_2 / ||theta_0||_2`
   - **Layer-wise parameter change distribution**:
     - For each layer i: `||theta_t[layer_i] - theta_0[layer_i]||_2`
     - Compute fraction of total change in top 3 layers vs. bottom 9 layers
5. Generate 20 sample completions from held-out prompts, compare base vs. DPO qualitatively

## Pass Criteria
- Reward improvement > 0.1 nats or > 5% win rate improvement
- Weight change magnitude > 0.01 (relative L2 norm)
- Qualitative difference in generations visible

## Fail Criteria
- No reward improvement after 500 steps
- Weight change magnitude < 0.001
- Generations indistinguishable from base model

## DPO Trap Early Warning Check
**WARNING FLAG**: If > 70% of parameter changes are in top 3 layers (layers 9-11), DPO may be too shallow to test the loss basin hypothesis for deep-layer routing. This matches Raina et al.'s (2025) prediction for rank-one steering.

**Action if flagged**: Do not abort. Record finding. Ensure Experiment 8 provides a stronger perturbation (PPO or matched-magnitude supervised FT that distributes changes more broadly).

## Fallback (on fail)
- Try simpler reward signal: sentiment classifier, text length, or synthetic preferences
- Use custom preference dataset designed for GPT-2 capabilities
- If no RL method produces meaningful change: pivot to supervised FT as perturbation

## Time Budget
1 hour
