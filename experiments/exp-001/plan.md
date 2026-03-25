# Experiment 001: PPO VRAM Feasibility Test

## Component
#1 — PPO fits in 24GB VRAM at GPT-2 124M (lambda=1.05)

## Objective
Determine whether PPO fine-tuning (with value head, reference model, optimizer states) fits within 24GB VRAM on RTX 3090 at GPT-2 124M scale with full-parameter training.

## Protocol
1. Install dependencies: `pip install trl transformers accelerate`
2. Load GPT-2 124M with `AutoModelForCausalLMWithValueHead` in fp16
3. Configure `PPOTrainer` with minimal settings:
   - `batch_size=1, mini_batch_size=1, gradient_accumulation_steps=1`
   - fp16 enabled
   - No LoRA (full-parameter, to avoid confounding subnetwork overlap measurements)
4. Run 1 PPO training step on dummy input (random prompt, 128 tokens)
5. Record `torch.cuda.max_memory_allocated()`
6. If within budget, run 10 steps to verify stability

## Pass Criteria
- Peak VRAM < 22GB (2GB headroom for metric computation)
- Training step completes without OOM

## Fail Criteria
- OOM error at batch_size=1
- Peak VRAM > 23GB even at minimal batch size

## Fallback (on fail)
- DPO becomes sole RL algorithm
- Experiment 8 becomes matched-magnitude supervised FT control (not PPO)
- Paper scope adjusts to DPO-focused analysis

## Time Budget
30 minutes max
