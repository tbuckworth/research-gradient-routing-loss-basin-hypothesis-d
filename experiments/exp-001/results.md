# Experiment 001 Results

## Component Tested
#1 -- PPO fits in 24GB VRAM at GPT-2 124M (lambda=1.05)

## Verdict: PASS

## Setup
- Environment: Python 3.12.3, PyTorch 2.11.0+cu130, TRL 0.29.1, Transformers 5.3.0, Accelerate 1.13.0
- GPU: NVIDIA GeForce RTX 3090 (24,124 MB total VRAM)
- Virtual environment: `/home/titus/exp001-venv/`
- Duration: ~7.4 minutes for 10-step PPO training (192 total forward/backward iterations)
- Resources used: Peak 4,810 MB VRAM (4.7 GB), single GPU

## What Was Tested
We tested whether PPO fine-tuning of GPT-2 124M fits within 24GB VRAM on an RTX 3090 using TRL's experimental PPO trainer (v0.29.1). The setup loads four separate models on GPU simultaneously: (1) policy model (GPT-2 124M, fp32, trainable), (2) reference model (GPT-2 124M, fp32, frozen), (3) value model (GPT-2 124M with classification head, fp32, trainable), and (4) reward model (GPT-2 124M with classification head, fp32, frozen). Training was configured with batch_size=1, num_mini_batches=1, gradient_accumulation_steps=1, gradient_checkpointing=True, response_length=64, and 10 PPO training steps (each comprising generation + multiple PPO epochs over the rollout data).

The test was run in fp32 (not fp16) because an initial fp16 attempt produced NaN values in the probability tensor during generation, causing a CUDA assertion failure. Despite using fp32 (which requires 2x the per-parameter memory vs. fp16), the test passed comfortably.

## Results

### Raw Output
```
Stage 1 (tokenizer):     0 MB peak VRAM
Stage 2 (policy model):  475 MB peak VRAM  (124,439,808 parameters)
Stage 3 (ref model):     951 MB peak VRAM
Stage 4 (value model):   1,426 MB peak VRAM
Stage 5 (reward model):  1,902 MB peak VRAM
Stage 6 (dataset):       1,902 MB peak VRAM
Stage 7 (trainer):       1,902 MB peak VRAM
Stage 8 (training):      4,810 MB peak VRAM  <-- peak during 10-step PPO training
```

Training completed all 192 iterations (10 steps x batch processing) in 442 seconds. All 192 episodes logged metrics normally. Sample final episode metrics:
```
episode 192: objective/kl=3.605, loss/policy_avg=-4.59e-06, loss/value_avg=2.515
```

### Metrics
| Metric | Target | Actual | Pass? |
|--------|--------|--------|-------|
| Peak VRAM during training | < 22,000 MB (22 GB) | 4,810 MB (4.7 GB) | Y |
| Training step completes without OOM | No OOM | Completed successfully | Y |
| Stability (10 steps) | No crashes or OOM | All 192 iterations completed | Y |
| VRAM headroom for metrics | > 2 GB free | ~19 GB free | Y |

### Memory Breakdown
| Component | Incremental VRAM (MB) | Cumulative VRAM (MB) |
|-----------|----------------------|---------------------|
| Policy model (GPT-2 124M, fp32) | 475 | 475 |
| Reference model (GPT-2 124M, fp32, frozen) | 476 | 951 |
| Value model (GPT-2 124M + head, fp32) | 475 | 1,426 |
| Reward model (GPT-2 124M + head, fp32, frozen) | 476 | 1,902 |
| Training overhead (optimizer, gradients, activations, KV cache) | 2,908 | 4,810 |

### VRAM Scaling (Supplementary Test)
A follow-up scaling test confirmed feasibility across a range of batch sizes and response lengths (all fp32, gradient checkpointing, 3 PPO steps each):

| Batch Size | Response Length | Peak VRAM (MB) | Peak VRAM (GB) | Time (s) | Status |
|:----------:|:--------------:|:--------------:|:--------------:|:--------:|:------:|
| 1 | 64 | 4,810 | 4.7 | 286 | OK |
| 2 | 64 | 4,852 | 4.7 | 173 | OK |
| 4 | 64 | 5,045 | 4.9 | 73 | OK |
| 8 | 64 | 5,724 | 5.6 | 36 | OK |
| 16 | 64 | 7,602 | 7.4 | 31 | OK |
| 1 | 128 | 4,845 | 4.7 | 427 | OK |
| 4 | 128 | 5,687 | 5.6 | 114 | OK |

All configurations completed successfully with no OOM. Even at batch_size=16 with response_length=64, peak VRAM was only 7.6 GB (31% of available memory). Training throughput improved dramatically: 286s at bs=1 vs 31s at bs=16 (9.2x speedup for 3 steps).

### Analysis
The results are unambiguously positive: PPO fine-tuning of GPT-2 124M fits within 24GB VRAM with enormous headroom. Peak VRAM of 4.7 GB represents only 20% of the RTX 3090's 24 GB capacity, leaving 19.3 GB free. This is far below the 22 GB threshold specified in the pass criteria and the 23 GB fail threshold.

The original probability estimate of P_success = 0.35 was significantly too pessimistic. The decomposition plan's concern about "GPT-2 124M x4 ~ 2GB params but optimizer states + activations push to ~16-20GB" overestimated memory requirements by roughly 4x. The key factors that make this work comfortably are: (a) gradient checkpointing trades compute for memory, dramatically reducing activation storage; (b) GPT-2 124M is small enough that even 4 copies in fp32 total only ~1.9 GB for weights alone; and (c) TRL's implementation efficiently manages memory during the generation + training cycle.

The ~2.9 GB of training overhead (above the 1.9 GB model loading baseline) includes Adam optimizer states (2x trainable parameters for policy and value models), gradients, activation checkpoints, and KV cache during generation. This is well-managed by gradient checkpointing. Larger batch sizes would increase this overhead linearly but given 19 GB of headroom, batch sizes of 8-16 should be entirely feasible, which would improve training speed significantly.

## Unexpected Observations
- **fp16 numerical instability**: The initial fp16 attempt completed 5 PPO episodes before hitting a NaN/inf in the probability tensor during autoregressive generation, causing a CUDA assertion failure. This is a known issue with fp16 generation in small models where logits can overflow float16 range. For the actual experiments, bf16 (if supported) or fp32 should be used for generation, with fp16/bf16 for the training backward pass.
- **TRL API change**: TRL 0.29.1 has moved PPO to `trl.experimental.ppo`, requiring 4 separate models instead of the older `AutoModelForCausalLMWithValueHead` approach. The old API (PPOTrainer from trl.trainer) is removed in this version.
- **Very low policy gradients**: The `policy/approxkl_avg` values were extremely small (1e-9 to 1e-10), and `clipfrac_avg` was consistently 0. This suggests that with an untrained reward model producing random scores, the policy updates are minimal. This is expected for a VRAM feasibility test but means the actual experiment will need a properly trained or pre-defined reward signal.
- **Significant training time but batch scaling helps**: 10 PPO steps took ~7.4 minutes at batch_size=1. However, the scaling test showed batch_size=16 completes 3 steps in 31 seconds vs 286 seconds at bs=1, a 9.2x throughput improvement. For the full experiment, batch_size=8-16 makes hundreds of PPO steps practical within reasonable wall-clock time.

## Implications

This component is feasible. PPO fine-tuning of GPT-2 124M fits within 24GB VRAM with approximately 80% headroom to spare. The next steps are:

1. **Batch size scaling**: The scaling test confirmed that batch sizes up to 16 are feasible (7.6 GB peak at bs=16, response_length=64). This provides a 9.2x speedup over bs=1 while using only 31% of available VRAM. For the actual experiments, batch_size=8 (5.7 GB, ~56% utilization headroom) offers a good balance of speed and safety margin.

2. **Numerical precision**: Use fp32 for generation and bf16/fp32 for training to avoid the fp16 NaN issue. Alternatively, investigate mixed-precision generation with fp32 logit computation.

3. **Reward model**: The actual experiment needs a meaningful reward model. Since VRAM budget allows it, a separate GPT-2-based reward model fine-tuned on preference data can be loaded alongside the PPO pipeline.

4. **Integration with gradient routing (Experiment 002)**: The gradient-routed model will replace the standard GPT-2 as the policy model. Since all models are the same size, memory requirements remain the same.

5. **The PPO vs. DPO comparison is viable**: The original plan included DPO as a fallback in case PPO did not fit. Since PPO fits easily, both algorithms can be tested, strengthening the paper's contribution.

## Reproduction

To reproduce this experiment:
```bash
python3 -m venv /tmp/exp001-venv
/tmp/exp001-venv/bin/pip install torch trl transformers accelerate
/tmp/exp001-venv/bin/python3 /home/titus/pyg/researcher/output/2026-03-24-gradient-routing-loss-basin-hypothesis-does-early-structural/experiments/exp-001/ppo_vram_test_v2.py
```

Key files:
- `ppo_vram_test.py` -- Initial fp16 test (hit NaN issue at step 5, peak VRAM ~2.5 GB before error)
- `ppo_vram_test_v2.py` -- Main fp32 test (10 steps completed, peak VRAM 4,810 MB)
- `ppo_vram_scaling.py` -- Batch size scaling test (7 configurations, all passed)
- `results_v2.json` -- Machine-readable results from the main test
