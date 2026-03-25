"""
Experiment 001 (supplementary): PPO VRAM Scaling Test
=====================================================
Now that we know PPO fits at batch_size=1 in fp32 (~4.8GB peak),
test larger batch sizes and fp16 to find:
1. Where does VRAM ceiling lie?
2. What batch sizes are practical for the actual experiment?
3. Does fp16 work with larger batches (avoiding the NaN issue from v1)?
"""

import os
import sys
import time
import gc
import json

os.environ["TRL_EXPERIMENTAL_SILENCE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import torch.cuda

def get_gpu_mem_mb():
    current = torch.cuda.memory_allocated() / 1024**2
    peak = torch.cuda.max_memory_allocated() / 1024**2
    reserved = torch.cuda.memory_reserved() / 1024**2
    return current, peak, reserved

def log(msg):
    current, peak, reserved = get_gpu_mem_mb()
    print(f"[VRAM curr={current:.0f}MB peak={peak:.0f}MB] {msg}")

def test_batch_size(batch_size, response_length=64, use_fp16=False, max_steps=3):
    """Test a single batch size configuration. Returns dict of results."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    result = {
        "batch_size": batch_size,
        "response_length": response_length,
        "fp16": use_fp16,
        "max_steps": max_steps,
    }

    dtype_str = "fp16" if use_fp16 else "fp32"
    print(f"\n{'='*60}")
    print(f"Testing: batch_size={batch_size}, response_length={response_length}, {dtype_str}")
    print(f"{'='*60}")

    from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification
    from trl.experimental.ppo import PPOConfig, PPOTrainer
    from datasets import Dataset

    tokenizer = AutoTokenizer.from_pretrained("gpt2", padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token

    dtype_kwarg = {"dtype": torch.float16} if use_fp16 else {}

    policy = AutoModelForCausalLM.from_pretrained("gpt2", **dtype_kwarg).to("cuda")
    ref = AutoModelForCausalLM.from_pretrained("gpt2", **dtype_kwarg).to("cuda")
    ref.eval()
    for p in ref.parameters():
        p.requires_grad = False

    value = AutoModelForSequenceClassification.from_pretrained("gpt2", num_labels=1, **dtype_kwarg).to("cuda")
    value.config.pad_token_id = tokenizer.pad_token_id

    reward = AutoModelForSequenceClassification.from_pretrained("gpt2", num_labels=1, **dtype_kwarg).to("cuda")
    reward.config.pad_token_id = tokenizer.pad_token_id
    reward.eval()
    for p in reward.parameters():
        p.requires_grad = False

    _, peak_models, _ = get_gpu_mem_mb()
    result["peak_after_model_load_mb"] = peak_models
    log(f"Models loaded. Peak: {peak_models:.0f}MB")

    # Dataset big enough for the batch sizes
    n_samples = max(batch_size * max_steps * 4, 128)
    prompts = ["The quick brown fox jumps over the lazy"] * n_samples
    tok = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=16)
    dataset = Dataset.from_dict({
        "input_ids": tok["input_ids"].tolist(),
        "attention_mask": tok["attention_mask"].tolist(),
    })

    config = PPOConfig(
        output_dir=f"/tmp/exp001_bs{batch_size}_{dtype_str}",
        per_device_train_batch_size=batch_size,
        num_mini_batches=1,
        gradient_accumulation_steps=1,
        num_ppo_epochs=1,
        fp16=use_fp16,
        bf16=False,
        gradient_checkpointing=True,
        response_length=response_length,
        temperature=0.7,
        kl_coef=0.05,
        max_steps=max_steps,
        logging_steps=1,
        learning_rate=1e-5,
        save_strategy="no",
        report_to="none",
    )

    torch.cuda.reset_peak_memory_stats()
    start = time.time()

    try:
        trainer = PPOTrainer(
            args=config,
            processing_class=tokenizer,
            model=policy,
            ref_model=ref,
            reward_model=reward,
            value_model=value,
            train_dataset=dataset,
        )
        trainer.train()
        elapsed = time.time() - start
        _, peak_train, _ = get_gpu_mem_mb()
        result["peak_during_training_mb"] = peak_train
        result["peak_during_training_gb"] = peak_train / 1024
        result["elapsed_seconds"] = elapsed
        result["status"] = "OK"
        log(f"SUCCESS: peak={peak_train:.0f}MB ({peak_train/1024:.1f}GB), time={elapsed:.1f}s")
    except torch.cuda.OutOfMemoryError as e:
        elapsed = time.time() - start
        peak = torch.cuda.max_memory_allocated() / 1024**2
        result["peak_during_training_mb"] = peak
        result["peak_during_training_gb"] = peak / 1024
        result["elapsed_seconds"] = elapsed
        result["status"] = "OOM"
        result["error"] = str(e)[:200]
        log(f"OOM: peak={peak:.0f}MB ({peak/1024:.1f}GB)")
    except Exception as e:
        elapsed = time.time() - start
        peak = torch.cuda.max_memory_allocated() / 1024**2
        result["peak_during_training_mb"] = peak
        result["peak_during_training_gb"] = peak / 1024
        result["elapsed_seconds"] = elapsed
        result["status"] = f"ERROR: {type(e).__name__}"
        result["error"] = str(e)[:200]
        log(f"ERROR: {type(e).__name__}: {str(e)[:100]}")

    # Cleanup
    del trainer, policy, ref, value, reward, dataset
    gc.collect()
    torch.cuda.empty_cache()

    return result


if __name__ == "__main__":
    all_results = []

    # Test configurations in order of increasing memory demand
    configs = [
        # (batch_size, response_length, use_fp16, max_steps)
        (1, 64, False, 3),    # baseline fp32 bs=1
        (2, 64, False, 3),    # fp32 bs=2
        (4, 64, False, 3),    # fp32 bs=4
        (8, 64, False, 3),    # fp32 bs=8
        (16, 64, False, 3),   # fp32 bs=16
        (1, 128, False, 3),   # fp32 bs=1 longer response
        (4, 128, False, 3),   # fp32 bs=4 longer response
    ]

    for bs, resp_len, fp16, steps in configs:
        r = test_batch_size(bs, resp_len, fp16, steps)
        all_results.append(r)
        if r["status"] == "OOM":
            print(f"\nOOM at batch_size={bs}, stopping scale-up for this dtype.")
            break

    # Print summary table
    print("\n" + "=" * 80)
    print("VRAM SCALING SUMMARY")
    print("=" * 80)
    print(f"{'BS':>4} {'RespLen':>8} {'Dtype':>6} {'Status':>8} {'Peak(MB)':>10} {'Peak(GB)':>10} {'Time(s)':>8}")
    print("-" * 80)
    for r in all_results:
        dtype = "fp16" if r["fp16"] else "fp32"
        print(f"{r['batch_size']:>4} {r['response_length']:>8} {dtype:>6} {r['status']:>8} "
              f"{r['peak_during_training_mb']:>10.0f} {r['peak_during_training_gb']:>10.1f} "
              f"{r['elapsed_seconds']:>8.1f}")

    # Save results
    output_path = "/home/titus/pyg/researcher/output/2026-03-24-gradient-routing-loss-basin-hypothesis-does-early-structural/experiments/exp-001/vram_scaling.json"
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to: {output_path}")
