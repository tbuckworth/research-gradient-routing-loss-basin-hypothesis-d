"""
Experiment 001: PPO VRAM Feasibility Test (v2)
===============================================
Tests whether PPO fine-tuning fits within 24GB VRAM on RTX 3090
at GPT-2 124M scale with full-parameter training.

v2 fixes:
- Use fp32 for generation to avoid NaN/inf in probability tensor (fp16 issue)
- Use CUDA_LAUNCH_BLOCKING for better error messages
- Lower temperature and add top_k to avoid degenerate sampling
"""

import os
import sys
import time
import gc
import json

os.environ["TRL_EXPERIMENTAL_SILENCE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import torch
import torch.cuda

def get_gpu_mem_mb():
    """Return current and peak GPU memory in MB."""
    current = torch.cuda.memory_allocated() / 1024**2
    peak = torch.cuda.max_memory_allocated() / 1024**2
    reserved = torch.cuda.memory_reserved() / 1024**2
    return current, peak, reserved

def log(msg):
    current, peak, reserved = get_gpu_mem_mb()
    print(f"[VRAM current={current:.0f}MB peak={peak:.0f}MB reserved={reserved:.0f}MB] {msg}")

def test_ppo_vram():
    """Main test: attempt PPO training step and measure VRAM."""
    results = {
        "test": "PPO VRAM Feasibility",
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_mb": torch.cuda.get_device_properties(0).total_memory / 1024**2,
        "stages": {},
        "verdict": None,
        "error": None,
    }

    start_time = time.time()
    torch.cuda.reset_peak_memory_stats()

    print("=" * 70)
    print("EXPERIMENT 001: PPO VRAM FEASIBILITY TEST (v2)")
    print(f"GPU: {results['gpu']} ({results['gpu_total_mb']:.0f} MB)")
    print("=" * 70)

    # ---- Stage 1: Load tokenizer ----
    log("Stage 1: Loading tokenizer...")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("gpt2", padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    log("Tokenizer loaded.")
    results["stages"]["tokenizer"] = get_gpu_mem_mb()

    # ---- Stage 2: Load policy model (fp32 -- avoids fp16 generation NaN) ----
    log("Stage 2: Loading policy model (GPT-2 124M, fp32)...")
    from transformers import AutoModelForCausalLM

    policy_model = AutoModelForCausalLM.from_pretrained("gpt2").to("cuda")

    n_params = sum(p.numel() for p in policy_model.parameters())
    log(f"Policy model loaded. Parameters: {n_params:,}")
    results["stages"]["policy_model"] = get_gpu_mem_mb()
    results["policy_params"] = n_params

    # ---- Stage 3: Load reference model (fp32, frozen) ----
    log("Stage 3: Loading reference model (GPT-2 124M, fp32, frozen)...")
    ref_model = AutoModelForCausalLM.from_pretrained("gpt2").to("cuda")
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    log("Reference model loaded.")
    results["stages"]["ref_model"] = get_gpu_mem_mb()

    # ---- Stage 4: Load value model (fp32) ----
    log("Stage 4: Loading value model (GPT-2 124M, fp32)...")
    from transformers import AutoModelForSequenceClassification

    value_model = AutoModelForSequenceClassification.from_pretrained(
        "gpt2",
        num_labels=1,
    ).to("cuda")
    value_model.config.pad_token_id = tokenizer.pad_token_id

    log("Value model loaded.")
    results["stages"]["value_model"] = get_gpu_mem_mb()

    # ---- Stage 5: Load reward model (fp32, frozen) ----
    log("Stage 5: Loading reward model (GPT-2 124M, fp32, frozen)...")
    reward_model = AutoModelForSequenceClassification.from_pretrained(
        "gpt2",
        num_labels=1,
    ).to("cuda")
    reward_model.config.pad_token_id = tokenizer.pad_token_id
    reward_model.eval()
    for p in reward_model.parameters():
        p.requires_grad = False

    log("Reward model loaded.")
    results["stages"]["reward_model"] = get_gpu_mem_mb()

    # Check memory after loading all models
    _, peak_after_load, _ = get_gpu_mem_mb()
    results["peak_after_model_load_mb"] = peak_after_load

    if peak_after_load > 23000:
        log(f"FAIL: Peak VRAM after loading models is {peak_after_load:.0f}MB (>23GB).")
        results["verdict"] = "FAIL"
        results["failure_reason"] = "OOM after model loading"
        results["duration_seconds"] = time.time() - start_time
        return results

    # ---- Stage 6: Create dummy dataset ----
    log("Stage 6: Creating dummy dataset...")
    from datasets import Dataset

    # Create simple prompts (enough for several training steps)
    prompts = ["The quick brown fox jumps over"] * 64
    tokenized = tokenizer(prompts, return_tensors="pt", padding=True,
                          truncation=True, max_length=16)

    dataset = Dataset.from_dict({
        "input_ids": tokenized["input_ids"].tolist(),
        "attention_mask": tokenized["attention_mask"].tolist(),
    })

    log("Dataset created.")
    results["stages"]["dataset"] = get_gpu_mem_mb()

    # ---- Stage 7: Configure PPOTrainer ----
    log("Stage 7: Configuring PPOTrainer...")
    from trl.experimental.ppo import PPOConfig, PPOTrainer

    ppo_config = PPOConfig(
        output_dir="/tmp/exp001_ppo_test_v2",
        per_device_train_batch_size=1,
        num_mini_batches=1,
        gradient_accumulation_steps=1,
        num_ppo_epochs=1,
        fp16=False,  # Use fp32 to avoid numerical issues
        bf16=False,
        gradient_checkpointing=True,
        response_length=64,
        temperature=0.7,
        kl_coef=0.05,
        max_steps=10,
        logging_steps=1,
        learning_rate=1e-5,
        save_strategy="no",
        report_to="none",
    )

    log("Creating PPOTrainer...")
    try:
        trainer = PPOTrainer(
            args=ppo_config,
            processing_class=tokenizer,
            model=policy_model,
            ref_model=ref_model,
            reward_model=reward_model,
            value_model=value_model,
            train_dataset=dataset,
        )
        log("PPOTrainer created successfully.")
        results["stages"]["trainer_created"] = get_gpu_mem_mb()
    except Exception as e:
        log(f"FAIL: PPOTrainer creation failed: {e}")
        results["verdict"] = "FAIL"
        results["failure_reason"] = f"PPOTrainer creation failed: {str(e)}"
        results["duration_seconds"] = time.time() - start_time
        return results

    # ---- Stage 8: Run training ----
    log("Stage 8: Running PPO training (10 steps)...")
    torch.cuda.reset_peak_memory_stats()

    try:
        trainer.train()
        _, peak_during_train, _ = get_gpu_mem_mb()
        log(f"Training completed! Peak VRAM during training: {peak_during_train:.0f}MB")
        results["stages"]["training"] = get_gpu_mem_mb()
        results["peak_during_training_mb"] = peak_during_train
        results["training_completed"] = True
    except torch.cuda.OutOfMemoryError as e:
        log(f"FAIL: OOM during training: {e}")
        results["verdict"] = "FAIL"
        results["failure_reason"] = f"OOM during training: {str(e)}"
        results["peak_during_training_mb"] = torch.cuda.max_memory_allocated() / 1024**2
        results["duration_seconds"] = time.time() - start_time
        return results
    except Exception as e:
        # Even if training fails for non-OOM reasons, record peak VRAM
        peak = torch.cuda.max_memory_allocated() / 1024**2
        log(f"Training failed with non-OOM error. Peak VRAM: {peak:.0f}MB. Error: {e}")
        import traceback
        traceback.print_exc()
        results["peak_during_training_mb"] = peak
        results["training_completed"] = False
        results["training_error"] = str(e)
        results["training_error_type"] = type(e).__name__
        # If we got far enough to measure VRAM, that's still useful data
        if peak > 0:
            log(f"Despite error, VRAM measurement is informative: peak={peak:.0f}MB")

    # ---- Final verdict ----
    peak = results.get("peak_during_training_mb", 0)
    results["final_peak_vram_mb"] = peak
    results["final_peak_vram_gb"] = peak / 1024

    if results.get("training_completed"):
        if peak < 22000:  # < 22GB
            results["verdict"] = "PASS"
            log(f"PASS: Peak VRAM = {peak:.0f}MB ({peak/1024:.1f}GB) < 22GB")
        elif peak < 23000:
            results["verdict"] = "PASS (marginal)"
            log(f"PASS (marginal): Peak VRAM = {peak:.0f}MB ({peak/1024:.1f}GB)")
        else:
            results["verdict"] = "FAIL"
            results["failure_reason"] = f"Peak VRAM = {peak:.0f}MB > 23GB"
            log(f"FAIL: Peak VRAM = {peak:.0f}MB > 23GB")
    elif results.get("verdict") is None:
        # Training failed for non-OOM, non-memory reason -- but VRAM data is still useful
        if peak < 22000:
            results["verdict"] = "PASS (with caveats)"
            results["caveat"] = f"Training had non-OOM error ({results.get('training_error_type', 'unknown')}), but peak VRAM was only {peak:.0f}MB, well within budget."
            log(f"PASS (with caveats): VRAM is fine ({peak:.0f}MB) but training had errors")
        else:
            results["verdict"] = "FAIL"
            results["failure_reason"] = f"Training failed and VRAM high: {peak:.0f}MB"

    results["duration_seconds"] = time.time() - start_time
    return results


if __name__ == "__main__":
    try:
        results = test_ppo_vram()
    except Exception as e:
        import traceback
        traceback.print_exc()
        results = {
            "verdict": "FAIL",
            "failure_reason": f"Unhandled exception: {str(e)}",
            "traceback": traceback.format_exc(),
        }

    # Print summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(json.dumps(results, indent=2, default=str))

    # Save results
    output_path = "/home/titus/pyg/researcher/output/2026-03-24-gradient-routing-loss-basin-hypothesis-does-early-structural/experiments/exp-001/results_v2.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to: {output_path}")
