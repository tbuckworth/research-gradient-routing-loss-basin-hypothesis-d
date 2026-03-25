"""
Experiment 001: PPO VRAM Feasibility Test
==========================================
Tests whether PPO fine-tuning fits within 24GB VRAM on RTX 3090
at GPT-2 124M scale with full-parameter training.

The new TRL experimental PPO requires 4 models:
  - policy model (GPT-2 124M)
  - reference model (GPT-2 124M, frozen)
  - value model (GPT-2 124M or smaller)
  - reward model (can be smaller)

We test at minimal batch size to determine peak VRAM.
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
    print("EXPERIMENT 001: PPO VRAM FEASIBILITY TEST")
    print(f"GPU: {results['gpu']} ({results['gpu_total_mb']:.0f} MB)")
    print("=" * 70)

    # ---- Stage 1: Load tokenizer ----
    log("Stage 1: Loading tokenizer...")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("gpt2", padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    log("Tokenizer loaded.")
    results["stages"]["tokenizer"] = get_gpu_mem_mb()

    # ---- Stage 2: Load policy model (fp16) ----
    log("Stage 2: Loading policy model (GPT-2 124M, fp16)...")
    from transformers import AutoModelForCausalLM

    policy_model = AutoModelForCausalLM.from_pretrained(
        "gpt2",
        torch_dtype=torch.float16,
    ).to("cuda")

    n_params = sum(p.numel() for p in policy_model.parameters())
    log(f"Policy model loaded. Parameters: {n_params:,}")
    results["stages"]["policy_model"] = get_gpu_mem_mb()
    results["policy_params"] = n_params

    # ---- Stage 3: Load reference model (fp16, frozen) ----
    log("Stage 3: Loading reference model (GPT-2 124M, fp16, frozen)...")
    ref_model = AutoModelForCausalLM.from_pretrained(
        "gpt2",
        torch_dtype=torch.float16,
    ).to("cuda")
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    log("Reference model loaded.")
    results["stages"]["ref_model"] = get_gpu_mem_mb()

    # ---- Stage 4: Load value model (fp16) ----
    log("Stage 4: Loading value model (GPT-2 124M, fp16)...")
    # The value model in TRL's new PPO is a separate model that outputs scalar values.
    # We use GPT-2 with a value head. TRL expects an AutoModelForSequenceClassification
    # or similar for value/reward models.
    from transformers import AutoModelForSequenceClassification

    value_model = AutoModelForSequenceClassification.from_pretrained(
        "gpt2",
        num_labels=1,
        torch_dtype=torch.float16,
    ).to("cuda")
    # Need to set pad token id for the classification model
    value_model.config.pad_token_id = tokenizer.pad_token_id

    log("Value model loaded.")
    results["stages"]["value_model"] = get_gpu_mem_mb()

    # ---- Stage 5: Load reward model (fp16, frozen) ----
    log("Stage 5: Loading reward model (GPT-2 124M, fp16, frozen)...")
    reward_model = AutoModelForSequenceClassification.from_pretrained(
        "gpt2",
        num_labels=1,
        torch_dtype=torch.float16,
    ).to("cuda")
    reward_model.config.pad_token_id = tokenizer.pad_token_id
    reward_model.eval()
    for p in reward_model.parameters():
        p.requires_grad = False

    log("Reward model loaded.")
    results["stages"]["reward_model"] = get_gpu_mem_mb()

    # Check if we already exceed budget just loading models
    _, peak_after_load, _ = get_gpu_mem_mb()
    results["peak_after_model_load_mb"] = peak_after_load

    if peak_after_load > 23000:
        log(f"FAIL: Peak VRAM after loading models is {peak_after_load:.0f}MB (>23GB). "
            "Cannot proceed with training step.")
        results["verdict"] = "FAIL"
        results["failure_reason"] = "OOM after model loading"
        results["duration_seconds"] = time.time() - start_time
        return results

    # ---- Stage 6: Create dummy dataset ----
    log("Stage 6: Creating dummy dataset...")
    from datasets import Dataset

    # Create simple prompts
    prompts = ["The quick brown fox"] * 32
    tokenized = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=32)

    dataset = Dataset.from_dict({
        "input_ids": tokenized["input_ids"].tolist(),
        "attention_mask": tokenized["attention_mask"].tolist(),
    })

    log("Dataset created.")
    results["stages"]["dataset"] = get_gpu_mem_mb()

    # ---- Stage 7: Configure and create PPOTrainer ----
    log("Stage 7: Configuring PPOTrainer...")
    from trl.experimental.ppo import PPOConfig, PPOTrainer

    ppo_config = PPOConfig(
        output_dir="/tmp/exp001_ppo_test",
        per_device_train_batch_size=1,
        num_mini_batches=1,
        gradient_accumulation_steps=1,
        num_ppo_epochs=1,
        fp16=True,
        gradient_checkpointing=True,
        response_length=32,
        temperature=1.0,
        kl_coef=0.05,
        max_steps=1,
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

    # ---- Stage 8: Run 1 training step ----
    log("Stage 8: Running 1 PPO training step...")
    torch.cuda.reset_peak_memory_stats()

    try:
        trainer.train()
        _, peak_during_train, _ = get_gpu_mem_mb()
        log(f"Training step completed! Peak VRAM during training: {peak_during_train:.0f}MB")
        results["stages"]["training_step"] = get_gpu_mem_mb()
        results["peak_during_training_mb"] = peak_during_train
    except torch.cuda.OutOfMemoryError as e:
        log(f"FAIL: OOM during training step: {e}")
        results["verdict"] = "FAIL"
        results["failure_reason"] = f"OOM during training: {str(e)}"
        results["peak_during_training_mb"] = torch.cuda.max_memory_allocated() / 1024**2
        results["duration_seconds"] = time.time() - start_time
        return results
    except Exception as e:
        log(f"FAIL: Training step failed: {e}")
        import traceback
        traceback.print_exc()
        results["verdict"] = "FAIL"
        results["failure_reason"] = f"Training failed: {str(e)}"
        results["duration_seconds"] = time.time() - start_time
        return results

    # ---- Stage 9: Run 10 more steps for stability ----
    if peak_during_train < 22000:
        log("Stage 9: Running 10 more steps for stability check...")
        ppo_config_10 = PPOConfig(
            output_dir="/tmp/exp001_ppo_test_10",
            per_device_train_batch_size=1,
            num_mini_batches=1,
            gradient_accumulation_steps=1,
            num_ppo_epochs=1,
            fp16=True,
            gradient_checkpointing=True,
            response_length=32,
            temperature=1.0,
            kl_coef=0.05,
            max_steps=10,
            logging_steps=1,
            learning_rate=1e-5,
            save_strategy="no",
            report_to="none",
        )

        # Clean up old trainer
        del trainer
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        try:
            trainer_10 = PPOTrainer(
                args=ppo_config_10,
                processing_class=tokenizer,
                model=policy_model,
                ref_model=ref_model,
                reward_model=reward_model,
                value_model=value_model,
                train_dataset=dataset,
            )
            trainer_10.train()
            _, peak_10_steps, _ = get_gpu_mem_mb()
            log(f"10 steps completed! Peak VRAM: {peak_10_steps:.0f}MB")
            results["stages"]["stability_10_steps"] = get_gpu_mem_mb()
            results["peak_10_steps_mb"] = peak_10_steps
            results["stability_passed"] = True
        except torch.cuda.OutOfMemoryError as e:
            log(f"Stability check OOM at 10 steps: {e}")
            results["stability_passed"] = False
            results["stability_error"] = str(e)
        except Exception as e:
            log(f"Stability check failed: {e}")
            import traceback
            traceback.print_exc()
            results["stability_passed"] = False
            results["stability_error"] = str(e)
    else:
        log("Skipping stability check (peak VRAM already near limit).")
        results["stability_passed"] = None

    # ---- Final verdict ----
    peak = results.get("peak_during_training_mb", 0)
    peak_10 = results.get("peak_10_steps_mb", peak)
    final_peak = max(peak, peak_10)

    results["final_peak_vram_mb"] = final_peak
    results["final_peak_vram_gb"] = final_peak / 1024

    if final_peak < 22000:  # < 22GB
        results["verdict"] = "PASS"
        log(f"PASS: Peak VRAM = {final_peak:.0f}MB ({final_peak/1024:.1f}GB) < 22GB threshold")
    elif final_peak < 23000:  # 22-23GB
        results["verdict"] = "PASS (marginal)"
        log(f"PASS (marginal): Peak VRAM = {final_peak:.0f}MB ({final_peak/1024:.1f}GB). "
            "Between 22GB and 23GB. Feasible but tight.")
    else:
        results["verdict"] = "FAIL"
        results["failure_reason"] = f"Peak VRAM = {final_peak:.0f}MB ({final_peak/1024:.1f}GB) > 23GB"
        log(f"FAIL: Peak VRAM = {final_peak:.0f}MB ({final_peak/1024:.1f}GB) > 23GB threshold")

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

    # Save results as JSON
    output_path = "/home/titus/pyg/researcher/output/2026-03-24-gradient-routing-loss-basin-hypothesis-does-early-structural/experiments/exp-001/results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to: {output_path}")
