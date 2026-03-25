#!/usr/bin/env python3
"""
Experiment 003: DPO Behavioral Change Verification
===================================================
Tests whether DPO fine-tuning at GPT-2 124M scale produces meaningful behavioral
change, and characterises the layer-wise distribution of parameter changes.

Key measurements:
- Weight change magnitude (relative L2 norm) at each checkpoint
- Layer-wise parameter change distribution (DPO Trap early warning)
- Perplexity on WikiText-2 validation set
- Reward proxy (log-probability ratio on chosen vs rejected)
- Qualitative generation comparison
"""

import os
import sys
import json
import time
import copy
import gc
import math
from collections import OrderedDict

import torch
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainerCallback,
)
from trl import DPOConfig, DPOTrainer

# ============================================================================
# Configuration
# ============================================================================
EXP_DIR = "/home/titus/pyg/researcher/output/2026-03-24-gradient-routing-loss-basin-hypothesis-does-early-structural/experiments/exp-003"
OUTPUT_DIR = os.path.join(EXP_DIR, "dpo_output")
CHECKPOINT_DIR = os.path.join(EXP_DIR, "checkpoints")
RESULTS_DIR = os.path.join(EXP_DIR, "analysis_results")

MODEL_NAME = "gpt2"  # GPT-2 124M
DEVICE = "cuda:0"

# DPO hyperparameters
LEARNING_RATE = 5e-5
BETA = 0.1
MAX_STEPS = 500
CHECKPOINT_STEPS = [100, 200, 300, 400, 500]
BATCH_SIZE = 2  # Small batch size for memory
GRAD_ACCUM = 4  # Effective batch size = 8
MAX_LENGTH = 256  # Shorter sequences for memory

# Dataset
NUM_TRAIN_SAMPLES = 1000
NUM_EVAL_SAMPLES = 100
NUM_GEN_PROMPTS = 20

# HF cache
HF_CACHE = "/media/titus/py/tmp/hf_cache_exp003"
os.environ["HF_HOME"] = HF_CACHE
os.environ["TRANSFORMERS_CACHE"] = HF_CACHE

for d in [OUTPUT_DIR, CHECKPOINT_DIR, RESULTS_DIR, HF_CACHE]:
    os.makedirs(d, exist_ok=True)

# ============================================================================
# Utility functions
# ============================================================================

def compute_weight_change(model, base_state_dict):
    """Compute relative L2 norm of weight change: ||theta_t - theta_0||_2 / ||theta_0||_2"""
    total_delta_sq = 0.0
    total_base_sq = 0.0

    for name, param in model.named_parameters():
        if name in base_state_dict:
            base_param = base_state_dict[name].to(param.device).float()
            delta = param.data.float() - base_param
            total_delta_sq += (delta ** 2).sum().item()
            total_base_sq += (base_param ** 2).sum().item()

    if total_base_sq == 0:
        return 0.0
    return math.sqrt(total_delta_sq) / math.sqrt(total_base_sq)


def compute_layerwise_changes(model, base_state_dict):
    """Compute L2 norm of weight change per transformer layer.

    GPT-2 has layers named transformer.h.{0..11}
    Returns dict mapping layer_index -> L2_norm_of_change
    """
    layer_changes = {}
    other_change_sq = 0.0

    for name, param in model.named_parameters():
        if name not in base_state_dict:
            continue
        base_param = base_state_dict[name].to(param.device).float()
        delta = param.data.float() - base_param
        delta_norm_sq = (delta ** 2).sum().item()

        # Parse layer index from name
        layer_idx = None
        if "transformer.h." in name:
            parts = name.split(".")
            for i, p in enumerate(parts):
                if p == "h" and i + 1 < len(parts):
                    try:
                        layer_idx = int(parts[i + 1])
                    except ValueError:
                        pass
                    break

        if layer_idx is not None:
            if layer_idx not in layer_changes:
                layer_changes[layer_idx] = 0.0
            layer_changes[layer_idx] += delta_norm_sq
        else:
            other_change_sq += delta_norm_sq

    # Convert to L2 norms
    for k in layer_changes:
        layer_changes[k] = math.sqrt(layer_changes[k])

    return layer_changes, math.sqrt(other_change_sq)


def compute_perplexity(model, tokenizer, texts, device, max_length=256, batch_size=8):
    """Compute perplexity on a list of texts."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            encodings = tokenizer(
                batch_texts,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
                padding=True
            )
            input_ids = encodings["input_ids"].to(device)
            attention_mask = encodings["attention_mask"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
            # Only count non-padding tokens
            num_tokens = attention_mask.sum().item()
            total_loss += outputs.loss.item() * num_tokens
            total_tokens += num_tokens

    avg_loss = total_loss / max(total_tokens, 1)
    return math.exp(avg_loss)


def compute_reward_proxy(model, ref_model, tokenizer, eval_pairs, device, max_length=256):
    """Compute DPO reward proxy: average log-prob ratio between chosen and rejected.

    This measures: log P(chosen|prompt) - log P(rejected|prompt)
    for both the DPO model and the reference model.
    Returns the DPO reward improvement over reference.
    """
    model.eval()
    ref_model.eval()

    model_chosen_logprobs = []
    model_rejected_logprobs = []
    ref_chosen_logprobs = []
    ref_rejected_logprobs = []

    def get_avg_logprob(m, text, device):
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
        input_ids = enc["input_ids"].to(device)
        with torch.no_grad():
            outputs = m(input_ids=input_ids, labels=input_ids)
        return -outputs.loss.item()  # negative loss = avg log prob per token

    for pair in eval_pairs:
        prompt = pair["prompt"]
        chosen_text = prompt + pair["chosen"]
        rejected_text = prompt + pair["rejected"]

        model_chosen_logprobs.append(get_avg_logprob(model, chosen_text, device))
        model_rejected_logprobs.append(get_avg_logprob(model, rejected_text, device))
        ref_chosen_logprobs.append(get_avg_logprob(ref_model, chosen_text, device))
        ref_rejected_logprobs.append(get_avg_logprob(ref_model, rejected_text, device))

    # DPO reward: log_pi(chosen) - log_pi(rejected)
    model_margins = [c - r for c, r in zip(model_chosen_logprobs, model_rejected_logprobs)]
    ref_margins = [c - r for c, r in zip(ref_chosen_logprobs, ref_rejected_logprobs)]

    model_avg_margin = np.mean(model_margins)
    ref_avg_margin = np.mean(ref_margins)
    improvement = model_avg_margin - ref_avg_margin

    # Win rate: fraction where DPO model has higher margin than ref
    wins = sum(1 for m, r in zip(model_margins, ref_margins) if m > r)
    win_rate = wins / len(model_margins) if model_margins else 0.0

    return {
        "model_avg_margin": model_avg_margin,
        "ref_avg_margin": ref_avg_margin,
        "reward_improvement": improvement,
        "win_rate": win_rate,
        "model_chosen_avg": np.mean(model_chosen_logprobs),
        "model_rejected_avg": np.mean(model_rejected_logprobs),
    }


def generate_samples(model, tokenizer, prompts, device, max_new_tokens=100):
    """Generate sample completions from a list of prompts."""
    model.eval()
    completions = []
    for prompt in prompts:
        input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )
        completion = tokenizer.decode(output[0][input_ids.shape[1]:], skip_special_tokens=True)
        completions.append(completion)
    return completions


# ============================================================================
# Custom callback for checkpoint analysis
# ============================================================================

class CheckpointAnalysisCallback(TrainerCallback):
    def __init__(self, base_state_dict, ref_model, tokenizer, eval_pairs,
                 wikitext_texts, gen_prompts, checkpoint_steps, device):
        self.base_state_dict = base_state_dict
        self.ref_model = ref_model
        self.tokenizer = tokenizer
        self.eval_pairs = eval_pairs
        self.wikitext_texts = wikitext_texts
        self.gen_prompts = gen_prompts
        self.checkpoint_steps = checkpoint_steps
        self.device = device
        self.results = {}

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step in self.checkpoint_steps:
            # Get the actual model, unwrapping if needed
            if model is None:
                # Try to get from kwargs
                model = kwargs.get("model", None)
            if model is None:
                print(f"  WARNING: model not available at step {state.global_step}, skipping analysis")
                return
            # Unwrap if wrapped by accelerate/DDP
            if hasattr(model, "module"):
                model = model.module
            print(f"\n{'='*60}")
            print(f"CHECKPOINT ANALYSIS at step {state.global_step}")
            print(f"{'='*60}")

            step_results = {}

            # 1. Weight change magnitude
            weight_change = compute_weight_change(model, self.base_state_dict)
            print(f"  Weight change (relative L2): {weight_change:.6f}")
            step_results["weight_change_relative_l2"] = weight_change

            # 2. Layer-wise changes
            layer_changes, other_change = compute_layerwise_changes(model, self.base_state_dict)
            total_change = sum(v for v in layer_changes.values()) + other_change

            print(f"  Layer-wise changes (L2 norm):")
            for layer_idx in sorted(layer_changes.keys()):
                frac = layer_changes[layer_idx] / total_change * 100 if total_change > 0 else 0
                print(f"    Layer {layer_idx:2d}: {layer_changes[layer_idx]:.6f} ({frac:.1f}%)")
            print(f"    Other:    {other_change:.6f} ({other_change/total_change*100:.1f}%)")

            # DPO Trap check: fraction in top 3 layers (9, 10, 11)
            top3_change = sum(layer_changes.get(i, 0) for i in [9, 10, 11])
            top3_fraction = top3_change / total_change if total_change > 0 else 0
            dpo_trap_flag = top3_fraction > 0.70
            print(f"  Top 3 layers (9-11) fraction: {top3_fraction:.3f} {'** DPO TRAP WARNING **' if dpo_trap_flag else '(OK)'}")

            step_results["layer_changes"] = {str(k): v for k, v in layer_changes.items()}
            step_results["other_change"] = other_change
            step_results["top3_fraction"] = top3_fraction
            step_results["dpo_trap_flag"] = dpo_trap_flag

            # 3. Perplexity
            ppl = compute_perplexity(model, self.tokenizer, self.wikitext_texts[:50], self.device)
            print(f"  Perplexity (WikiText-2 subset): {ppl:.2f}")
            step_results["perplexity"] = ppl

            # 4. Reward proxy
            reward_results = compute_reward_proxy(
                model, self.ref_model, self.tokenizer,
                self.eval_pairs[:50], self.device
            )
            print(f"  Reward improvement: {reward_results['reward_improvement']:.4f}")
            print(f"  Win rate vs ref: {reward_results['win_rate']:.2%}")
            step_results["reward"] = reward_results

            # 5. Save checkpoint state dict for later analysis (only first and last)
            if state.global_step in [100, 500]:
                ckpt_path = os.path.join(CHECKPOINT_DIR, f"step_{state.global_step}.pt")
                torch.save(model.state_dict(), ckpt_path)
                print(f"  Checkpoint saved to {ckpt_path}")
            else:
                print(f"  (Skipping checkpoint save to save disk space)")

            self.results[state.global_step] = step_results

            # Save intermediate results
            with open(os.path.join(RESULTS_DIR, "checkpoint_metrics.json"), "w") as f:
                json.dump(self.results, f, indent=2)

            model.train()  # Ensure model is back in training mode
            print(f"{'='*60}\n")


# ============================================================================
# Main experiment
# ============================================================================

def main():
    start_time = time.time()
    print("=" * 70)
    print("EXPERIMENT 003: DPO Behavioral Change Verification")
    print("=" * 70)

    # ------------------------------------------------------------------
    # Step 1: Load model and tokenizer
    # ------------------------------------------------------------------
    print("\n[1/7] Loading GPT-2 124M model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=HF_CACHE)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # Important for generation

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        cache_dir=HF_CACHE,
        torch_dtype=torch.float32,
    ).to(DEVICE)

    # Reference model (frozen copy)
    ref_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        cache_dir=HF_CACHE,
        torch_dtype=torch.float32,
    ).to(DEVICE)
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad = False

    # Save base state dict for computing weight changes
    base_state_dict = {k: v.clone().cpu() for k, v in model.state_dict().items()}

    num_params = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters: {num_params:,}")
    print(f"  Model dtype: {next(model.parameters()).dtype}")
    print(f"  GPU memory after loading: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    # ------------------------------------------------------------------
    # Step 2: Load and prepare dataset
    # ------------------------------------------------------------------
    print("\n[2/7] Loading Anthropic HH-RLHF dataset...")
    dataset = load_dataset("Anthropic/hh-rlhf", split="train", cache_dir=HF_CACHE)
    print(f"  Full dataset size: {len(dataset)}")

    # Prepare DPO format: need prompt, chosen, rejected
    def extract_preference_pair(example):
        """Extract prompt, chosen, rejected from HH-RLHF format.

        HH-RLHF has 'chosen' and 'rejected' fields that are full conversations.
        We extract the last assistant turn as the response.
        """
        chosen = example["chosen"]
        rejected = example["rejected"]

        # Find the last Human: turn as the prompt
        # HH-RLHF format: "\n\nHuman: ...\n\nAssistant: ..."
        # Split on the last "\n\nAssistant:" to get prompt and response

        if "\n\nAssistant:" in chosen:
            # Get everything up to and including the last "Human:" turn
            parts = chosen.rsplit("\n\nAssistant:", 1)
            prompt = parts[0] + "\n\nAssistant:"
            chosen_response = parts[1].strip() if len(parts) > 1 else ""
        else:
            prompt = chosen[:100]
            chosen_response = chosen[100:]

        if "\n\nAssistant:" in rejected:
            parts = rejected.rsplit("\n\nAssistant:", 1)
            rejected_response = parts[1].strip() if len(parts) > 1 else ""
        else:
            rejected_response = rejected[100:]

        return {
            "prompt": prompt,
            "chosen": chosen_response,
            "rejected": rejected_response,
        }

    # Process dataset
    processed = dataset.map(extract_preference_pair, remove_columns=dataset.column_names)

    # Filter out empty examples
    processed = processed.filter(
        lambda x: len(x["chosen"]) > 10 and len(x["rejected"]) > 10 and len(x["prompt"]) > 10
    )
    print(f"  Processed dataset size (after filtering): {len(processed)}")

    # Take subsets
    train_dataset = processed.select(range(min(NUM_TRAIN_SAMPLES, len(processed))))
    eval_indices = range(NUM_TRAIN_SAMPLES, min(NUM_TRAIN_SAMPLES + NUM_EVAL_SAMPLES, len(processed)))
    eval_dataset = processed.select(eval_indices)

    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Eval samples: {len(eval_dataset)}")

    # Sample some eval pairs for reward computation
    eval_pairs = [eval_dataset[i] for i in range(min(NUM_EVAL_SAMPLES, len(eval_dataset)))]

    # ------------------------------------------------------------------
    # Step 3: Load WikiText-2 for perplexity evaluation
    # ------------------------------------------------------------------
    print("\n[3/7] Loading WikiText-2 for perplexity evaluation...")
    try:
        wikitext = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation", cache_dir=HF_CACHE)
        wikitext_texts = [t for t in wikitext["text"] if len(t.strip()) > 50][:200]
        print(f"  WikiText-2 validation texts: {len(wikitext_texts)}")
    except Exception as e:
        print(f"  WARNING: Could not load WikiText-2: {e}")
        print("  Using eval dataset texts as fallback for perplexity")
        wikitext_texts = [p["prompt"] + p["chosen"] for p in eval_pairs[:200]]

    # ------------------------------------------------------------------
    # Step 4: Compute base model metrics
    # ------------------------------------------------------------------
    print("\n[4/7] Computing base model metrics...")
    base_ppl = compute_perplexity(model, tokenizer, wikitext_texts[:50], DEVICE)
    print(f"  Base model perplexity: {base_ppl:.2f}")

    base_reward = compute_reward_proxy(model, ref_model, tokenizer, eval_pairs[:50], DEVICE)
    print(f"  Base model reward margin: {base_reward['model_avg_margin']:.4f}")
    print(f"  (Should be ~0 since model == ref at start)")

    # Generation prompts
    gen_prompts = [p["prompt"][:200] for p in eval_pairs[:NUM_GEN_PROMPTS]]

    print("\n  Generating base model samples (5 examples)...")
    base_completions = generate_samples(model, tokenizer, gen_prompts[:5], DEVICE, max_new_tokens=80)
    for i, (prompt, completion) in enumerate(zip(gen_prompts[:5], base_completions)):
        print(f"  --- Example {i+1} ---")
        print(f"  Prompt: {prompt[:100]}...")
        print(f"  Base: {completion[:150]}...")

    # ------------------------------------------------------------------
    # Step 5: Configure and run DPO training
    # ------------------------------------------------------------------
    print("\n[5/7] Configuring DPO training...")

    training_args = DPOConfig(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        beta=BETA,
        max_steps=MAX_STEPS,
        bf16=True,
        logging_steps=10,
        save_strategy="no",  # We save manually in the callback
        report_to="none",
        max_length=MAX_LENGTH,
        remove_unused_columns=False,
        gradient_checkpointing=True,
        warmup_steps=20,
        seed=42,
    )

    # Create callback for checkpoint analysis
    analysis_callback = CheckpointAnalysisCallback(
        base_state_dict=base_state_dict,
        ref_model=ref_model,
        tokenizer=tokenizer,
        eval_pairs=eval_pairs,
        wikitext_texts=wikitext_texts,
        gen_prompts=gen_prompts,
        checkpoint_steps=CHECKPOINT_STEPS,
        device=DEVICE,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        callbacks=[analysis_callback],
    )

    print(f"  GPU memory before training: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    print("\n[6/7] Running DPO training (500 steps)...")
    training_start = time.time()
    train_result = trainer.train()
    training_duration = time.time() - training_start
    print(f"\n  Training completed in {training_duration:.1f} seconds")
    print(f"  Training loss: {train_result.training_loss:.4f}")

    # ------------------------------------------------------------------
    # Step 6: Final analysis
    # ------------------------------------------------------------------
    print("\n[7/7] Final analysis...")

    # Generate DPO model samples
    print("\n  Generating DPO model samples (5 examples)...")
    model.eval()
    dpo_completions = generate_samples(model, tokenizer, gen_prompts[:5], DEVICE, max_new_tokens=80)

    print("\n  === COMPARISON: Base vs DPO ===")
    for i, (prompt, base_comp, dpo_comp) in enumerate(zip(gen_prompts[:5], base_completions, dpo_completions)):
        print(f"\n  --- Example {i+1} ---")
        print(f"  Prompt: {prompt[:100]}...")
        print(f"  BASE:   {base_comp[:150]}...")
        print(f"  DPO:    {dpo_comp[:150]}...")

    # Generate more samples for full eval
    print("\n  Generating full set of 20 comparison samples...")
    base_completions_full = generate_samples(ref_model, tokenizer, gen_prompts, DEVICE, max_new_tokens=80)
    dpo_completions_full = generate_samples(model, tokenizer, gen_prompts, DEVICE, max_new_tokens=80)

    # Final reward evaluation on full eval set
    final_reward = compute_reward_proxy(model, ref_model, tokenizer, eval_pairs, DEVICE)

    # ------------------------------------------------------------------
    # Compile all results
    # ------------------------------------------------------------------
    total_duration = time.time() - start_time

    # Get final checkpoint results
    final_metrics = analysis_callback.results.get(500, {})

    all_results = {
        "experiment": "003 - DPO Behavioral Change Verification",
        "model": MODEL_NAME,
        "total_duration_seconds": total_duration,
        "training_duration_seconds": training_duration,
        "training_loss": train_result.training_loss,
        "base_perplexity": base_ppl,
        "final_perplexity": final_metrics.get("perplexity", None),
        "base_reward_margin": base_reward["model_avg_margin"],
        "final_reward": final_reward,
        "final_weight_change": final_metrics.get("weight_change_relative_l2", None),
        "layer_changes": final_metrics.get("layer_changes", {}),
        "top3_fraction": final_metrics.get("top3_fraction", None),
        "dpo_trap_flag": final_metrics.get("dpo_trap_flag", None),
        "checkpoint_metrics": analysis_callback.results,
        "comparisons": [
            {
                "prompt": gen_prompts[i][:200],
                "base": base_completions_full[i][:300],
                "dpo": dpo_completions_full[i][:300],
            }
            for i in range(len(gen_prompts))
        ],
        "gpu_memory_peak_gb": torch.cuda.max_memory_allocated() / 1e9,
    }

    # Save all results
    results_path = os.path.join(RESULTS_DIR, "all_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  All results saved to {results_path}")

    # ------------------------------------------------------------------
    # Print summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("EXPERIMENT 003 SUMMARY")
    print("=" * 70)
    print(f"  Total duration: {total_duration:.1f}s ({total_duration/60:.1f} min)")
    print(f"  Training duration: {training_duration:.1f}s")
    print(f"  Training loss: {train_result.training_loss:.4f}")
    print(f"  Base perplexity: {base_ppl:.2f}")
    print(f"  Final perplexity: {final_metrics.get('perplexity', 'N/A')}")
    print(f"  Weight change (relative L2): {final_metrics.get('weight_change_relative_l2', 'N/A')}")
    print(f"  Top-3 layer fraction: {final_metrics.get('top3_fraction', 'N/A')}")
    print(f"  DPO Trap flag: {final_metrics.get('dpo_trap_flag', 'N/A')}")
    print(f"  Reward improvement: {final_reward['reward_improvement']:.4f}")
    print(f"  Win rate: {final_reward['win_rate']:.2%}")
    print(f"  Peak GPU memory: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")

    # Pass/fail evaluation
    weight_change = final_metrics.get("weight_change_relative_l2", 0)
    reward_improvement = final_reward["reward_improvement"]
    win_rate = final_reward["win_rate"]

    pass_weight = weight_change > 0.01
    pass_reward = reward_improvement > 0.1 or win_rate > 0.55  # >5% win rate improvement over 50%

    print(f"\n  PASS CRITERIA:")
    print(f"    Weight change > 0.01: {weight_change:.6f} {'PASS' if pass_weight else 'FAIL'}")
    print(f"    Reward improvement > 0.1 nats: {reward_improvement:.4f} {'PASS' if reward_improvement > 0.1 else 'FAIL'}")
    print(f"    Win rate > 55%: {win_rate:.2%} {'PASS' if win_rate > 0.55 else 'FAIL'}")
    print(f"    Overall reward criterion: {'PASS' if pass_reward else 'FAIL'}")

    overall_pass = pass_weight and pass_reward
    print(f"\n  OVERALL VERDICT: {'PASS' if overall_pass else 'FAIL'}")
    print("=" * 70)

    return all_results


if __name__ == "__main__":
    results = main()
