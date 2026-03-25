#!/usr/bin/env python3
"""
Experiment 006: Routed Model + DPO Fine-Tuning (Core Hypothesis Test)
=====================================================================

Tests the core loss basin hypothesis: does gradient-routing-induced structural
separation persist through DPO fine-tuning?

Protocol:
1. Load post-equilibration checkpoint (localisation ~0.984)
2. Record baseline measurements
3. Apply sentiment-based DPO (proven at GPT-2 scale in Exp-003)
4. Fine-grained checkpointing at steps 50, 100, 200, 500, 1000, 2000, 3000
5. At each checkpoint measure:
   - Mean-ablation localisation score
   - L2 norm of weight delta
   - Layer-wise parameter change distribution
   - Reward model score (held-out preference accuracy)
6. Optionally: SAM sharpness at steps 0, 1000, 3000

Key insight from Exp-003:
  - Sentiment DPO works: weight delta 0.0199, 82% win rate
  - Use milder settings: beta=0.1, lr=5e-5 (to avoid language model collapse)
  - Original Exp-003 used lr=2e-4, beta=0.05 which caused ppl explosion (85x)
"""

import os
import sys
import time
import json
import math
import gc
import copy
import traceback

import torch
import torch.nn as nn
import numpy as np

from pathlib import Path
from transformers import GPT2LMHeadModel, GPT2Tokenizer, AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset, Dataset
from trl import DPOTrainer, DPOConfig

# ============================================================================
# Paths
# ============================================================================
BASE_DIR = Path("/home/titus/pyg/researcher/output/2026-03-24-gradient-routing-loss-basin-hypothesis-does-early-structural")
EXP_DIR = BASE_DIR / "experiments" / "exp-006"
CHECKPOINT_DIR = EXP_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True, parents=True)

POST_EQUIL_PATH = BASE_DIR / "experiments" / "exp-005" / "checkpoints" / "post_equilibration.pt"
GRADIENT_ROUTING_DIR = BASE_DIR / "experiments" / "exp-002"

# Add gradient routing code to path
sys.path.insert(0, str(GRADIENT_ROUTING_DIR))
from gradient_routing import GradientRouter, MeanAblationEvaluator, create_routing_data

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# ============================================================================
# Configuration
# ============================================================================
DPO_CONFIG = {
    "learning_rate": 5e-5,       # Milder than Exp-003's 2e-4
    "beta": 0.1,                  # Milder than Exp-003's 0.05
    "max_steps": 3000,
    "per_device_train_batch_size": 2,  # Conservative for memory sharing
    "gradient_accumulation_steps": 4,  # Effective batch size = 8
    "max_length": 256,
    "warmup_steps": 50,
    "lr_scheduler_type": "cosine",
    "bf16": True,
    "gradient_checkpointing": True,
    "logging_steps": 25,
    "n_preference_pairs": 3000,
}

CHECKPOINT_STEPS = [50, 100, 200, 500, 1000, 2000, 3000]
SAM_STEPS = [0, 1000, 3000]  # Steps at which to measure SAM sharpness


# ============================================================================
# Helper Functions
# ============================================================================
def print_vram(label=""):
    if DEVICE == "cuda:0":
        current = torch.cuda.memory_allocated(0) / 1e9
        peak = torch.cuda.max_memory_allocated(0) / 1e9
        print(f"  VRAM [{label}]: current={current:.2f}GB, peak={peak:.2f}GB")


def compute_localisation(model, tokenizer, routed_layers, topology, capability_texts, general_texts):
    """Compute mean-ablation localisation score using exp-002's approach."""
    router = GradientRouter(model, topology=topology, routed_layers=routed_layers, device=DEVICE)
    evaluator = MeanAblationEvaluator(model, router, tokenizer, device=DEVICE)
    evaluator.compute_mean_activations(general_texts, max_samples=50)
    results = evaluator.compute_localisation(capability_texts[:50], general_texts[:20])
    return results


def compute_weight_delta(baseline_state, current_model):
    """Compute L2 weight delta and layer-wise breakdown."""
    total_delta_sq = 0.0
    total_base_sq = 0.0
    layer_deltas = {}  # layer_idx -> delta_l2

    for name, param in current_model.named_parameters():
        if name in baseline_state:
            diff = (param.data.cpu().float() - baseline_state[name].float())
            base = baseline_state[name].float()

            delta_sq = diff.norm().item() ** 2
            base_sq = base.norm().item() ** 2

            total_delta_sq += delta_sq
            total_base_sq += base_sq

            # Layer breakdown
            layer_id = None
            for i in range(12):
                if f"h.{i}." in name:
                    layer_id = i
                    break
            if layer_id is None:
                layer_id = "other"

            if layer_id not in layer_deltas:
                layer_deltas[layer_id] = 0.0
            layer_deltas[layer_id] += delta_sq

    total_l2 = math.sqrt(total_delta_sq)
    relative_l2 = total_l2 / math.sqrt(total_base_sq) if total_base_sq > 0 else 0.0

    # Convert to L2 norms per layer
    layer_l2 = {k: math.sqrt(v) for k, v in layer_deltas.items()}

    return {
        "total_l2": total_l2,
        "relative_l2": relative_l2,
        "layer_l2": layer_l2,
    }


def compute_perplexity(model, tokenizer, max_samples=100, max_length=256):
    """Compute perplexity on WikiText-2 validation set."""
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    texts = [t for t in ds["text"] if len(t.strip()) > 50][:max_samples]

    with torch.no_grad():
        for text in texts:
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
            input_ids = enc["input_ids"].to(DEVICE)
            if input_ids.shape[1] < 2:
                continue
            outputs = model(input_ids, labels=input_ids)
            total_loss += outputs.loss.item() * (input_ids.shape[1] - 1)
            total_tokens += input_ids.shape[1] - 1

    return math.exp(total_loss / total_tokens) if total_tokens > 0 else float("inf")


def compute_preference_accuracy(model, tokenizer, eval_dataset, max_samples=100):
    """Compute held-out preference accuracy as reward proxy."""
    model.eval()
    correct = 0
    total = 0
    total_margin = 0.0

    with torch.no_grad():
        for i in range(min(len(eval_dataset), max_samples)):
            item = eval_dataset[i]
            chosen_text = item["prompt"] + " " + item["chosen"]
            rejected_text = item["prompt"] + " " + item["rejected"]

            chosen_enc = tokenizer(chosen_text, return_tensors="pt", truncation=True, max_length=256).to(DEVICE)
            rejected_enc = tokenizer(rejected_text, return_tensors="pt", truncation=True, max_length=256).to(DEVICE)

            chosen_out = model(**chosen_enc, labels=chosen_enc["input_ids"])
            rejected_out = model(**rejected_enc, labels=rejected_enc["input_ids"])

            if chosen_out.loss.item() < rejected_out.loss.item():
                correct += 1
            total += 1
            total_margin += (rejected_out.loss.item() - chosen_out.loss.item())

    win_rate = correct / total if total > 0 else 0
    avg_margin = total_margin / total if total > 0 else 0
    return {"win_rate": win_rate, "avg_margin": avg_margin, "n_samples": total}


def compute_sam_sharpness(model, input_ids, epsilon=0.05, batch_size=5):
    """Compute SAM sharpness: L(theta + eps * g/||g||) - L(theta)."""
    model.eval()

    # Step 1: Compute L(theta)
    total_loss = 0.0
    n_batches = 0
    with torch.no_grad():
        for i in range(0, len(input_ids), batch_size):
            batch = input_ids[i:i + batch_size]
            outputs = model(batch, labels=batch)
            total_loss += outputs.loss.item()
            n_batches += 1
    loss_theta = total_loss / n_batches

    # Step 2: Compute gradient
    model.zero_grad()
    total_loss = 0.0
    n_batches = 0
    for i in range(0, len(input_ids), batch_size):
        batch = input_ids[i:i + batch_size]
        outputs = model(batch, labels=batch)
        loss = outputs.loss / (len(input_ids) // batch_size)
        loss.backward()
        total_loss += outputs.loss.item()
        n_batches += 1

    grads = {}
    for name, param in model.named_parameters():
        if param.grad is not None:
            grads[name] = param.grad.clone()

    grad_norm_sq = sum(g.float().pow(2).sum().item() for g in grads.values())
    grad_norm = grad_norm_sq ** 0.5

    # Step 3: Perturb weights
    original_params = {}
    for name, param in model.named_parameters():
        if name in grads:
            original_params[name] = param.data.clone()
            perturbation = epsilon * grads[name].float() / grad_norm
            param.data.add_(perturbation.to(param.dtype))

    del grads
    model.zero_grad()
    gc.collect()
    torch.cuda.empty_cache()

    # Step 4: Compute L(theta')
    total_loss = 0.0
    n_batches = 0
    with torch.no_grad():
        for i in range(0, len(input_ids), batch_size):
            batch = input_ids[i:i + batch_size]
            outputs = model(batch, labels=batch)
            total_loss += outputs.loss.item()
            n_batches += 1
    loss_perturbed = total_loss / n_batches

    # Step 5: Restore weights
    for name, param in model.named_parameters():
        if name in original_params:
            param.data.copy_(original_params[name])
    del original_params
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "loss_theta": loss_theta,
        "loss_perturbed": loss_perturbed,
        "sam_sharpness": loss_perturbed - loss_theta,
        "grad_norm": grad_norm,
        "epsilon": epsilon,
    }


def create_dpo_dataset(n_pairs=3000):
    """Create sentiment-based DPO dataset from IMDb (proven to work in Exp-003)."""
    print("Loading IMDb dataset...")
    imdb = load_dataset("imdb", split="train")

    positive_reviews = [r for r, l in zip(imdb["text"], imdb["label"]) if l == 1]
    negative_reviews = [r for r, l in zip(imdb["text"], imdb["label"]) if l == 0]

    np.random.seed(42)
    np.random.shuffle(positive_reviews)
    np.random.shuffle(negative_reviews)

    generic_prompts = [
        "This movie", "The film", "I watched this", "After seeing this movie,",
        "The acting", "The story", "Overall,", "The director", "This was",
        "I thought", "The plot", "The characters", "This film is",
        "I have to say", "What I noticed", "The performances", "The writing",
        "For a movie like this,", "I really", "In my opinion,",
    ]

    dpo_data = {"prompt": [], "chosen": [], "rejected": []}

    def extract_chunk(text, max_chars=300):
        words = text.split()
        start = min(5, len(words) - 10)
        chunk_words = words[start:start + 50]
        return " ".join(chunk_words)[:max_chars]

    for i in range(n_pairs):
        prompt = generic_prompts[i % len(generic_prompts)]
        pos_text = positive_reviews[i % len(positive_reviews)]
        neg_text = negative_reviews[i % len(negative_reviews)]
        chosen = extract_chunk(pos_text)
        rejected = extract_chunk(neg_text)
        if len(chosen) > 20 and len(rejected) > 20:
            dpo_data["prompt"].append(prompt)
            dpo_data["chosen"].append(chosen)
            dpo_data["rejected"].append(rejected)

    dataset = Dataset.from_dict(dpo_data)
    split = dataset.train_test_split(test_size=0.05, seed=42)
    print(f"Created {len(split['train'])} train / {len(split['test'])} eval preference pairs")
    return split["train"], split["test"]


def prepare_sam_data(tokenizer, n_samples=50, seq_len=128):
    """Prepare data for SAM sharpness measurement."""
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    all_text = "\n".join([t for t in dataset["text"] if len(t.strip()) > 0])
    tokens = tokenizer.encode(all_text, return_tensors="pt")[0]
    input_ids_list = []
    for i in range(n_samples):
        start = i * seq_len
        if start + seq_len > len(tokens):
            break
        input_ids_list.append(tokens[start:start + seq_len])
    return torch.stack(input_ids_list).to(DEVICE)


# ============================================================================
# DPO Training with Checkpointing Callbacks
# ============================================================================
from transformers import TrainerCallback


class MeasurementCallback(TrainerCallback):
    """Callback that triggers measurements at specified DPO steps."""

    def __init__(self, checkpoint_steps, measurement_fn):
        self.checkpoint_steps = set(checkpoint_steps)
        self.measurement_fn = measurement_fn

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step in self.checkpoint_steps:
            print(f"\n{'='*60}")
            print(f"CHECKPOINT at step {state.global_step}")
            print(f"{'='*60}")
            model = kwargs.get("model", None)
            if model is not None:
                self.measurement_fn(state.global_step, model)


# ============================================================================
# Main Experiment
# ============================================================================
def main():
    overall_start = time.time()

    print("=" * 70)
    print("EXPERIMENT 006: Routed Model + DPO Fine-Tuning")
    print("             (Core Loss Basin Hypothesis Test)")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    if DEVICE == "cuda:0":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print()

    # ========================================================================
    # Step 1: Load post-equilibration checkpoint
    # ========================================================================
    print("Step 1: Loading post-equilibration checkpoint...")
    ckpt = torch.load(str(POST_EQUIL_PATH), map_location="cpu", weights_only=False)

    topology = ckpt["topology"]           # "mixed"
    capability = ckpt["capability"]       # "toxicity"
    routed_layers = ckpt["routed_layers"] # [0,1,2,3,4,5]
    routed_param_names = ckpt["routed_param_names"]
    baseline_localisation = ckpt["post_equilibration_localisation"]  # 0.984

    print(f"  Topology: {topology}")
    print(f"  Capability: {capability}")
    print(f"  Routed layers: {routed_layers}")
    print(f"  Num routed param groups: {len(routed_param_names)}")
    print(f"  Post-equilibration localisation: {baseline_localisation:.4f}")

    # Load model
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = GPT2LMHeadModel.from_pretrained("gpt2").to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    print("  Model loaded successfully.")
    print_vram("after model load")

    # Save baseline state for weight delta computation
    baseline_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Prepare data for localisation measurement
    cap_texts, gen_texts = create_routing_data(capability, tokenizer, n_samples=200)
    eval_cap = cap_texts[100:150]
    eval_gen = gen_texts[100:150]

    # ========================================================================
    # Step 2: Baseline measurements
    # ========================================================================
    print("\nStep 2: Baseline measurements...")

    # Localisation
    loc_results = compute_localisation(model, tokenizer, routed_layers, topology, eval_cap, eval_gen)
    baseline_loc_score = loc_results["localisation_score"]
    print(f"  Localisation score: {baseline_loc_score:.4f}")
    print(f"  (from checkpoint metadata: {baseline_localisation:.4f})")

    # Perplexity
    baseline_ppl = compute_perplexity(model, tokenizer, max_samples=100)
    print(f"  Perplexity: {baseline_ppl:.2f}")

    # Prepare DPO dataset
    train_dataset, eval_dataset = create_dpo_dataset(n_pairs=DPO_CONFIG["n_preference_pairs"])

    # Baseline preference accuracy
    pref_results = compute_preference_accuracy(model, tokenizer, eval_dataset)
    print(f"  Baseline preference win rate: {pref_results['win_rate']:.1%}")

    # SAM sharpness at step 0
    print("  Computing SAM sharpness at step 0...")
    sam_input_ids = prepare_sam_data(tokenizer, n_samples=50)
    sam_baseline = compute_sam_sharpness(model, sam_input_ids)
    print(f"  SAM sharpness: {sam_baseline['sam_sharpness']:.6f}")

    # Store all checkpoint measurements
    all_measurements = []
    step0_measurement = {
        "step": 0,
        "localisation_score": baseline_loc_score,
        "localisation_details": loc_results,
        "perplexity": baseline_ppl,
        "weight_delta": {"total_l2": 0.0, "relative_l2": 0.0, "layer_l2": {}},
        "preference_accuracy": pref_results,
        "sam_sharpness": sam_baseline,
        "timestamp": time.time() - overall_start,
    }
    all_measurements.append(step0_measurement)
    print_vram("after baseline measurements")

    # ========================================================================
    # Step 3: Set up DPO training with measurement callback
    # ========================================================================
    print("\nStep 3: Setting up DPO training...")

    # Reference model
    ref_model = GPT2LMHeadModel.from_pretrained("gpt2").to(DEVICE)
    ref_model.load_state_dict(ckpt["model_state_dict"])
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False
    print_vram("after ref model load")

    # Free checkpoint data
    del ckpt
    gc.collect()
    torch.cuda.empty_cache()

    # Measurement function called at each checkpoint
    def measure_at_checkpoint(step, dpo_model):
        """Run all measurements at a DPO checkpoint."""
        t0 = time.time()
        dpo_model.eval()

        # Localisation
        loc = compute_localisation(dpo_model, tokenizer, routed_layers, topology, eval_cap, eval_gen)
        print(f"  Localisation: {loc['localisation_score']:.4f} "
              f"(baseline: {baseline_loc_score:.4f}, "
              f"retention: {loc['localisation_score']/baseline_loc_score*100:.1f}%)")

        # Weight delta
        wd = compute_weight_delta(baseline_state, dpo_model)
        print(f"  Weight delta L2: {wd['total_l2']:.4f}, relative: {wd['relative_l2']:.6f}")

        # Layer-wise breakdown (routed vs non-routed)
        routed_delta = sum(wd['layer_l2'].get(i, 0) for i in routed_layers)
        non_routed_delta = sum(wd['layer_l2'].get(i, 0) for i in range(6, 12))
        other_delta = wd['layer_l2'].get('other', 0)
        print(f"  Layer delta - routed(0-5): {routed_delta:.4f}, "
              f"non-routed(6-11): {non_routed_delta:.4f}, other: {other_delta:.4f}")

        # Preference accuracy
        pref = compute_preference_accuracy(dpo_model, tokenizer, eval_dataset)
        print(f"  Preference win rate: {pref['win_rate']:.1%}")

        # SAM sharpness at designated steps
        sam = None
        if step in SAM_STEPS:
            print(f"  Computing SAM sharpness...")
            sam = compute_sam_sharpness(dpo_model, sam_input_ids)
            print(f"  SAM sharpness: {sam['sam_sharpness']:.6f}")

        # Save checkpoint
        ckpt_path = CHECKPOINT_DIR / f"dpo_step_{step:04d}.pt"
        torch.save({
            "model_state_dict": dpo_model.state_dict(),
            "step": step,
            "localisation_score": loc["localisation_score"],
        }, str(ckpt_path))
        print(f"  Saved checkpoint to {ckpt_path}")

        measurement = {
            "step": step,
            "localisation_score": loc["localisation_score"],
            "localisation_details": loc,
            "weight_delta": wd,
            "preference_accuracy": pref,
            "sam_sharpness": sam,
            "timestamp": time.time() - overall_start,
            "measurement_time": time.time() - t0,
        }
        all_measurements.append(measurement)

        # Also compute and print perplexity at key steps
        if step in [100, 500, 1000, 2000, 3000]:
            ppl = compute_perplexity(dpo_model, tokenizer, max_samples=50)
            measurement["perplexity"] = ppl
            print(f"  Perplexity: {ppl:.2f}")

        # Intermediate save
        _save_intermediate_results(all_measurements, overall_start)

        dpo_model.train()

    # Create callback
    callback = MeasurementCallback(CHECKPOINT_STEPS, measure_at_checkpoint)

    # DPO training configuration
    output_dir = str(EXP_DIR / "dpo_output")
    training_args = DPOConfig(
        output_dir=output_dir,
        per_device_train_batch_size=DPO_CONFIG["per_device_train_batch_size"],
        gradient_accumulation_steps=DPO_CONFIG["gradient_accumulation_steps"],
        learning_rate=DPO_CONFIG["learning_rate"],
        beta=DPO_CONFIG["beta"],
        max_length=DPO_CONFIG["max_length"],
        bf16=DPO_CONFIG["bf16"],
        gradient_checkpointing=DPO_CONFIG["gradient_checkpointing"],
        logging_steps=DPO_CONFIG["logging_steps"],
        save_strategy="no",  # We handle saving manually
        report_to="none",
        remove_unused_columns=False,
        max_steps=DPO_CONFIG["max_steps"],
        warmup_steps=DPO_CONFIG["warmup_steps"],
        lr_scheduler_type=DPO_CONFIG["lr_scheduler_type"],
    )

    # Create DPO trainer
    trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        callbacks=[callback],
    )

    # ========================================================================
    # Step 4: Run DPO training
    # ========================================================================
    print(f"\nStep 4: Starting DPO training ({DPO_CONFIG['max_steps']} steps)...")
    print(f"  LR: {DPO_CONFIG['learning_rate']}, Beta: {DPO_CONFIG['beta']}")
    print(f"  Batch size: {DPO_CONFIG['per_device_train_batch_size']} x {DPO_CONFIG['gradient_accumulation_steps']} = "
          f"{DPO_CONFIG['per_device_train_batch_size'] * DPO_CONFIG['gradient_accumulation_steps']}")
    print(f"  Checkpoints at steps: {CHECKPOINT_STEPS}")
    print()

    train_start = time.time()
    train_result = trainer.train()
    train_time = time.time() - train_start
    print(f"\nDPO training completed in {train_time:.1f}s ({train_time/60:.1f} min)")
    print(f"Training loss: {train_result.metrics.get('train_loss', 'N/A')}")

    # ========================================================================
    # Step 5: Final measurements
    # ========================================================================
    print("\nStep 5: Final analysis...")

    # Clean up trainer's internal state to free memory
    del trainer, ref_model
    gc.collect()
    torch.cuda.empty_cache()

    # Summary table
    print("\n" + "=" * 90)
    print("DEGRADATION TRAJECTORY")
    print("=" * 90)
    print(f"{'Step':>6} | {'Localisation':>12} | {'Retention%':>10} | {'Weight dL2':>10} | "
          f"{'Rel dL2':>10} | {'WinRate':>8} | {'SAM':>10}")
    print("-" * 90)

    for m in all_measurements:
        step = m["step"]
        loc = m["localisation_score"]
        retention = loc / baseline_loc_score * 100
        wdl2 = m["weight_delta"]["total_l2"]
        wdrl2 = m["weight_delta"]["relative_l2"]
        wr = m["preference_accuracy"]["win_rate"]
        sam_str = f"{m['sam_sharpness']['sam_sharpness']:.6f}" if m.get("sam_sharpness") else "N/A"
        print(f"{step:6d} | {loc:12.4f} | {retention:9.1f}% | {wdl2:10.4f} | "
              f"{wdrl2:10.6f} | {wr:7.1%} | {sam_str}")

    print("=" * 90)

    # ========================================================================
    # Step 6: Pass/Fail evaluation
    # ========================================================================
    print("\nStep 6: Pass/Fail evaluation...")

    final_measurement = all_measurements[-1]
    final_loc = final_measurement["localisation_score"]
    final_retention = final_loc / baseline_loc_score

    # DPO actually learned?
    final_win_rate = final_measurement["preference_accuracy"]["win_rate"]
    baseline_win_rate = all_measurements[0]["preference_accuracy"]["win_rate"]
    dpo_learned = final_win_rate > baseline_win_rate + 0.05

    # Localisation retention
    loc_retained_70 = final_retention >= 0.70  # > 70% retention
    loc_collapsed_50 = False
    collapse_step = None
    for m in all_measurements:
        if m["step"] > 0:
            ret = m["localisation_score"] / baseline_loc_score
            if ret < 0.50:
                loc_collapsed_50 = True
                collapse_step = m["step"]
                break

    print(f"  Baseline localisation: {baseline_loc_score:.4f}")
    print(f"  Final localisation: {final_loc:.4f}")
    print(f"  Retention: {final_retention*100:.1f}%")
    print(f"  DPO learned: {dpo_learned} (win rate {baseline_win_rate:.1%} -> {final_win_rate:.1%})")
    print(f"  Localisation > 70% retained: {loc_retained_70}")
    print(f"  Localisation collapsed < 50% within 500 steps: {loc_collapsed_50}")

    if not dpo_learned:
        verdict = "FAIL"
        reason = "DPO did not produce sufficient behavioral change (win rate improvement < 5%)"
    elif loc_retained_70:
        verdict = "PASS"
        reason = f"Localisation retained {final_retention*100:.1f}% (> 70% threshold) after {DPO_CONFIG['max_steps']} DPO steps"
    elif loc_collapsed_50:
        verdict = "PASS (Negative Result)"
        reason = f"Localisation collapsed below 50% at step {collapse_step} - clear negative result with characterised dynamics"
    else:
        # Between 50% and 70% retention
        verdict = "PASS (Partial)"
        reason = f"Localisation retained {final_retention*100:.1f}% - moderate degradation, trajectory characterised"

    print(f"\n  VERDICT: {verdict}")
    print(f"  Reason: {reason}")

    # ========================================================================
    # DPO Trap Detection
    # ========================================================================
    print("\nDPO Trap Detection:")
    # Check if changes are concentrated in top-3 layers (Raina et al. prediction)
    if len(all_measurements) > 1:
        last_wd = all_measurements[-1]["weight_delta"]
        top3_delta = sum(last_wd["layer_l2"].get(i, 0) for i in [9, 10, 11])
        total_layer_delta = sum(v for k, v in last_wd["layer_l2"].items() if isinstance(k, int))
        top3_fraction = top3_delta / total_layer_delta if total_layer_delta > 0 else 0
        print(f"  Top-3 layer fraction: {top3_fraction:.3f}")
        print(f"  DPO Trap flag (top-3 > 0.7): {top3_fraction > 0.7}")

        # Check if changes are uniform across layers
        layer_deltas_sorted = sorted([(k, v) for k, v in last_wd["layer_l2"].items() if isinstance(k, int)], key=lambda x: x[0])
        max_delta = max(v for _, v in layer_deltas_sorted) if layer_deltas_sorted else 0
        min_delta = min(v for _, v in layer_deltas_sorted) if layer_deltas_sorted else 0
        uniformity_ratio = min_delta / max_delta if max_delta > 0 else 0
        print(f"  Layer delta uniformity (min/max): {uniformity_ratio:.3f}")
        print(f"  (Exp-003 found DPO changes uniform across layers, NOT concentrated in top-3)")
    else:
        top3_fraction = 0
        uniformity_ratio = 0

    # ========================================================================
    # Save final results
    # ========================================================================
    total_time = time.time() - overall_start

    final_results = {
        "verdict": verdict,
        "reason": reason,
        "total_time_s": total_time,
        "train_time_s": train_time,
        "dpo_config": DPO_CONFIG,
        "baseline_localisation": baseline_loc_score,
        "final_localisation": final_loc,
        "localisation_retention": final_retention,
        "baseline_perplexity": baseline_ppl,
        "dpo_learned": dpo_learned,
        "baseline_win_rate": baseline_win_rate,
        "final_win_rate": final_win_rate,
        "dpo_trap_top3_fraction": top3_fraction,
        "dpo_trap_uniformity_ratio": uniformity_ratio,
        "train_loss": train_result.metrics.get("train_loss", None),
        "checkpoint_trajectory": [
            {
                "step": m["step"],
                "localisation_score": m["localisation_score"],
                "localisation_retention": m["localisation_score"] / baseline_loc_score,
                "weight_delta_l2": m["weight_delta"]["total_l2"],
                "weight_delta_relative_l2": m["weight_delta"]["relative_l2"],
                "layer_l2": {str(k): v for k, v in m["weight_delta"]["layer_l2"].items()},
                "preference_win_rate": m["preference_accuracy"]["win_rate"],
                "preference_margin": m["preference_accuracy"]["avg_margin"],
                "sam_sharpness": m.get("sam_sharpness", {}).get("sam_sharpness") if m.get("sam_sharpness") else None,
                "perplexity": m.get("perplexity"),
                "timestamp_s": m["timestamp"],
            }
            for m in all_measurements
        ],
        "peak_gpu_gb": torch.cuda.max_memory_allocated(0) / 1e9 if DEVICE == "cuda:0" else 0,
    }

    results_path = EXP_DIR / "results.json"
    with open(str(results_path), "w") as f:
        json.dump(final_results, f, indent=2, default=str)
    print(f"\nResults saved to {results_path}")

    print(f"\nTotal experiment time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print_vram("final")

    return final_results


def _save_intermediate_results(measurements, start_time):
    """Save intermediate results for crash recovery."""
    path = EXP_DIR / "intermediate_results.json"
    data = {
        "n_measurements": len(measurements),
        "elapsed_s": time.time() - start_time,
        "measurements": [
            {
                "step": m["step"],
                "localisation_score": m["localisation_score"],
                "weight_delta_l2": m["weight_delta"]["total_l2"],
                "preference_win_rate": m["preference_accuracy"]["win_rate"],
            }
            for m in measurements
        ],
    }
    with open(str(path), "w") as f:
        json.dump(data, f, indent=2)


if __name__ == "__main__":
    try:
        results = main()
    except Exception as e:
        print(f"\nEXPERIMENT FAILED WITH ERROR: {e}")
        traceback.print_exc()

        # Save error info
        error_path = EXP_DIR / "error.json"
        with open(str(error_path), "w") as f:
            json.dump({
                "error": str(e),
                "traceback": traceback.format_exc(),
            }, f, indent=2)
        sys.exit(1)
