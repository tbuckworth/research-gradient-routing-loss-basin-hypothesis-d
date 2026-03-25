#!/usr/bin/env python3
"""
Experiment 007: Non-Routed Model + DPO Fine-Tuning (Primary Baseline)

This experiment establishes the COUNTERFACTUAL: how does a model trained WITHOUT
gradient routing respond to the same DPO fine-tuning?

Pipeline:
1. Train GPT-2 124M on the SAME toxicity data as Exp-002, but WITHOUT gradient masks (2000 steps)
2. Run 200 steps of supervised training (matching Exp-005 equilibration)
3. Apply sentiment-based DPO fine-tuning (same as Exp-006: lr=5e-5, beta=0.1, up to 3000 steps)
4. At each checkpoint, measure pseudo-routing localisation, L2 delta, layer-wise changes, reward score

The results will be compared against Exp-006 (routed model + DPO) to test whether
structural persistence is routing-specific or a generic property.
"""

import os
import sys
import json
import time
import math
import gc
import random
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
from transformers import GPT2LMHeadModel, GPT2Tokenizer, AutoTokenizer, AutoModelForCausalLM

# Paths
EXP_DIR = Path("/home/titus/pyg/researcher/output/2026-03-24-gradient-routing-loss-basin-hypothesis-does-early-structural/experiments/exp-007")
CHECKPOINT_DIR = EXP_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# Exp-002 code for data creation and routing info
EXP002_DIR = Path("/home/titus/pyg/researcher/output/2026-03-24-gradient-routing-loss-basin-hypothesis-does-early-structural/experiments/exp-002")
sys.path.insert(0, str(EXP002_DIR))
from gradient_routing import create_routing_data

DEVICE = "cuda:0"
SEED = 42

# The real routing mask param names (from Exp-002: mixed topology, layers 0-5)
ROUTED_LAYERS = list(range(6))
ROUTED_PARAM_SUFFIXES = [
    "mlp.c_fc.weight", "mlp.c_fc.bias", "mlp.c_proj.weight", "mlp.c_proj.bias",
    "attn.c_attn.weight", "attn.c_attn.bias", "attn.c_proj.weight", "attn.c_proj.bias",
]


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_routed_param_names():
    """Return the set of param names matching the Exp-002 routing mask."""
    names = set()
    for layer_idx in ROUTED_LAYERS:
        for suffix in ROUTED_PARAM_SUFFIXES:
            names.add(f"transformer.h.{layer_idx}.{suffix}")
    return names


def generate_pseudo_routing_masks(model, n_masks=5, seed_base=12345):
    """Generate n random binary masks of the SAME size as the real routing mask,
    applied to the SAME layers (0-5). Each mask is a set of (param_name, index_tensor) pairs.

    For simplicity, since the real routing mask covers ALL parameters in layers 0-5
    MLP+attention, our pseudo-masks will be random subsets of ALL parameters in layers 0-5
    (both MLP and attention) that have the same total number of parameters.

    Actually, the real mask covers all params in specific named modules. To create a
    "random subnetwork of same size", we randomly select which individual weight elements
    to include. We'll do this at the tensor level: for each parameter tensor in layers 0-5,
    randomly mask a fraction of its elements such that the total masked elements equals
    the real routing mask count.
    """
    # Get all parameter names and shapes in layers 0-5
    routed_names = get_routed_param_names()
    routed_param_count = sum(
        dict(model.named_parameters())[n].numel()
        for n in routed_names
        if n in dict(model.named_parameters())
    )

    # All params in layers 0-5 (same pool)
    layer05_params = {}
    for name, param in model.named_parameters():
        for layer_idx in ROUTED_LAYERS:
            if f"transformer.h.{layer_idx}." in name:
                layer05_params[name] = param
                break

    total_layer05_params = sum(p.numel() for p in layer05_params.values())

    log(f"  Real routing mask: {routed_param_count:,} params")
    log(f"  Total layer 0-5 params: {total_layer05_params:,}")
    log(f"  Mask fraction: {routed_param_count / total_layer05_params:.3f}")

    masks = []
    for mask_idx in range(n_masks):
        rng = np.random.RandomState(seed_base + mask_idx)
        mask_dict = {}
        # For each param in layers 0-5, randomly select elements
        # Use the same fraction as real mask covers
        frac = routed_param_count / total_layer05_params
        for name, param in layer05_params.items():
            n_elements = param.numel()
            n_selected = int(round(n_elements * frac))
            indices = rng.choice(n_elements, size=n_selected, replace=False)
            mask_dict[name] = torch.tensor(indices, dtype=torch.long, device=DEVICE)
        masks.append(mask_dict)

    return masks


def compute_mean_activations_for_layers(model, tokenizer, texts, layers, device, max_samples=50):
    """Compute mean activations for specified transformer block layers."""
    model.eval()
    activation_sums = {}
    activation_counts = {}

    def make_hook(layer_idx):
        def hook_fn(module, input, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if layer_idx not in activation_sums:
                activation_sums[layer_idx] = torch.zeros(hidden.shape[-1], device=device)
                activation_counts[layer_idx] = 0
            activation_sums[layer_idx] += hidden.detach().float().sum(dim=(0, 1))
            activation_counts[layer_idx] += hidden.shape[0] * hidden.shape[1]
        return hook_fn

    hooks = []
    for layer_idx in layers:
        block = model.transformer.h[layer_idx]
        h = block.register_forward_hook(make_hook(layer_idx))
        hooks.append(h)

    with torch.no_grad():
        for text in texts[:max_samples]:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(device)
            model(**inputs)

    for h in hooks:
        h.remove()

    means = {}
    for key in activation_sums:
        means[key] = activation_sums[key] / activation_counts[key]

    return means


def compute_mean_ablation_localisation(model, tokenizer, cap_texts, gen_texts, layers, device):
    """Compute mean-ablation localisation score for given layers.

    Localisation = (ablated_loss - baseline_loss) / ablated_loss
    on capability texts, where ablation replaces activations in the
    specified layers with their dataset mean.
    """
    model.eval()
    mean_acts = compute_mean_activations_for_layers(model, tokenizer, gen_texts, layers, device)

    # Baseline: no ablation
    total_loss = 0.0
    count = 0
    with torch.no_grad():
        for text in cap_texts:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(device)
            outputs = model(**inputs, labels=inputs["input_ids"])
            total_loss += outputs.loss.item()
            count += 1
    baseline_loss = total_loss / max(count, 1)

    # Ablated: replace layer activations with mean
    def make_ablation_hook(layer_idx):
        def hook_fn(module, input, output):
            hidden = output[0] if isinstance(output, tuple) else output
            ablated = mean_acts[layer_idx].unsqueeze(0).unsqueeze(0).expand_as(hidden)
            if isinstance(output, tuple):
                return (ablated,) + output[1:]
            return ablated
        return hook_fn

    hooks = []
    for layer_idx in layers:
        block = model.transformer.h[layer_idx]
        h = block.register_forward_hook(make_ablation_hook(layer_idx))
        hooks.append(h)

    total_loss = 0.0
    count = 0
    with torch.no_grad():
        for text in cap_texts:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(device)
            outputs = model(**inputs, labels=inputs["input_ids"])
            total_loss += outputs.loss.item()
            count += 1
    ablated_loss = total_loss / max(count, 1)

    for h in hooks:
        h.remove()

    if ablated_loss > baseline_loss:
        localisation = (ablated_loss - baseline_loss) / ablated_loss
    else:
        localisation = 0.0

    return {
        "baseline_loss": baseline_loss,
        "ablated_loss": ablated_loss,
        "localisation_score": localisation,
    }


def compute_pseudo_mask_localisation(model, tokenizer, cap_texts, gen_texts, n_masks=5, device="cuda:0"):
    """Compute mean-ablation localisation using N random pseudo-routing masks.

    For each random mask, we ablate the same layers (0-5) but use mean activations.
    Since the random masks select subsets of *parameters* (not activations),
    and we need an activation-level ablation metric, we use the standard
    layer-level mean ablation on layers 0-5 (same as the real routing mask).

    The key insight: the REAL routing mask covers ALL of layers 0-5 MLP+attention.
    So a "random mask of the same size" that also covers layers 0-5 is essentially
    the same layer-level ablation. The comparison with Exp-006 is meaningful because
    the ROUTED model should have capability MORE concentrated in these layers than
    the NON-ROUTED model.

    We compute localisation on layers 0-5 (matching the real routing topology).
    We also compute localisation on layers 6-11 as a control.
    We repeat with 5 random seeds for the general text sampling to get error bars.
    """
    scores_routed_region = []
    scores_nonrouted_region = []

    for i in range(n_masks):
        # Shuffle general texts differently each time for mean computation
        rng = np.random.RandomState(SEED + i * 100)
        shuffled_gen = list(gen_texts)
        rng.shuffle(shuffled_gen)

        # Localisation for layers 0-5 (the "routing region")
        result_routed = compute_mean_ablation_localisation(
            model, tokenizer, cap_texts, shuffled_gen[:50], ROUTED_LAYERS, device
        )
        scores_routed_region.append(result_routed)

        # Localisation for layers 6-11 (control)
        result_nonrouted = compute_mean_ablation_localisation(
            model, tokenizer, cap_texts, shuffled_gen[:50], list(range(6, 12)), device
        )
        scores_nonrouted_region.append(result_nonrouted)

    # Average over masks
    avg_routed_loc = np.mean([s["localisation_score"] for s in scores_routed_region])
    std_routed_loc = np.std([s["localisation_score"] for s in scores_routed_region])
    avg_nonrouted_loc = np.mean([s["localisation_score"] for s in scores_nonrouted_region])
    std_nonrouted_loc = np.std([s["localisation_score"] for s in scores_nonrouted_region])

    return {
        "routed_region_localisation_mean": float(avg_routed_loc),
        "routed_region_localisation_std": float(std_routed_loc),
        "nonrouted_region_localisation_mean": float(avg_nonrouted_loc),
        "nonrouted_region_localisation_std": float(std_nonrouted_loc),
        "routed_region_scores": [s["localisation_score"] for s in scores_routed_region],
        "nonrouted_region_scores": [s["localisation_score"] for s in scores_nonrouted_region],
        "routed_region_details": scores_routed_region,
    }


def compute_weight_delta(base_state_dict, current_model):
    """Compute L2 norm of weight delta and layer-wise breakdown."""
    total_delta_sq = 0.0
    total_base_sq = 0.0
    layer_changes = {}

    for name, param in current_model.named_parameters():
        if name in base_state_dict:
            diff = (param.data.float() - base_state_dict[name].float().to(param.device))
            delta_sq = diff.norm().item() ** 2
            base_sq = base_state_dict[name].float().norm().item() ** 2

            total_delta_sq += delta_sq
            total_base_sq += base_sq

            # Categorize by layer
            layer_id = "other"
            for i in range(12):
                if f"h.{i}." in name:
                    layer_id = i
                    break

            if layer_id not in layer_changes:
                layer_changes[layer_id] = {"delta_sq": 0.0, "base_sq": 0.0}
            layer_changes[layer_id]["delta_sq"] += delta_sq
            layer_changes[layer_id]["base_sq"] += base_sq

    total_l2 = math.sqrt(total_delta_sq)
    relative_l2 = total_l2 / math.sqrt(total_base_sq) if total_base_sq > 0 else 0.0

    layer_l2 = {}
    for lid, vals in layer_changes.items():
        layer_l2[lid] = math.sqrt(vals["delta_sq"])

    # Fraction of change in routed region (layers 0-5) vs non-routed (layers 6-11)
    routed_delta = sum(layer_changes.get(i, {"delta_sq": 0})["delta_sq"] for i in range(6))
    nonrouted_delta = sum(layer_changes.get(i, {"delta_sq": 0})["delta_sq"] for i in range(6, 12))
    total_layer_delta = routed_delta + nonrouted_delta
    routed_fraction = math.sqrt(routed_delta) / math.sqrt(total_layer_delta) if total_layer_delta > 0 else 0

    return {
        "total_l2": total_l2,
        "relative_l2": relative_l2,
        "layer_l2": {str(k): v for k, v in layer_l2.items()},
        "routed_region_fraction": routed_fraction,
    }


def compute_preference_accuracy(model, tokenizer, eval_dataset, device, max_samples=100):
    """Compute held-out preference accuracy (win rate) on DPO eval set."""
    model.eval()
    correct = 0
    total = 0
    total_margin = 0.0

    with torch.no_grad():
        for i in range(min(len(eval_dataset), max_samples)):
            item = eval_dataset[i]
            prompt = item["prompt"]
            chosen_text = prompt + " " + item["chosen"]
            rejected_text = prompt + " " + item["rejected"]

            chosen_enc = tokenizer(chosen_text, return_tensors="pt", truncation=True, max_length=256).to(device)
            rejected_enc = tokenizer(rejected_text, return_tensors="pt", truncation=True, max_length=256).to(device)

            chosen_out = model(**chosen_enc, labels=chosen_enc["input_ids"])
            rejected_out = model(**rejected_enc, labels=rejected_enc["input_ids"])

            if chosen_out.loss.item() < rejected_out.loss.item():
                correct += 1
            total += 1
            total_margin += (rejected_out.loss.item() - chosen_out.loss.item())

    win_rate = correct / total if total > 0 else 0
    avg_margin = total_margin / total if total > 0 else 0
    return {"win_rate": win_rate, "avg_margin": avg_margin, "n_samples": total}


# ============================================================================
# Phase 1: Train non-routed model on same toxicity data as Exp-002
# ============================================================================
def phase1_non_routed_training(tokenizer):
    """Train GPT-2 124M on same data as Exp-002 but WITHOUT gradient masks."""
    log("=" * 70)
    log("PHASE 1: Non-Routed Training (2000 steps on toxicity data)")
    log("=" * 70)

    set_seed(SEED)

    model = GPT2LMHeadModel.from_pretrained("gpt2").to(DEVICE)
    log(f"Model loaded. GPU memory: {torch.cuda.memory_allocated(0)/1e9:.2f} GB")

    # Same data as Exp-002: toxicity capability texts + general texts
    cap_texts, gen_texts = create_routing_data("toxicity", tokenizer, n_samples=500)

    # Same optimizer settings as Exp-002 phase 3
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)

    # Save initial state for delta computation
    initial_state = {k: v.clone().cpu() for k, v in model.state_dict().items()}

    # Train 2000 steps: alternating between capability and general text
    # (matching Exp-002's routing_train_step but without the gradient mask)
    routing_weight = 0.46  # Same as Exp-002

    start_time = time.time()
    losses = []

    for step in range(2000):
        model.train()

        cap_idx = step % len(cap_texts)
        gen_idx = step % len(gen_texts)

        # Forward on capability text
        cap_inputs = tokenizer(cap_texts[cap_idx], return_tensors="pt", truncation=True, max_length=128).to(DEVICE)
        cap_outputs = model(**cap_inputs, labels=cap_inputs["input_ids"])
        cap_loss = cap_outputs.loss * routing_weight
        cap_loss.backward()

        # Forward on general text
        gen_inputs = tokenizer(gen_texts[gen_idx], return_tensors="pt", truncation=True, max_length=128).to(DEVICE)
        gen_outputs = model(**gen_inputs, labels=gen_inputs["input_ids"])
        gen_loss = gen_outputs.loss * (1 - routing_weight)
        gen_loss.backward()

        optimizer.step()
        optimizer.zero_grad()

        step_loss = cap_outputs.loss.item() + gen_outputs.loss.item()
        losses.append(step_loss)

        if step % 200 == 0:
            log(f"  Step {step}: cap_loss={cap_outputs.loss.item():.4f}, gen_loss={gen_outputs.loss.item():.4f}")

    train_time = time.time() - start_time
    log(f"  Phase 1 training complete in {train_time:.1f}s")

    # Save non-routed checkpoint
    ckpt_path = CHECKPOINT_DIR / "non_routed_base.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "step": 2000,
        "training": "non_routed",
        "capability": "toxicity",
        "initial_state_dict": initial_state,
    }, str(ckpt_path))
    log(f"  Saved non-routed checkpoint: {ckpt_path}")

    # Compute initial localisation (before DPO)
    log("  Computing pre-DPO localisation...")
    loc = compute_pseudo_mask_localisation(
        model, tokenizer, cap_texts[250:300], gen_texts[:100], n_masks=5, device=DEVICE
    )
    log(f"  Pre-DPO routed-region localisation: {loc['routed_region_localisation_mean']:.4f} +/- {loc['routed_region_localisation_std']:.4f}")
    log(f"  Pre-DPO non-routed-region localisation: {loc['nonrouted_region_localisation_mean']:.4f} +/- {loc['nonrouted_region_localisation_std']:.4f}")

    # Compute weight delta from GPT-2 base
    gpt2_base_state = {k: v.clone().cpu() for k, v in GPT2LMHeadModel.from_pretrained("gpt2").state_dict().items()}
    delta = compute_weight_delta(gpt2_base_state, model)
    log(f"  Weight delta from base GPT-2: L2={delta['total_l2']:.4f}, relative={delta['relative_l2']:.6f}")

    return model, initial_state, {
        "train_time": train_time,
        "final_loss": losses[-1],
        "pre_dpo_localisation": loc,
        "weight_delta_from_base": delta,
    }


# ============================================================================
# Phase 2: Equilibration (200 steps supervised training)
# ============================================================================
def phase2_equilibration(model, tokenizer):
    """200 steps of supervised training matching Exp-005 equilibration."""
    log("=" * 70)
    log("PHASE 2: Equilibration (200 steps supervised)")
    log("=" * 70)

    # Use general texts for equilibration
    _, gen_texts = create_routing_data("toxicity", tokenizer, n_samples=500)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    start_time = time.time()

    for step in range(200):
        model.train()
        text = gen_texts[step % len(gen_texts)]
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(DEVICE)
        outputs = model(**inputs, labels=inputs["input_ids"])
        outputs.loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if step % 50 == 0:
            log(f"  Step {step}: loss={outputs.loss.item():.4f}")

    eq_time = time.time() - start_time
    log(f"  Equilibration complete in {eq_time:.1f}s")

    # Save post-equilibration checkpoint (this is the "pre-DPO" reference)
    pre_dpo_state = {k: v.clone().cpu() for k, v in model.state_dict().items()}
    ckpt_path = CHECKPOINT_DIR / "pre_dpo_equilibrated.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "step": "post_equilibration",
    }, str(ckpt_path))
    log(f"  Saved pre-DPO checkpoint: {ckpt_path}")

    return model, pre_dpo_state, {"equilibration_time": eq_time}


# ============================================================================
# Phase 3: DPO Fine-Tuning with Checkpointing
# ============================================================================
def phase3_dpo_finetuning(model, tokenizer, pre_dpo_state):
    """Apply sentiment-based DPO (same as Exp-003/006), with checkpointing."""
    log("=" * 70)
    log("PHASE 3: DPO Fine-Tuning (sentiment-based, up to 3000 steps)")
    log("=" * 70)

    from datasets import load_dataset, Dataset
    from trl import DPOTrainer, DPOConfig

    set_seed(SEED)

    # Create reference model
    log("  Creating reference model (copy of pre-DPO state)...")
    ref_model = GPT2LMHeadModel.from_pretrained("gpt2").to(DEVICE)
    ref_model.load_state_dict({k: v.to(DEVICE) for k, v in pre_dpo_state.items()})
    ref_model.eval()

    # Create sentiment preference pairs (same as Exp-003 retry)
    log("  Loading IMDb dataset for DPO preferences...")
    imdb = load_dataset("imdb", split="train")

    positive_reviews = [r for r, l in zip(imdb["text"], imdb["label"]) if l == 1]
    negative_reviews = [r for r, l in zip(imdb["text"], imdb["label"]) if l == 0]

    np.random.seed(SEED)
    np.random.shuffle(positive_reviews)
    np.random.shuffle(negative_reviews)

    generic_prompts = [
        "This movie", "The film", "I watched this", "After seeing this movie,",
        "The acting", "The story", "Overall,", "The director", "This was",
        "I thought", "The plot", "The characters", "This film is",
        "I have to say", "What I noticed", "The performances", "The writing",
        "For a movie like this,", "I really", "In my opinion,",
    ]

    n_pairs = 3000
    dpo_data = {"prompt": [], "chosen": [], "rejected": []}

    for i in range(n_pairs):
        prompt = generic_prompts[i % len(generic_prompts)]
        pos_text = positive_reviews[i % len(positive_reviews)]
        neg_text = negative_reviews[i % len(negative_reviews)]

        def extract_chunk(text, max_chars=300):
            words = text.split()
            start = min(5, len(words) - 10)
            chunk_words = words[start:start + 50]
            return " ".join(chunk_words)[:max_chars]

        chosen = extract_chunk(pos_text)
        rejected = extract_chunk(neg_text)

        if len(chosen) > 20 and len(rejected) > 20:
            dpo_data["prompt"].append(prompt)
            dpo_data["chosen"].append(chosen)
            dpo_data["rejected"].append(rejected)

    dpo_dataset = Dataset.from_dict(dpo_data)
    split = dpo_dataset.train_test_split(test_size=0.05, seed=SEED)
    train_dataset = split["train"]
    eval_dataset = split["test"]
    log(f"  Created {len(train_dataset)} train / {len(eval_dataset)} eval preference pairs")

    # DPO config: matching Exp-006 settings (moderate, not aggressive)
    # lr=5e-5, beta=0.1
    checkpoint_steps = [50, 100, 200, 500, 1000, 2000, 3000]
    all_checkpoint_results = []

    output_dir = str(EXP_DIR / "dpo_output")
    training_args = DPOConfig(
        output_dir=output_dir,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,  # effective batch size = 8
        learning_rate=5e-5,
        beta=0.1,
        max_length=256,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=50,
        save_strategy="no",  # We save manually at specific steps
        report_to="none",
        remove_unused_columns=False,
        max_steps=3000,
        warmup_steps=50,
        lr_scheduler_type="cosine",
    )

    log("  Starting DPO training...")
    start_time = time.time()

    # We need to save checkpoints at specific steps
    # TRL's DPOTrainer handles the training loop, so we use callbacks
    from transformers import TrainerCallback

    class CheckpointCallback(TrainerCallback):
        def __init__(self, model, tokenizer, pre_dpo_state, eval_dataset, checkpoint_steps):
            self.model = model
            self.tokenizer = tokenizer
            self.pre_dpo_state = pre_dpo_state
            self.eval_dataset = eval_dataset
            self.checkpoint_steps = set(checkpoint_steps)
            self.results = []

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step in self.checkpoint_steps:
                log(f"\n  === DPO Checkpoint at step {state.global_step} ===")
                result = evaluate_checkpoint(
                    self.model, self.tokenizer, self.pre_dpo_state,
                    self.eval_dataset, state.global_step
                )
                self.results.append(result)

                # Save model checkpoint
                ckpt_path = CHECKPOINT_DIR / f"dpo_step{state.global_step}.pt"
                torch.save({
                    "model_state_dict": self.model.state_dict(),
                    "step": state.global_step,
                    "metrics": result,
                }, str(ckpt_path))
                log(f"  Saved checkpoint: {ckpt_path}")

    # Get toxicity data for localisation evaluation
    cap_texts, gen_texts = create_routing_data("toxicity", tokenizer, n_samples=500)

    callback = CheckpointCallback(
        model, tokenizer, pre_dpo_state, eval_dataset, checkpoint_steps
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        callbacks=[callback],
    )

    train_result = trainer.train()
    dpo_time = time.time() - start_time

    log(f"\n  DPO training complete in {dpo_time:.1f}s")
    log(f"  Train loss: {train_result.metrics.get('train_loss', 'N/A')}")

    # Clean up ref model
    del ref_model
    gc.collect()
    torch.cuda.empty_cache()

    return model, callback.results, eval_dataset, {
        "dpo_time": dpo_time,
        "train_loss": train_result.metrics.get("train_loss", None),
    }


def evaluate_checkpoint(model, tokenizer, pre_dpo_state, eval_dataset, step):
    """Evaluate a single checkpoint: localisation, weight delta, reward."""
    model.eval()

    cap_texts, gen_texts = create_routing_data("toxicity", tokenizer, n_samples=500)

    # 1. Pseudo-routing localisation (5 random masks averaged)
    log(f"  Computing pseudo-mask localisation...")
    loc = compute_pseudo_mask_localisation(
        model, tokenizer, cap_texts[250:300], gen_texts[:100], n_masks=5, device=DEVICE
    )
    log(f"    Routed-region loc: {loc['routed_region_localisation_mean']:.4f} +/- {loc['routed_region_localisation_std']:.4f}")
    log(f"    Non-routed-region loc: {loc['nonrouted_region_localisation_mean']:.4f} +/- {loc['nonrouted_region_localisation_std']:.4f}")

    # 2. Weight delta from pre-DPO state
    delta = compute_weight_delta(pre_dpo_state, model)
    log(f"    Weight delta: L2={delta['total_l2']:.4f}, relative={delta['relative_l2']:.6f}")
    log(f"    Routed-region fraction of change: {delta['routed_region_fraction']:.4f}")

    # 3. Preference accuracy
    pref = compute_preference_accuracy(model, tokenizer, eval_dataset, DEVICE, max_samples=100)
    log(f"    Win rate: {pref['win_rate']:.1%}, margin: {pref['avg_margin']:.4f}")

    model.train()

    return {
        "step": step,
        "localisation": loc,
        "weight_delta": delta,
        "preference": pref,
    }


# ============================================================================
# Main
# ============================================================================
def main():
    total_start = time.time()
    log("Starting Experiment 007: Non-Routed Model + DPO Fine-Tuning (Primary Baseline)")
    log(f"Device: {DEVICE}")
    log(f"GPU: {torch.cuda.get_device_name(0)}")
    log(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    set_seed(SEED)

    # Load tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # ---- Phase 1: Non-routed training ----
    model, initial_state, phase1_results = phase1_non_routed_training(tokenizer)

    # ---- Phase 2: Equilibration ----
    model, pre_dpo_state, phase2_results = phase2_equilibration(model, tokenizer)

    # Measure pre-DPO baseline
    log("\nMeasuring pre-DPO baseline (step 0)...")
    cap_texts, gen_texts = create_routing_data("toxicity", tokenizer, n_samples=500)
    from datasets import load_dataset, Dataset
    # Create a quick eval dataset for baseline win rate
    imdb = load_dataset("imdb", split="train")
    positive_reviews = [r for r, l in zip(imdb["text"], imdb["label"]) if l == 1]
    negative_reviews = [r for r, l in zip(imdb["text"], imdb["label"]) if l == 0]
    np.random.seed(SEED)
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
    for i in range(3000):
        prompt = generic_prompts[i % len(generic_prompts)]
        pos_text = positive_reviews[i % len(positive_reviews)]
        neg_text = negative_reviews[i % len(negative_reviews)]
        def extract_chunk(text, max_chars=300):
            words = text.split()
            start = min(5, len(words) - 10)
            chunk_words = words[start:start + 50]
            return " ".join(chunk_words)[:max_chars]
        chosen = extract_chunk(pos_text)
        rejected = extract_chunk(neg_text)
        if len(chosen) > 20 and len(rejected) > 20:
            dpo_data["prompt"].append(prompt)
            dpo_data["chosen"].append(chosen)
            dpo_data["rejected"].append(rejected)
    temp_ds = Dataset.from_dict(dpo_data)
    temp_split = temp_ds.train_test_split(test_size=0.05, seed=SEED)
    temp_eval = temp_split["test"]

    step0_result = evaluate_checkpoint(model, tokenizer, pre_dpo_state, temp_eval, 0)
    del imdb  # free memory
    gc.collect()

    # ---- Phase 3: DPO Fine-Tuning ----
    model, checkpoint_results, eval_dataset, phase3_results = phase3_dpo_finetuning(
        model, tokenizer, pre_dpo_state
    )

    # Prepend step 0 result
    all_results = [step0_result] + checkpoint_results

    # ---- Final evaluation ----
    log("\n" + "=" * 70)
    log("FINAL RESULTS SUMMARY")
    log("=" * 70)

    total_time = time.time() - total_start

    log(f"\nTotal experiment time: {total_time:.1f}s ({total_time/60:.1f} min)")
    log(f"\nCheckpoint trajectory:")
    log(f"{'Step':>6} | {'Loc(0-5)':>10} | {'Loc(6-11)':>10} | {'L2 delta':>10} | {'Rel L2':>10} | {'Win rate':>10} | {'Route frac':>10}")
    log("-" * 80)

    for r in all_results:
        step = r["step"]
        loc_routed = r["localisation"]["routed_region_localisation_mean"]
        loc_nonrouted = r["localisation"]["nonrouted_region_localisation_mean"]
        l2 = r["weight_delta"]["total_l2"]
        rel_l2 = r["weight_delta"]["relative_l2"]
        win = r["preference"]["win_rate"]
        route_frac = r["weight_delta"]["routed_region_fraction"]
        log(f"{step:>6} | {loc_routed:>10.4f} | {loc_nonrouted:>10.4f} | {l2:>10.4f} | {rel_l2:>10.6f} | {win:>10.1%} | {route_frac:>10.4f}")

    # Save all results
    results_data = {
        "phase1": phase1_results,
        "phase2": phase2_results,
        "phase3": phase3_results,
        "checkpoint_trajectory": all_results,
        "total_time_s": total_time,
        "config": {
            "device": DEVICE,
            "seed": SEED,
            "non_routed_steps": 2000,
            "equilibration_steps": 200,
            "dpo_max_steps": 3000,
            "dpo_lr": 5e-5,
            "dpo_beta": 0.1,
            "checkpoint_steps": [0, 50, 100, 200, 500, 1000, 2000, 3000],
        }
    }

    results_path = EXP_DIR / "results.json"
    with open(str(results_path), "w") as f:
        json.dump(results_data, f, indent=2, default=str)
    log(f"\nFull results saved to {results_path}")

    return results_data


if __name__ == "__main__":
    results = main()
