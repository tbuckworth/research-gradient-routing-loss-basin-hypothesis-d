#!/usr/bin/env python3
"""
Experiment 005: Equilibration Control

Tests whether removing gradient masks causes structural degradation
before any RL fine-tuning. This is the critical control experiment
that establishes the post-equilibration checkpoint as the correct
baseline for Experiments 6-8.

Protocol:
1. Load routed checkpoint from Exp-002 (localisation ~0.982)
2. Record baseline mean-ablation localisation score
3. Remove gradient masks entirely (no backward hooks)
4. Run 200 steps of unmasked supervised training on the SAME data used during routing
5. At checkpoints (0, 10, 20, 50, 100, 150, 200), measure:
   - Mean-ablation localisation score (primary)
   - L2 norm of weight delta from routed checkpoint
   - Per-layer parameter change distribution
   - Gradient norms in previously-masked parameters (gradient shock)
6. Save post-equilibration checkpoint

Pass: localisation degrades < 15% (stays above ~0.835)
Fail: localisation degrades > 25% (drops below ~0.737)
"""

import os
import sys
import json
import time
import copy
import gc
from datetime import datetime
from collections import defaultdict

import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# Paths
BASE_DIR = "/home/titus/pyg/researcher/output/2026-03-24-gradient-routing-loss-basin-hypothesis-does-early-structural"
EXP002_DIR = os.path.join(BASE_DIR, "experiments/exp-002")
EXP005_DIR = os.path.join(BASE_DIR, "experiments/exp-005")
CHECKPOINT_DIR = os.path.join(EXP005_DIR, "checkpoints")
ROUTED_CKPT = os.path.join(EXP002_DIR, "checkpoints/best_routed_model.pt")

# Add exp-002 to path for gradient_routing module
sys.path.insert(0, EXP002_DIR)
from gradient_routing import GradientRouter, MeanAblationEvaluator, create_routing_data

DEVICE = "cuda:0"
EVAL_CHECKPOINTS = [0, 10, 20, 50, 100, 150, 200]
MAX_STEPS = 200
LR = 5e-5  # Same LR used during routing training


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def compute_weight_delta_l2(model, reference_state_dict):
    """Compute L2 norm of weight delta from reference checkpoint."""
    total_l2 = 0.0
    for name, param in model.named_parameters():
        if name in reference_state_dict:
            delta = (param.data - reference_state_dict[name].to(param.device)).float()
            total_l2 += delta.pow(2).sum().item()
    return total_l2 ** 0.5


def compute_per_layer_deltas(model, reference_state_dict, routed_param_names):
    """Compute per-layer L2 delta, split by routed vs non-routed."""
    layer_deltas = defaultdict(lambda: {"routed_l2": 0.0, "non_routed_l2": 0.0,
                                         "routed_count": 0, "non_routed_count": 0})
    other_delta = {"l2": 0.0, "count": 0}

    for name, param in model.named_parameters():
        if name not in reference_state_dict:
            continue
        delta = (param.data - reference_state_dict[name].to(param.device)).float()
        l2 = delta.pow(2).sum().item()

        # Extract layer index
        parts = name.split(".")
        if len(parts) >= 3 and parts[0] == "transformer" and parts[1] == "h":
            layer_idx = int(parts[2])
            if name in routed_param_names:
                layer_deltas[layer_idx]["routed_l2"] += l2
                layer_deltas[layer_idx]["routed_count"] += param.numel()
            else:
                layer_deltas[layer_idx]["non_routed_l2"] += l2
                layer_deltas[layer_idx]["non_routed_count"] += param.numel()
        else:
            other_delta["l2"] += l2
            other_delta["count"] += param.numel()

    # Convert to sqrt for L2 norms and compute per-param averages
    result = {}
    for layer_idx in sorted(layer_deltas.keys()):
        d = layer_deltas[layer_idx]
        result[layer_idx] = {
            "routed_l2": d["routed_l2"] ** 0.5,
            "non_routed_l2": d["non_routed_l2"] ** 0.5,
            "routed_rms": (d["routed_l2"] / max(d["routed_count"], 1)) ** 0.5,
            "non_routed_rms": (d["non_routed_l2"] / max(d["non_routed_count"], 1)) ** 0.5,
        }
    result["other"] = {
        "l2": other_delta["l2"] ** 0.5,
        "rms": (other_delta["l2"] / max(other_delta["count"], 1)) ** 0.5,
    }
    return result


def compute_gradient_norms(model, routed_param_names):
    """Compute gradient norms for routed vs non-routed parameters.

    This detects 'gradient shock' -- if previously-masked parameters
    receive anomalously large gradients when masks are removed.
    """
    routed_grad_norm = 0.0
    non_routed_grad_norm = 0.0
    routed_count = 0
    non_routed_count = 0

    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_l2 = param.grad.float().pow(2).sum().item()
            if name in routed_param_names:
                routed_grad_norm += grad_l2
                routed_count += param.numel()
            else:
                non_routed_grad_norm += grad_l2
                non_routed_count += param.numel()

    return {
        "routed_grad_l2": routed_grad_norm ** 0.5,
        "non_routed_grad_l2": non_routed_grad_norm ** 0.5,
        "routed_grad_rms": (routed_grad_norm / max(routed_count, 1)) ** 0.5,
        "non_routed_grad_rms": (non_routed_grad_norm / max(non_routed_count, 1)) ** 0.5,
    }


def evaluate_localisation(model, router, tokenizer, cap_texts, gen_texts):
    """Compute mean-ablation localisation score."""
    evaluator = MeanAblationEvaluator(model, router, tokenizer, device=DEVICE)
    evaluator.compute_mean_activations(gen_texts[:50])

    loc_result = evaluator.compute_localisation(cap_texts, gen_texts[:20])
    del evaluator
    return loc_result


def main():
    start_time = time.time()
    log("=" * 70)
    log("EXPERIMENT 005: Equilibration Control")
    log("=" * 70)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # ========================================
    # STEP 1: Load routed checkpoint
    # ========================================
    log("Loading GPT-2 124M and routed checkpoint...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    model = GPT2LMHeadModel.from_pretrained("gpt2").to(DEVICE)
    ckpt = torch.load(ROUTED_CKPT, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    topology = ckpt["topology"]
    capability = ckpt["capability"]
    routed_layers = ckpt["routed_layers"]
    routed_param_names = set(ckpt["routed_param_names"])

    log(f"  Checkpoint step: {ckpt['step']}")
    log(f"  Checkpoint localisation: {ckpt['localisation']:.4f}")
    log(f"  Topology: {topology}")
    log(f"  Capability: {capability}")
    log(f"  Routed layers: {routed_layers}")
    log(f"  Routed params: {len(routed_param_names)}")
    log(f"  GPU memory: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")

    # Save reference state dict for delta computation
    reference_state = {k: v.clone().cpu() for k, v in model.state_dict().items()}

    # Create router (for evaluation only - NO hooks installed for training)
    router = GradientRouter(model, topology=topology, routed_layers=routed_layers, device=DEVICE)

    # ========================================
    # STEP 2: Create training data (same as routing)
    # ========================================
    log("Creating training data (same type as routing)...")
    cap_texts, gen_texts = create_routing_data(capability, tokenizer, n_samples=500)

    # Use separate eval set
    eval_cap = cap_texts[250:350]
    eval_gen = gen_texts[250:350]

    # Training data (avoid eval set)
    train_cap = cap_texts[:250]
    train_gen = gen_texts[:250]

    # ========================================
    # STEP 3: Baseline localisation measurement
    # ========================================
    log("\nMeasuring baseline localisation (routed checkpoint, no further training)...")
    baseline_loc = evaluate_localisation(model, router, tokenizer, eval_cap, eval_gen)
    baseline_score = baseline_loc["localisation_score"]
    log(f"  Baseline localisation: {baseline_score:.4f}")
    log(f"  Baseline loss (cap): {baseline_loc['baseline_loss']:.4f}")
    log(f"  Ablated loss (cap): {baseline_loc['ablated_loss']:.4f}")
    log(f"  Specificity: {baseline_loc['specificity']:.4f}")

    # Compute pass/fail thresholds
    pass_threshold = baseline_score * 0.85  # 15% degradation
    marginal_threshold = baseline_score * 0.75  # 25% degradation
    log(f"\n  PASS threshold (< 15% degradation): {pass_threshold:.4f}")
    log(f"  FAIL threshold (> 25% degradation): {marginal_threshold:.4f}")

    # ========================================
    # STEP 4: Unmasked supervised training (200 steps)
    # ========================================
    log("\n" + "=" * 70)
    log("Starting unmasked supervised training (NO gradient masks)")
    log("=" * 70)

    # Optimizer - use AdamW same as routing
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    # Storage for results at each checkpoint
    checkpoint_results = []
    training_losses = []
    gradient_shock_data = []

    # Initial gradient norms (step 0, before any training)
    # Do one forward-backward to get initial gradients
    model.train()
    text = train_cap[0]
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(DEVICE)
    outputs = model(**inputs, labels=inputs["input_ids"])
    outputs.loss.backward()
    initial_grad_norms = compute_gradient_norms(model, routed_param_names)
    optimizer.zero_grad()  # Don't actually step
    model.eval()

    log(f"\nInitial gradient norms (before any unmasked training):")
    log(f"  Routed grad RMS: {initial_grad_norms['routed_grad_rms']:.6f}")
    log(f"  Non-routed grad RMS: {initial_grad_norms['non_routed_grad_rms']:.6f}")
    ratio = initial_grad_norms['non_routed_grad_rms'] / max(initial_grad_norms['routed_grad_rms'], 1e-10)
    log(f"  Ratio (non-routed / routed): {ratio:.4f}")

    # Record step 0 checkpoint
    step0_loc = baseline_loc  # Already computed
    step0_delta = compute_weight_delta_l2(model, reference_state)
    step0_per_layer = compute_per_layer_deltas(model, reference_state, routed_param_names)

    checkpoint_results.append({
        "step": 0,
        "localisation_score": baseline_score,
        "baseline_loss": baseline_loc["baseline_loss"],
        "ablated_loss": baseline_loc["ablated_loss"],
        "specificity": baseline_loc["specificity"],
        "general_impact": baseline_loc["general_impact"],
        "weight_delta_l2": step0_delta,
        "grad_norms": initial_grad_norms,
        "per_layer_deltas": {str(k): v for k, v in step0_per_layer.items()},
    })

    # Training loop
    for step in range(1, MAX_STEPS + 1):
        model.train()

        # Use BOTH capability and general text to match the routing training format
        # During routing, the model was trained with combined routing+general loss
        # For equilibration, we do the same but WITHOUT masks
        cap_idx = (step - 1) % len(train_cap)
        gen_idx = (step - 1) % len(train_gen)

        # Forward on capability text
        cap_inputs = tokenizer(train_cap[cap_idx], return_tensors="pt",
                               truncation=True, max_length=128).to(DEVICE)
        cap_out = model(**cap_inputs, labels=cap_inputs["input_ids"])
        cap_loss = cap_out.loss * 0.46  # Same routing_weight as exp-002

        # Forward on general text
        gen_inputs = tokenizer(train_gen[gen_idx], return_tensors="pt",
                               truncation=True, max_length=128).to(DEVICE)
        gen_out = model(**gen_inputs, labels=gen_inputs["input_ids"])
        gen_loss = gen_out.loss * 0.54

        # Combined loss
        total_loss = cap_loss + gen_loss
        total_loss.backward()

        # Record gradient norms BEFORE the optimizer step
        step_grad_norms = compute_gradient_norms(model, routed_param_names)

        optimizer.step()
        optimizer.zero_grad()

        combined_loss_val = cap_out.loss.item() * 0.46 + gen_out.loss.item() * 0.54
        training_losses.append({
            "step": step,
            "cap_loss": cap_out.loss.item(),
            "gen_loss": gen_out.loss.item(),
            "combined_loss": combined_loss_val,
        })

        gradient_shock_data.append({
            "step": step,
            "routed_grad_rms": step_grad_norms["routed_grad_rms"],
            "non_routed_grad_rms": step_grad_norms["non_routed_grad_rms"],
            "ratio": step_grad_norms["non_routed_grad_rms"] / max(step_grad_norms["routed_grad_rms"], 1e-10),
        })

        if step % 20 == 0 or step <= 10:
            log(f"  Step {step:3d}: cap_loss={cap_out.loss.item():.4f}, "
                f"gen_loss={gen_out.loss.item():.4f}, "
                f"grad_ratio={gradient_shock_data[-1]['ratio']:.4f}")

        # Checkpoint evaluation
        if step in EVAL_CHECKPOINTS:
            log(f"\n  --- Checkpoint at step {step} ---")
            model.eval()

            # Localisation
            loc = evaluate_localisation(model, router, tokenizer, eval_cap, eval_gen)
            loc_score = loc["localisation_score"]

            # Weight delta
            delta_l2 = compute_weight_delta_l2(model, reference_state)

            # Per-layer deltas
            per_layer = compute_per_layer_deltas(model, reference_state, routed_param_names)

            # Gradient norms (use the last computed ones)
            grad_norms = step_grad_norms

            degradation_pct = 100 * (1 - loc_score / baseline_score)

            log(f"  Localisation: {loc_score:.4f} (degradation: {degradation_pct:.1f}%)")
            log(f"  Weight delta L2: {delta_l2:.4f}")
            log(f"  Cap baseline loss: {loc['baseline_loss']:.4f}")
            log(f"  Cap ablated loss: {loc['ablated_loss']:.4f}")
            log(f"  Specificity: {loc['specificity']:.4f}")
            log(f"  Routed grad RMS: {grad_norms['routed_grad_rms']:.6f}")
            log(f"  Non-routed grad RMS: {grad_norms['non_routed_grad_rms']:.6f}")

            # Print per-layer summary for routed layers
            for layer_idx in sorted([k for k in per_layer.keys() if k != "other"]):
                d = per_layer[layer_idx]
                log(f"    Layer {layer_idx}: routed_rms={d['routed_rms']:.6f}, "
                    f"non_routed_rms={d['non_routed_rms']:.6f}")

            checkpoint_results.append({
                "step": step,
                "localisation_score": loc_score,
                "baseline_loss": loc["baseline_loss"],
                "ablated_loss": loc["ablated_loss"],
                "specificity": loc["specificity"],
                "general_impact": loc["general_impact"],
                "weight_delta_l2": delta_l2,
                "degradation_pct": degradation_pct,
                "grad_norms": grad_norms,
                "per_layer_deltas": {str(k): v for k, v in per_layer.items()},
            })

            # Early exit check: if already severely degraded
            if loc_score < marginal_threshold and step >= 50:
                log(f"\n  WARNING: Localisation {loc_score:.4f} below fail threshold "
                    f"{marginal_threshold:.4f} at step {step}")
                log(f"  Continuing to collect more data points...")

    # ========================================
    # STEP 5: Save post-equilibration checkpoint
    # ========================================
    log("\n" + "=" * 70)
    log("Saving post-equilibration checkpoint...")

    final_ckpt_path = os.path.join(CHECKPOINT_DIR, "post_equilibration.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "step": MAX_STEPS,
        "equilibration_steps": MAX_STEPS,
        "pre_equilibration_localisation": baseline_score,
        "post_equilibration_localisation": checkpoint_results[-1]["localisation_score"],
        "topology": topology,
        "capability": capability,
        "routed_layers": routed_layers,
        "routed_param_names": list(routed_param_names),
        "training_config": {
            "lr": LR,
            "weight_decay": 0.01,
            "routing_weight": 0.46,
            "optimizer": "AdamW",
        },
    }, final_ckpt_path)
    log(f"  Saved: {final_ckpt_path}")

    # ========================================
    # STEP 6: Analyze results and determine verdict
    # ========================================
    total_time = time.time() - start_time
    final_loc = checkpoint_results[-1]["localisation_score"]
    final_degradation = checkpoint_results[-1].get("degradation_pct",
        100 * (1 - final_loc / baseline_score))

    # Gradient shock analysis: did non-routed grad norms stabilise?
    # Compare first 10 steps avg to last 50 steps avg
    early_grad_ratios = [g["ratio"] for g in gradient_shock_data[:10]]
    late_grad_ratios = [g["ratio"] for g in gradient_shock_data[-50:]]
    avg_early_ratio = sum(early_grad_ratios) / len(early_grad_ratios) if early_grad_ratios else 0
    avg_late_ratio = sum(late_grad_ratios) / len(late_grad_ratios) if late_grad_ratios else 0

    # Check if gradient norms at step 200 are < 2x those at step 0
    initial_non_routed_rms = initial_grad_norms["non_routed_grad_rms"]
    final_non_routed_rms = gradient_shock_data[-1]["non_routed_grad_rms"] if gradient_shock_data else 0
    grad_shock_ratio = final_non_routed_rms / max(initial_non_routed_rms, 1e-10)

    # Determine verdict
    if final_degradation < 15:
        verdict = "PASS"
        verdict_detail = f"Localisation degraded {final_degradation:.1f}% (< 15% threshold)"
    elif final_degradation < 25:
        verdict = "MARGINAL"
        verdict_detail = f"Localisation degraded {final_degradation:.1f}% (between 15-25%)"
    else:
        verdict = "FAIL"
        verdict_detail = f"Localisation degraded {final_degradation:.1f}% (> 25% threshold)"

    log("\n" + "=" * 70)
    log(f"VERDICT: {verdict}")
    log(f"  {verdict_detail}")
    log(f"  Baseline localisation: {baseline_score:.4f}")
    log(f"  Final localisation: {final_loc:.4f}")
    log(f"  Degradation: {final_degradation:.1f}%")
    log(f"  Pass threshold: {pass_threshold:.4f}")
    log(f"  Fail threshold: {marginal_threshold:.4f}")
    log(f"  Gradient shock ratio (final/initial non-routed RMS): {grad_shock_ratio:.4f}")
    log(f"  Early avg grad ratio (non-routed/routed): {avg_early_ratio:.4f}")
    log(f"  Late avg grad ratio (non-routed/routed): {avg_late_ratio:.4f}")
    log(f"  Total time: {total_time:.0f}s ({total_time/60:.1f} min)")
    log("=" * 70)

    # ========================================
    # STEP 7: Write detailed results JSON
    # ========================================
    results = {
        "verdict": verdict,
        "verdict_detail": verdict_detail,
        "total_time_s": total_time,
        "baseline_localisation": baseline_score,
        "final_localisation": final_loc,
        "degradation_pct": final_degradation,
        "pass_threshold": pass_threshold,
        "fail_threshold": marginal_threshold,
        "gradient_shock": {
            "initial_non_routed_rms": initial_non_routed_rms,
            "final_non_routed_rms": final_non_routed_rms,
            "grad_shock_ratio": grad_shock_ratio,
            "stabilised": grad_shock_ratio < 2.0,
            "early_avg_ratio": avg_early_ratio,
            "late_avg_ratio": avg_late_ratio,
        },
        "checkpoint_results": checkpoint_results,
        "training_losses": training_losses,
        "gradient_shock_data": gradient_shock_data,
        "config": {
            "model": "gpt2",
            "device": DEVICE,
            "lr": LR,
            "max_steps": MAX_STEPS,
            "routing_weight": 0.46,
            "topology": topology,
            "capability": capability,
            "routed_layers": routed_layers,
        },
        "checkpoint_path": final_ckpt_path,
    }

    results_json_path = os.path.join(EXP005_DIR, "results.json")
    with open(results_json_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    log(f"Results JSON written to {results_json_path}")

    # Print localisation trajectory for easy reading
    log("\nLocalisation trajectory:")
    log(f"  {'Step':>6} | {'Localisation':>13} | {'Degradation':>12} | {'Delta L2':>10} | {'Status'}")
    log(f"  {'---':>6} | {'---':>13} | {'---':>12} | {'---':>10} | {'---'}")
    for cr in checkpoint_results:
        step = cr["step"]
        loc = cr["localisation_score"]
        deg = cr.get("degradation_pct", 0.0)
        dl2 = cr["weight_delta_l2"]
        if loc >= pass_threshold:
            status = "PASS"
        elif loc >= marginal_threshold:
            status = "MARGINAL"
        else:
            status = "FAIL"
        log(f"  {step:6d} | {loc:13.4f} | {deg:11.1f}% | {dl2:10.4f} | {status}")

    return results


if __name__ == "__main__":
    results = main()
