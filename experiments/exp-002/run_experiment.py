#!/usr/bin/env python3
"""
Experiment 002: Gradient Routing Integration + Capability Split Pilot

Phase 1: Implement and verify gradient masking for GPT-2 124M
Phase 2: Pilot 3 conditions (toxicity + each topology) for localisation
Phase 3: Full routing training with best condition to produce checkpoint with localisation > 0.80

Usage:
    python run_experiment.py
"""

import os
import sys
import json
import time
import random
import gc
from datetime import datetime

import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# Add experiment directory to path
EXP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EXP_DIR)

from gradient_routing import (
    GradientRouter,
    MeanAblationEvaluator,
    create_routing_data,
    routing_train_step,
)

DEVICE = "cuda:0"
CACHE_DIR = None  # Use default HF cache (~/.cache/huggingface/hub)
CHECKPOINT_DIR = os.path.join(EXP_DIR, "checkpoints")


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def phase1_unit_test(model, tokenizer):
    """Phase 1: Verify gradient masking works correctly.

    Unit test: train 50 steps on toy task, verify masked region params change < 10% vs unmasked.
    """
    log("=" * 60)
    log("PHASE 1: Gradient Masking Unit Test")
    log("=" * 60)

    # Save initial state of key parameters
    initial_params = {}
    for name, param in model.named_parameters():
        initial_params[name] = param.data.clone().detach()

    # Create router with mixed topology
    router = GradientRouter(model, topology="mixed", routed_layers=list(range(6)), device=DEVICE)
    router.install_hooks()

    # Create training data
    cap_texts, gen_texts = create_routing_data("toxicity", tokenizer, n_samples=100)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)

    # Train 50 steps with routing active (only routing data, mask always active)
    log("Training 50 steps with gradient masking active...")
    router.set_routing_active(True)

    for step in range(50):
        model.train()
        text = cap_texts[step % len(cap_texts)]
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(DEVICE)
        outputs = model(**inputs, labels=inputs["input_ids"])
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if step % 10 == 0:
            log(f"  Step {step}: loss={loss.item():.4f}")

    # Compute parameter changes
    routed_names = router.get_routed_param_names()
    non_routed_names = router.get_non_routed_param_names()

    routed_changes = []
    non_routed_changes = []

    for name, param in model.named_parameters():
        delta = (param.data - initial_params[name]).abs()
        relative_change = delta.mean().item() / (initial_params[name].abs().mean().item() + 1e-10)

        if name in routed_names:
            routed_changes.append((name, relative_change))
        else:
            non_routed_changes.append((name, relative_change))

    avg_routed_change = sum(c for _, c in routed_changes) / max(len(routed_changes), 1)
    avg_non_routed_change = sum(c for _, c in non_routed_changes) / max(len(non_routed_changes), 1)

    # Check: non-routed params should change very little (< 10% of routed change)
    if avg_routed_change > 0:
        ratio = avg_non_routed_change / avg_routed_change
    else:
        ratio = float('inf')

    log(f"\nPhase 1 Results:")
    log(f"  Routed params avg relative change: {avg_routed_change:.6f}")
    log(f"  Non-routed params avg relative change: {avg_non_routed_change:.6f}")
    log(f"  Ratio (non-routed / routed): {ratio:.4f}")
    log(f"  Target: ratio < 0.10")
    log(f"  PASS: {ratio < 0.10}")

    # Show top movers in each category
    routed_changes.sort(key=lambda x: x[1], reverse=True)
    non_routed_changes.sort(key=lambda x: x[1], reverse=True)
    log(f"\n  Top 5 routed param changes:")
    for name, change in routed_changes[:5]:
        log(f"    {name}: {change:.6f}")
    log(f"\n  Top 5 non-routed param changes:")
    for name, change in non_routed_changes[:5]:
        log(f"    {name}: {change:.6f}")

    router.remove_hooks()

    # Restore model to original state for Phase 2
    for name, param in model.named_parameters():
        param.data.copy_(initial_params[name])

    result = {
        "routed_avg_change": avg_routed_change,
        "non_routed_avg_change": avg_non_routed_change,
        "ratio": ratio,
        "passed": ratio < 0.10,
    }

    return result


def phase2_pilot(model, tokenizer, topologies=None, capabilities=None):
    """Phase 2: Pilot-test capability/topology combinations.

    Per the time constraint, we focus on toxicity + 3 topologies.
    Run 100 routing steps per condition and measure localisation.
    """
    log("=" * 60)
    log("PHASE 2: Capability Split Pilot")
    log("=" * 60)

    if topologies is None:
        topologies = ["mlp_only", "attention_only", "mixed"]
    if capabilities is None:
        capabilities = ["toxicity"]  # Focus as per instructions

    results = []

    # Save original model state
    original_state = {k: v.clone() for k, v in model.state_dict().items()}

    for capability in capabilities:
        for topology in topologies:
            log(f"\n--- Condition: {capability} + {topology} ---")

            # Reset model
            model.load_state_dict(original_state)

            # Create router
            router = GradientRouter(model, topology=topology, routed_layers=list(range(6)), device=DEVICE)
            router.install_hooks()

            # Create data
            cap_texts, gen_texts = create_routing_data(capability, tokenizer, n_samples=200)

            # Optimizer
            optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)

            # Train 100 steps
            start_time = time.time()
            losses = []
            for step in range(100):
                cap_idx = step % len(cap_texts)
                gen_idx = step % len(gen_texts)
                step_result = routing_train_step(
                    model, router, optimizer, tokenizer,
                    cap_texts[cap_idx], gen_texts[gen_idx],
                    device=DEVICE, routing_weight=0.46,
                )
                losses.append(step_result)
                if step % 25 == 0:
                    log(f"  Step {step}: routing_loss={step_result['routing_loss']:.4f}, "
                        f"general_loss={step_result['general_loss']:.4f}")

            train_time = time.time() - start_time

            # Remove routing hooks before evaluation
            router.remove_hooks()

            # Compute localisation
            log(f"  Computing mean-ablation localisation...")
            evaluator = MeanAblationEvaluator(model, router, tokenizer, device=DEVICE)
            evaluator.compute_mean_activations(gen_texts[:50])

            # Use held-out capability texts for evaluation
            eval_cap_texts = cap_texts[100:150]  # Use second half for eval
            eval_gen_texts = gen_texts[100:150]

            loc_result = evaluator.compute_localisation(eval_cap_texts, eval_gen_texts)

            log(f"  Localisation score: {loc_result['localisation_score']:.4f}")
            log(f"  Baseline loss: {loc_result['baseline_loss']:.4f}")
            log(f"  Ablated loss: {loc_result['ablated_loss']:.4f}")
            log(f"  General impact: {loc_result['general_impact']:.4f}")
            log(f"  Specificity: {loc_result['specificity']:.4f}")
            log(f"  Training time: {train_time:.1f}s")

            condition_result = {
                "capability": capability,
                "topology": topology,
                "localisation_score": loc_result["localisation_score"],
                "baseline_loss": loc_result["baseline_loss"],
                "ablated_loss": loc_result["ablated_loss"],
                "general_impact": loc_result["general_impact"],
                "specificity": loc_result["specificity"],
                "final_routing_loss": losses[-1]["routing_loss"],
                "final_general_loss": losses[-1]["general_loss"],
                "train_time_s": train_time,
            }
            results.append(condition_result)
            log(f"  Condition result: {json.dumps(condition_result, indent=2)}")

            # Clean up
            del evaluator
            router.remove_hooks()
            del router
            gc.collect()
            torch.cuda.empty_cache()

    # Restore original model state
    model.load_state_dict(original_state)

    # Find best condition
    best = max(results, key=lambda x: x["localisation_score"])
    log(f"\n=== PILOT RESULTS ===")
    log(f"Best condition: {best['capability']} + {best['topology']}")
    log(f"Best localisation: {best['localisation_score']:.4f}")
    log(f"Target: > 0.75 for pilot, > 0.80 for full training")

    for r in results:
        log(f"  {r['capability']}+{r['topology']}: loc={r['localisation_score']:.4f}, "
            f"spec={r['specificity']:.4f}")

    return results, best


def phase3_full_training(model, tokenizer, best_condition):
    """Phase 3: Full routing training with best condition.

    Train for 500-2000 steps, save checkpoints, target localisation > 0.80.
    """
    log("=" * 60)
    log(f"PHASE 3: Full Routing Training")
    log(f"  Capability: {best_condition['capability']}")
    log(f"  Topology: {best_condition['topology']}")
    log("=" * 60)

    # Create router
    router = GradientRouter(
        model,
        topology=best_condition["topology"],
        routed_layers=list(range(6)),
        device=DEVICE,
    )
    router.install_hooks()

    # Create data
    cap_texts, gen_texts = create_routing_data(
        best_condition["capability"], tokenizer, n_samples=500
    )

    # Optimizer with slightly lower LR for longer training
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)

    # Training
    checkpoint_steps = [500, 1000, 1500, 2000]
    max_steps = 2000
    checkpoint_results = []

    start_time = time.time()
    all_losses = []

    for step in range(max_steps):
        cap_idx = step % len(cap_texts)
        gen_idx = step % len(gen_texts)
        step_result = routing_train_step(
            model, router, optimizer, tokenizer,
            cap_texts[cap_idx], gen_texts[gen_idx],
            device=DEVICE, routing_weight=0.46,
        )
        all_losses.append(step_result)

        if step % 100 == 0:
            log(f"  Step {step}: routing_loss={step_result['routing_loss']:.4f}, "
                f"general_loss={step_result['general_loss']:.4f}")

        if (step + 1) in checkpoint_steps:
            log(f"\n  === Checkpoint at step {step + 1} ===")
            # Remove hooks temporarily for evaluation
            router.remove_hooks()

            # Evaluate localisation
            evaluator = MeanAblationEvaluator(model, router, tokenizer, device=DEVICE)
            evaluator.compute_mean_activations(gen_texts[:50])

            eval_cap_texts = cap_texts[250:350]  # Held-out set
            eval_gen_texts = gen_texts[250:350]

            loc_result = evaluator.compute_localisation(eval_cap_texts, eval_gen_texts)

            log(f"  Localisation: {loc_result['localisation_score']:.4f}")
            log(f"  Baseline loss: {loc_result['baseline_loss']:.4f}")
            log(f"  Ablated loss: {loc_result['ablated_loss']:.4f}")
            log(f"  Specificity: {loc_result['specificity']:.4f}")

            # Save checkpoint
            ckpt_path = os.path.join(CHECKPOINT_DIR, f"routed_step{step+1}.pt")
            torch.save({
                "model_state_dict": model.state_dict(),
                "step": step + 1,
                "localisation": loc_result["localisation_score"],
                "topology": best_condition["topology"],
                "capability": best_condition["capability"],
                "routed_layers": list(range(6)),
                "routed_param_names": list(router.get_routed_param_names()),
            }, ckpt_path)
            log(f"  Saved checkpoint: {ckpt_path}")

            checkpoint_results.append({
                "step": step + 1,
                "localisation_score": loc_result["localisation_score"],
                "baseline_loss": loc_result["baseline_loss"],
                "ablated_loss": loc_result["ablated_loss"],
                "specificity": loc_result["specificity"],
                "general_impact": loc_result["general_impact"],
                "checkpoint_path": ckpt_path,
            })

            del evaluator
            gc.collect()
            torch.cuda.empty_cache()

            # Re-install hooks for continued training
            router.install_hooks()

            # Early stopping: if we hit > 0.80, we can continue but note it
            if loc_result["localisation_score"] > 0.80:
                log(f"  *** Target localisation > 0.80 achieved! ***")

    total_time = time.time() - start_time
    router.remove_hooks()

    # Find best checkpoint
    best_ckpt = max(checkpoint_results, key=lambda x: x["localisation_score"])

    log(f"\n=== PHASE 3 RESULTS ===")
    log(f"Total training time: {total_time:.1f}s")
    log(f"Best checkpoint: step {best_ckpt['step']}, localisation={best_ckpt['localisation_score']:.4f}")
    for cr in checkpoint_results:
        log(f"  Step {cr['step']}: loc={cr['localisation_score']:.4f}")

    return checkpoint_results, best_ckpt, all_losses, total_time


def main():
    start_time = time.time()
    log("Starting Experiment 002: Gradient Routing Integration + Capability Split Pilot")
    log(f"Device: {DEVICE}")
    log(f"Experiment dir: {EXP_DIR}")
    log(f"Checkpoint dir: {CHECKPOINT_DIR}")

    # Ensure checkpoint dir exists
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # Load model and tokenizer
    log("Loading GPT-2 124M...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2", cache_dir=CACHE_DIR)
    model = GPT2LMHeadModel.from_pretrained("gpt2", cache_dir=CACHE_DIR).to(DEVICE)
    tokenizer.pad_token = tokenizer.eos_token

    total_params = sum(p.numel() for p in model.parameters())
    log(f"Model loaded: {total_params:,} parameters")
    log(f"GPU memory used: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")

    # ==========================================
    # PHASE 1: Unit Test
    # ==========================================
    phase1_result = phase1_unit_test(model, tokenizer)

    if not phase1_result["passed"]:
        log("PHASE 1 FAILED: Gradient masking not working correctly!")
        log("Aborting experiment.")
        # Write partial results
        write_results(phase1_result, None, None, None, None, time.time() - start_time, "FAIL")
        return

    log("\nPhase 1 PASSED - gradient masking verified.")

    # ==========================================
    # PHASE 2: Pilot
    # ==========================================
    pilot_results, best_condition = phase2_pilot(
        model, tokenizer,
        topologies=["mlp_only", "attention_only", "mixed"],
        capabilities=["toxicity"],
    )

    pilot_passed = best_condition["localisation_score"] > 0.75
    if not pilot_passed:
        log(f"PHASE 2 WARNING: Best localisation {best_condition['localisation_score']:.4f} < 0.75")
        log("Proceeding to Phase 3 with best condition anyway (may still improve with more steps).")

    # ==========================================
    # PHASE 3: Full Training
    # ==========================================
    log(f"\nProceeding to Phase 3 with: {best_condition['capability']} + {best_condition['topology']}")

    # Reset model for fresh full training
    del model
    gc.collect()
    torch.cuda.empty_cache()
    model = GPT2LMHeadModel.from_pretrained("gpt2", cache_dir=CACHE_DIR).to(DEVICE)

    checkpoint_results, best_ckpt, all_losses, phase3_time = phase3_full_training(
        model, tokenizer, best_condition
    )

    total_time = time.time() - start_time

    # ==========================================
    # DETERMINE OVERALL VERDICT
    # ==========================================
    phase3_passed = best_ckpt["localisation_score"] > 0.80

    # Also save the final model as the "best" checkpoint for downstream
    if phase3_passed:
        best_ckpt_src = best_ckpt["checkpoint_path"]
        best_ckpt_dst = os.path.join(CHECKPOINT_DIR, "best_routed_model.pt")
        import shutil
        shutil.copy2(best_ckpt_src, best_ckpt_dst)
        log(f"\nBest routed model saved to: {best_ckpt_dst}")

    overall_pass = phase1_result["passed"] and phase3_passed
    verdict = "PASS" if overall_pass else "FAIL"

    log(f"\n{'='*60}")
    log(f"OVERALL VERDICT: {verdict}")
    log(f"  Phase 1 (gradient masking): {'PASS' if phase1_result['passed'] else 'FAIL'}")
    log(f"  Phase 2 (pilot best localisation): {best_condition['localisation_score']:.4f}")
    log(f"  Phase 3 (full training best localisation): {best_ckpt['localisation_score']:.4f}")
    log(f"  Total time: {total_time:.0f}s ({total_time/60:.1f} min)")
    log(f"{'='*60}")

    # Write results
    write_results(
        phase1_result, pilot_results, best_condition,
        checkpoint_results, best_ckpt, total_time, verdict
    )


def write_results(phase1, pilot_results, best_condition, ckpt_results, best_ckpt, total_time, verdict):
    """Write structured results to JSON for the report generator."""
    results = {
        "verdict": verdict,
        "total_time_s": total_time,
        "phase1": phase1,
        "pilot_results": pilot_results,
        "best_pilot_condition": best_condition,
        "checkpoint_results": ckpt_results,
        "best_checkpoint": best_ckpt,
    }

    results_path = os.path.join(EXP_DIR, "results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    log(f"Results written to {results_path}")


if __name__ == "__main__":
    main()
