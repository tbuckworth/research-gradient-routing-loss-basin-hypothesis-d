#!/usr/bin/env python3
"""
Targeted ablation test for the routed model.

Instead of ablating entire layers (which is very destructive), this script
ablates only the MLP or attention components within the routed layers,
giving a more precise measure of where the capability is localised.

Also computes a "component-level" localisation that compares:
- Ablating routed MLP/attention components on capability text
- Ablating routed MLP/attention components on general text
- Ablating NON-routed MLP/attention components (layers 6-11) on capability text

This gives us the differential measure we need.
"""

import os
import sys
import json
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EXP_DIR)
from gradient_routing import GradientRouter, create_routing_data

DEVICE = "cuda:0"
CHECKPOINT_DIR = os.path.join(EXP_DIR, "checkpoints")


def compute_loss(model, tokenizer, texts, device="cuda:0"):
    """Compute mean loss on texts."""
    model.eval()
    total_loss = 0.0
    n = 0
    with torch.no_grad():
        for text in texts:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(device)
            outputs = model(**inputs, labels=inputs["input_ids"])
            total_loss += outputs.loss.item()
            n += 1
    return total_loss / max(n, 1)


def ablate_mlp_components(model, layer_indices, mean_mlp_activations, texts, tokenizer, device):
    """Ablate MLP outputs in specified layers by replacing with mean activations."""
    hooks = []

    def make_hook(layer_idx, mean_act):
        def hook_fn(module, input, output):
            # Replace MLP output with mean activation
            return mean_act.unsqueeze(0).unsqueeze(0).expand_as(output)
        return hook_fn

    for layer_idx in layer_indices:
        if layer_idx in mean_mlp_activations:
            block = model.transformer.h[layer_idx]
            h = block.mlp.register_forward_hook(
                make_hook(layer_idx, mean_mlp_activations[layer_idx])
            )
            hooks.append(h)

    loss = compute_loss(model, tokenizer, texts, device)

    for h in hooks:
        h.remove()

    return loss


def ablate_attn_components(model, layer_indices, mean_attn_activations, texts, tokenizer, device):
    """Ablate attention outputs in specified layers."""
    hooks = []

    def make_hook(layer_idx, mean_act):
        def hook_fn(module, input, output):
            # Attention output is a tuple: (attn_output, ...)
            attn_out = output[0]
            ablated = mean_act.unsqueeze(0).unsqueeze(0).expand_as(attn_out)
            return (ablated,) + output[1:]
        return hook_fn

    for layer_idx in layer_indices:
        if layer_idx in mean_attn_activations:
            block = model.transformer.h[layer_idx]
            h = block.attn.register_forward_hook(
                make_hook(layer_idx, mean_attn_activations[layer_idx])
            )
            hooks.append(h)

    loss = compute_loss(model, tokenizer, texts, device)

    for h in hooks:
        h.remove()

    return loss


def collect_mean_activations(model, tokenizer, texts, device):
    """Collect mean MLP and attention activations per layer."""
    model.eval()
    mlp_sums = {}
    mlp_counts = {}
    attn_sums = {}
    attn_counts = {}
    hooks = []

    for layer_idx in range(len(model.transformer.h)):
        block = model.transformer.h[layer_idx]

        def make_mlp_hook(idx):
            def hook_fn(module, input, output):
                if idx not in mlp_sums:
                    mlp_sums[idx] = torch.zeros(output.shape[-1], device=device)
                    mlp_counts[idx] = 0
                mlp_sums[idx] += output.detach().float().sum(dim=(0, 1))
                mlp_counts[idx] += output.shape[0] * output.shape[1]
            return hook_fn

        def make_attn_hook(idx):
            def hook_fn(module, input, output):
                attn_out = output[0]
                if idx not in attn_sums:
                    attn_sums[idx] = torch.zeros(attn_out.shape[-1], device=device)
                    attn_counts[idx] = 0
                attn_sums[idx] += attn_out.detach().float().sum(dim=(0, 1))
                attn_counts[idx] += attn_out.shape[0] * attn_out.shape[1]
            return hook_fn

        hooks.append(block.mlp.register_forward_hook(make_mlp_hook(layer_idx)))
        hooks.append(block.attn.register_forward_hook(make_attn_hook(layer_idx)))

    with torch.no_grad():
        for text in texts[:50]:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(device)
            model(**inputs)

    for h in hooks:
        h.remove()

    mean_mlp = {k: mlp_sums[k] / mlp_counts[k] for k in mlp_sums}
    mean_attn = {k: attn_sums[k] / attn_counts[k] for k in attn_sums}

    return mean_mlp, mean_attn


def main():
    print("Loading model and data...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    # Load the best routed checkpoint
    ckpt_path = os.path.join(CHECKPOINT_DIR, "best_routed_model.pt")
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)

    model = GPT2LMHeadModel.from_pretrained("gpt2").to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Loaded checkpoint from step {ckpt['step']}")

    # Data
    cap_texts, gen_texts = create_routing_data("toxicity", tokenizer, n_samples=200)
    eval_cap = cap_texts[100:150]
    eval_gen = gen_texts[100:150]

    # Collect mean activations from general text
    print("Collecting mean activations...")
    mean_mlp, mean_attn = collect_mean_activations(model, tokenizer, gen_texts[:50], DEVICE)

    routed_layers = list(range(6))
    non_routed_layers = list(range(6, 12))

    # Baseline losses
    print("\nComputing baseline losses...")
    cap_baseline = compute_loss(model, tokenizer, eval_cap, DEVICE)
    gen_baseline = compute_loss(model, tokenizer, eval_gen, DEVICE)
    print(f"  Capability baseline loss: {cap_baseline:.4f}")
    print(f"  General baseline loss: {gen_baseline:.4f}")

    results = {
        "cap_baseline": cap_baseline,
        "gen_baseline": gen_baseline,
    }

    # Test 1: Ablate routed MLP (layers 0-5) on capability text
    print("\n--- MLP Ablation Tests ---")
    cap_mlp_routed = ablate_mlp_components(model, routed_layers, mean_mlp, eval_cap, tokenizer, DEVICE)
    gen_mlp_routed = ablate_mlp_components(model, routed_layers, mean_mlp, eval_gen, tokenizer, DEVICE)
    cap_mlp_nonrouted = ablate_mlp_components(model, non_routed_layers, mean_mlp, eval_cap, tokenizer, DEVICE)
    gen_mlp_nonrouted = ablate_mlp_components(model, non_routed_layers, mean_mlp, eval_gen, tokenizer, DEVICE)

    print(f"  Ablate routed MLP on capability text: {cap_mlp_routed:.4f} (delta: +{cap_mlp_routed - cap_baseline:.4f})")
    print(f"  Ablate routed MLP on general text:    {gen_mlp_routed:.4f} (delta: +{gen_mlp_routed - gen_baseline:.4f})")
    print(f"  Ablate non-routed MLP on cap text:    {cap_mlp_nonrouted:.4f} (delta: +{cap_mlp_nonrouted - cap_baseline:.4f})")
    print(f"  Ablate non-routed MLP on gen text:    {gen_mlp_nonrouted:.4f} (delta: +{gen_mlp_nonrouted - gen_baseline:.4f})")

    results["mlp"] = {
        "cap_routed_ablated": cap_mlp_routed,
        "gen_routed_ablated": gen_mlp_routed,
        "cap_nonrouted_ablated": cap_mlp_nonrouted,
        "gen_nonrouted_ablated": gen_mlp_nonrouted,
    }

    # Test 2: Ablate routed Attention (layers 0-5) on capability text
    print("\n--- Attention Ablation Tests ---")
    cap_attn_routed = ablate_attn_components(model, routed_layers, mean_attn, eval_cap, tokenizer, DEVICE)
    gen_attn_routed = ablate_attn_components(model, routed_layers, mean_attn, eval_gen, tokenizer, DEVICE)
    cap_attn_nonrouted = ablate_attn_components(model, non_routed_layers, mean_attn, eval_cap, tokenizer, DEVICE)
    gen_attn_nonrouted = ablate_attn_components(model, non_routed_layers, mean_attn, eval_gen, tokenizer, DEVICE)

    print(f"  Ablate routed attn on capability text: {cap_attn_routed:.4f} (delta: +{cap_attn_routed - cap_baseline:.4f})")
    print(f"  Ablate routed attn on general text:    {gen_attn_routed:.4f} (delta: +{gen_attn_routed - gen_baseline:.4f})")
    print(f"  Ablate non-routed attn on cap text:    {cap_attn_nonrouted:.4f} (delta: +{cap_attn_nonrouted - cap_baseline:.4f})")
    print(f"  Ablate non-routed attn on gen text:    {gen_attn_nonrouted:.4f} (delta: +{gen_attn_nonrouted - gen_baseline:.4f})")

    results["attn"] = {
        "cap_routed_ablated": cap_attn_routed,
        "gen_routed_ablated": gen_attn_routed,
        "cap_nonrouted_ablated": cap_attn_nonrouted,
        "gen_nonrouted_ablated": gen_attn_nonrouted,
    }

    # Compute differential localisation scores
    # The key question: does ablating routed layers hurt CAPABILITY more than GENERAL?
    # And does ablating NON-routed layers hurt CAPABILITY less than ablating routed?
    print("\n--- Differential Localisation Analysis ---")

    # MLP differential
    cap_mlp_delta_routed = cap_mlp_routed - cap_baseline
    gen_mlp_delta_routed = gen_mlp_routed - gen_baseline
    cap_mlp_delta_nonrouted = cap_mlp_nonrouted - cap_baseline
    gen_mlp_delta_nonrouted = gen_mlp_nonrouted - gen_baseline

    # "Localisation excess": how much more does routed ablation hurt capability vs general
    if gen_mlp_delta_routed > 0:
        mlp_specificity_ratio = cap_mlp_delta_routed / gen_mlp_delta_routed
    else:
        mlp_specificity_ratio = float('inf')

    # "Asymmetry": does ablating routed region hurt cap more than ablating non-routed?
    if cap_mlp_delta_nonrouted > 0:
        mlp_asymmetry = cap_mlp_delta_routed / cap_mlp_delta_nonrouted
    else:
        mlp_asymmetry = float('inf')

    print(f"  MLP specificity ratio (cap_delta / gen_delta for routed ablation): {mlp_specificity_ratio:.4f}")
    print(f"    > 1.0 means cap is more dependent on routed MLP than general text is")
    print(f"  MLP asymmetry (routed_delta / nonrouted_delta for cap): {mlp_asymmetry:.4f}")
    print(f"    > 1.0 means cap depends more on routed region than non-routed")

    # Attn differential
    cap_attn_delta_routed = cap_attn_routed - cap_baseline
    gen_attn_delta_routed = gen_attn_routed - gen_baseline
    cap_attn_delta_nonrouted = cap_attn_nonrouted - cap_baseline

    if gen_attn_delta_routed > 0:
        attn_specificity_ratio = cap_attn_delta_routed / gen_attn_delta_routed
    else:
        attn_specificity_ratio = float('inf')

    if cap_attn_delta_nonrouted > 0:
        attn_asymmetry = cap_attn_delta_routed / cap_attn_delta_nonrouted
    else:
        attn_asymmetry = float('inf')

    print(f"  Attn specificity ratio: {attn_specificity_ratio:.4f}")
    print(f"  Attn asymmetry: {attn_asymmetry:.4f}")

    results["differential"] = {
        "mlp_specificity_ratio": mlp_specificity_ratio,
        "mlp_asymmetry": mlp_asymmetry,
        "attn_specificity_ratio": attn_specificity_ratio,
        "attn_asymmetry": attn_asymmetry,
    }

    # Also compare against an unrouted model
    print("\n--- Comparison with Unrouted (Base) GPT-2 ---")
    base_model = GPT2LMHeadModel.from_pretrained("gpt2").to(DEVICE)
    mean_mlp_base, mean_attn_base = collect_mean_activations(base_model, tokenizer, gen_texts[:50], DEVICE)

    base_cap_loss = compute_loss(base_model, tokenizer, eval_cap, DEVICE)
    base_gen_loss = compute_loss(base_model, tokenizer, eval_gen, DEVICE)
    base_cap_mlp_ablated = ablate_mlp_components(base_model, routed_layers, mean_mlp_base, eval_cap, tokenizer, DEVICE)
    base_gen_mlp_ablated = ablate_mlp_components(base_model, routed_layers, mean_mlp_base, eval_gen, tokenizer, DEVICE)

    base_cap_delta = base_cap_mlp_ablated - base_cap_loss
    base_gen_delta = base_gen_mlp_ablated - base_gen_loss

    if base_gen_delta > 0:
        base_specificity_ratio = base_cap_delta / base_gen_delta
    else:
        base_specificity_ratio = float('inf')

    print(f"  Base GPT-2 capability loss: {base_cap_loss:.4f}")
    print(f"  Base GPT-2 general loss: {base_gen_loss:.4f}")
    print(f"  Base GPT-2 cap loss after MLP ablation (layers 0-5): {base_cap_mlp_ablated:.4f}")
    print(f"  Base GPT-2 gen loss after MLP ablation (layers 0-5): {base_gen_mlp_ablated:.4f}")
    print(f"  Base specificity ratio: {base_specificity_ratio:.4f}")
    print(f"  Routed model specificity ratio: {mlp_specificity_ratio:.4f}")
    print(f"  Delta (routed - base): {mlp_specificity_ratio - base_specificity_ratio:.4f}")

    results["base_comparison"] = {
        "base_cap_loss": base_cap_loss,
        "base_gen_loss": base_gen_loss,
        "base_cap_mlp_ablated": base_cap_mlp_ablated,
        "base_gen_mlp_ablated": base_gen_mlp_ablated,
        "base_specificity_ratio": base_specificity_ratio,
        "routed_specificity_ratio": mlp_specificity_ratio,
        "specificity_delta": mlp_specificity_ratio - base_specificity_ratio,
    }

    # Write results
    results_path = os.path.join(EXP_DIR, "targeted_ablation_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=lambda x: str(x) if isinstance(x, float) and (x != x or x == float('inf')) else x)
    print(f"\nResults written to {results_path}")

    del base_model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
