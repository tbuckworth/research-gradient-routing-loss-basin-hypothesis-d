"""
Experiment 004: Hessian/Sharpness Feasibility Test

Phase 1: SAM Sharpness on GPT-2 124M with 100-sample WikiText-2 validation batch.
Phase 2: Hessian Top-5 Eigenvalues via Lanczos iteration (if Phase 1 succeeds).

Runs on RTX 3090 (24GB VRAM). Reports wall-clock time and peak VRAM usage.
"""

import os
import sys
import time
import json
import gc
import traceback

import torch
import torch.nn.functional as F
import numpy as np

# Set HF cache to big volume to avoid disk space issues
os.environ["HF_HOME"] = "/media/titus/big/cache/hf"
os.environ["TRANSFORMERS_CACHE"] = "/media/titus/big/cache/hf"

from transformers import GPT2LMHeadModel, GPT2Tokenizer
from datasets import load_dataset

DEVICE = torch.device("cuda:0")
RESULTS = {}


def get_vram_usage_mb():
    """Return current and peak VRAM usage in MB."""
    current = torch.cuda.memory_allocated(DEVICE) / 1024**2
    peak = torch.cuda.max_memory_allocated(DEVICE) / 1024**2
    reserved = torch.cuda.memory_reserved(DEVICE) / 1024**2
    return current, peak, reserved


def reset_peak_vram():
    torch.cuda.reset_peak_memory_stats(DEVICE)


def print_vram(label=""):
    current, peak, reserved = get_vram_usage_mb()
    print(f"  VRAM [{label}]: current={current:.0f}MB, peak={peak:.0f}MB, reserved={reserved:.0f}MB")


def load_model_and_data():
    """Load GPT-2 124M and prepare 100-sample validation batch from WikiText-2."""
    print("=" * 60)
    print("Loading GPT-2 124M and WikiText-2 validation data...")
    print("=" * 60)

    t0 = time.time()

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(DEVICE)
    model.eval()

    print(f"  Model loaded in {time.time() - t0:.1f}s")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print_vram("after model load")

    # Load WikiText-2 validation set
    t1 = time.time()
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    print(f"  Dataset loaded in {time.time() - t1:.1f}s")

    # Tokenize and create sequences of length 128
    # Concatenate all text, then chunk into sequences
    all_text = "\n".join([t for t in dataset["text"] if len(t.strip()) > 0])
    tokens = tokenizer.encode(all_text, return_tensors="pt")[0]
    print(f"  Total tokens in validation set: {len(tokens):,}")

    seq_len = 128
    num_samples = 100
    # Create 100 sequences of length 128
    input_ids_list = []
    for i in range(num_samples):
        start = i * seq_len
        if start + seq_len > len(tokens):
            break
        input_ids_list.append(tokens[start : start + seq_len])

    input_ids = torch.stack(input_ids_list).to(DEVICE)  # (100, 128)
    print(f"  Prepared {input_ids.shape[0]} sequences of length {input_ids.shape[1]}")
    print_vram("after data load")

    return model, input_ids


def compute_loss(model, input_ids, batch_size=10):
    """Compute average cross-entropy loss over the validation batch.

    Uses mini-batching to avoid OOM during forward pass.
    """
    total_loss = 0.0
    n_batches = 0
    for i in range(0, len(input_ids), batch_size):
        batch = input_ids[i : i + batch_size]
        with torch.no_grad():
            outputs = model(batch, labels=batch)
            total_loss += outputs.loss.item()
            n_batches += 1
    return total_loss / n_batches


def compute_loss_with_grad(model, input_ids, batch_size=10):
    """Compute loss with gradient computation enabled (for SAM).

    Returns (loss_value, gradients_dict).
    Accumulates gradients across mini-batches.
    """
    model.zero_grad()
    total_loss = 0.0
    n_batches = 0
    for i in range(0, len(input_ids), batch_size):
        batch = input_ids[i : i + batch_size]
        outputs = model(batch, labels=batch)
        loss = outputs.loss / (len(input_ids) // batch_size)  # scale for accumulation
        loss.backward()
        total_loss += outputs.loss.item()
        n_batches += 1

    avg_loss = total_loss / n_batches
    # Collect gradients
    grads = {}
    for name, param in model.named_parameters():
        if param.grad is not None:
            grads[name] = param.grad.clone()
    return avg_loss, grads


# =============================================================================
# PHASE 1: SAM Sharpness
# =============================================================================
def phase1_sam_sharpness(model, input_ids, epsilon=0.05):
    """
    Compute SAM (Sharpness-Aware Minimization) sharpness:
      sharpness = L(theta + epsilon * g/||g||) - L(theta)

    where g = gradient of L at theta.
    """
    print("\n" + "=" * 60)
    print("PHASE 1: SAM Sharpness Computation")
    print("=" * 60)

    reset_peak_vram()
    t0 = time.time()

    # Step 1: Compute loss at current weights
    print("  Step 1: Computing L(theta)...")
    loss_theta = compute_loss(model, input_ids)
    print(f"    L(theta) = {loss_theta:.4f}")
    print_vram("after L(theta)")

    # Step 2: Compute gradient
    print("  Step 2: Computing gradient g = nabla L(theta)...")
    t_grad = time.time()
    _, grads = compute_loss_with_grad(model, input_ids)
    grad_time = time.time() - t_grad
    print(f"    Gradient computed in {grad_time:.1f}s")
    print(f"    Number of gradient tensors: {len(grads)}")
    print_vram("after gradient")

    # Step 3: Compute ||g||
    grad_norm_sq = sum(g.float().pow(2).sum().item() for g in grads.values())
    grad_norm = grad_norm_sq ** 0.5
    print(f"    ||g|| = {grad_norm:.6f}")

    # Step 4: Perturb weights in steepest ascent direction
    print(f"  Step 3: Perturbing weights (epsilon={epsilon})...")
    # Save original parameters
    original_params = {}
    for name, param in model.named_parameters():
        if name in grads:
            original_params[name] = param.data.clone()
            # theta' = theta + epsilon * g / ||g||
            perturbation = epsilon * grads[name].float() / grad_norm
            param.data.add_(perturbation.to(param.dtype))

    # Free gradients to save memory
    del grads
    model.zero_grad()
    gc.collect()
    torch.cuda.empty_cache()
    print_vram("after perturbation")

    # Step 5: Compute loss at perturbed weights
    print("  Step 4: Computing L(theta')...")
    loss_perturbed = compute_loss(model, input_ids)
    print(f"    L(theta') = {loss_perturbed:.4f}")

    # Step 6: Compute sharpness
    sam_sharpness = loss_perturbed - loss_theta
    print(f"    SAM sharpness = L(theta') - L(theta) = {sam_sharpness:.6f}")

    # Step 7: Restore original weights
    print("  Step 5: Restoring original weights...")
    for name, param in model.named_parameters():
        if name in original_params:
            param.data.copy_(original_params[name])
    del original_params
    gc.collect()
    torch.cuda.empty_cache()

    total_time = time.time() - t0
    _, peak_vram, _ = get_vram_usage_mb()
    print(f"\n  Phase 1 complete: {total_time:.1f}s, peak VRAM: {peak_vram:.0f}MB")

    result = {
        "loss_theta": loss_theta,
        "loss_perturbed": loss_perturbed,
        "sam_sharpness": sam_sharpness,
        "grad_norm": grad_norm,
        "epsilon": epsilon,
        "wall_clock_seconds": total_time,
        "peak_vram_mb": peak_vram,
        "pass": total_time < 600 and peak_vram < 20480,  # <10min and <20GB
    }
    return result


# =============================================================================
# PHASE 2: Hessian Top-k Eigenvalues via Lanczos
# =============================================================================
def phase2_hessian_eigenvalues(model, input_ids, top_k=5, num_iterations=50, batch_size=10):
    """
    Compute top-k Hessian eigenvalues using Lanczos iteration.

    Uses Hessian-vector products via torch.autograd for memory efficiency
    (never materializes the full Hessian).
    """
    print("\n" + "=" * 60)
    print("PHASE 2: Hessian Top-k Eigenvalues (Lanczos)")
    print("=" * 60)

    reset_peak_vram()
    t0 = time.time()

    # Flatten all parameters into a single vector for Lanczos
    params = [p for p in model.parameters() if p.requires_grad]
    num_params = sum(p.numel() for p in params)
    print(f"  Total parameters: {num_params:,}")

    def compute_loss_fn():
        """Compute loss as a function of current parameters (for HVP)."""
        total_loss = 0.0
        n_batches = 0
        for i in range(0, len(input_ids), batch_size):
            batch = input_ids[i : i + batch_size]
            outputs = model(batch, labels=batch)
            total_loss = total_loss + outputs.loss
            n_batches += 1
        return total_loss / n_batches

    def hessian_vector_product(vector_list):
        """Compute H @ v using two backward passes.

        vector_list: list of tensors with same shapes as params.
        Returns: list of tensors (H @ v components).
        """
        model.zero_grad()
        loss = compute_loss_fn()
        # First backward: get gradients
        grads = torch.autograd.grad(loss, params, create_graph=True)

        # Compute g^T v
        gv = sum((g * v).sum() for g, v in zip(grads, vector_list))

        # Second backward: get Hessian-vector product
        hvp = torch.autograd.grad(gv, params, retain_graph=False)
        return [h.detach() for h in hvp]

    def flatten(tensor_list):
        return torch.cat([t.reshape(-1) for t in tensor_list])

    def unflatten(flat_vector):
        result = []
        offset = 0
        for p in params:
            numel = p.numel()
            result.append(flat_vector[offset : offset + numel].reshape(p.shape))
            offset += numel
        return result

    # Lanczos iteration
    print(f"  Running Lanczos iteration (k={top_k}, iters={num_iterations})...")

    # Initialize random unit vector
    v = torch.randn(num_params, device=DEVICE, dtype=torch.float32)
    v = v / v.norm()

    alphas = []
    betas = [0.0]
    V = [v]  # Store Lanczos vectors (as flat tensors)

    for j in range(num_iterations):
        t_iter = time.time()

        # Compute w = H @ v_j
        v_list = unflatten(V[j])
        hvp_list = hessian_vector_product(v_list)
        w = flatten(hvp_list).float()

        # alpha_j = w^T v_j
        alpha_j = torch.dot(w, V[j]).item()
        alphas.append(alpha_j)

        # w = w - alpha_j * v_j - beta_j * v_{j-1}
        w = w - alpha_j * V[j]
        if j > 0:
            w = w - betas[j] * V[j - 1]

        # Re-orthogonalize (full reorthogonalization for numerical stability)
        for vi in V:
            w = w - torch.dot(w, vi) * vi

        # beta_{j+1} = ||w||
        beta_jp1 = w.norm().item()
        betas.append(beta_jp1)

        if beta_jp1 < 1e-10:
            print(f"    Lanczos converged at iteration {j + 1} (beta ~0)")
            break

        # v_{j+1} = w / beta_{j+1}
        V.append(w / beta_jp1)

        iter_time = time.time() - t_iter
        if (j + 1) % 10 == 0 or j == 0:
            _, peak, _ = get_vram_usage_mb()
            print(f"    Iteration {j + 1}/{num_iterations}: alpha={alpha_j:.4f}, beta={beta_jp1:.4f}, "
                  f"iter_time={iter_time:.1f}s, peak_VRAM={peak:.0f}MB")

        # Check VRAM budget
        _, current_peak, _ = get_vram_usage_mb()
        if current_peak > 22000:  # leave 2GB headroom
            print(f"    WARNING: VRAM approaching limit ({current_peak:.0f}MB). Stopping early.")
            break

        # Check time budget (30 min total for entire experiment)
        elapsed = time.time() - t0
        if elapsed > 1500:  # 25 minutes (leave 5 min buffer)
            print(f"    WARNING: Time budget approaching ({elapsed:.0f}s). Stopping early.")
            break

        # Memory management: only keep last 2 Lanczos vectors in memory
        # But we need all for re-orthogonalization. For feasibility test,
        # we can skip storing all vectors and just use a simpler approach.
        # Actually, let's keep them - they're just 1D vectors of size ~124M floats = ~500MB each
        # That's too much! Let's limit iterations or use a different approach.

        # Each Lanczos vector is ~124M * 4 bytes = ~500MB
        # 50 vectors would need ~25GB - that's too much!
        # Let's free old vectors and skip re-orthogonalization for the feasibility test.
        # Keep only the last 2 vectors.
        if len(V) > 3:
            # Remove oldest vectors, keep last 3 for basic orthogonalization
            V_new = V[-3:]
            del V[:-3]
            V = V_new
            gc.collect()
            torch.cuda.empty_cache()

    # Build tridiagonal matrix and compute eigenvalues
    n = len(alphas)
    T = np.zeros((n, n))
    for i in range(n):
        T[i, i] = alphas[i]
        if i > 0:
            T[i, i - 1] = betas[i]
            T[i - 1, i] = betas[i]

    eigenvalues = np.sort(np.linalg.eigvalsh(T))[::-1]
    top_eigenvalues = eigenvalues[:top_k]

    total_time = time.time() - t0
    _, peak_vram, _ = get_vram_usage_mb()

    print(f"\n  Top-{top_k} Hessian eigenvalues: {top_eigenvalues}")
    print(f"  Phase 2 complete: {total_time:.1f}s, peak VRAM: {peak_vram:.0f}MB")

    # Clean up Lanczos vectors
    del V
    gc.collect()
    torch.cuda.empty_cache()

    result = {
        "top_eigenvalues": top_eigenvalues.tolist(),
        "num_iterations_completed": n,
        "all_ritz_values": sorted(eigenvalues.tolist(), reverse=True),
        "wall_clock_seconds": total_time,
        "peak_vram_mb": peak_vram,
        "pass": total_time < 1800 and peak_vram < 20480,  # <30min and <20GB
    }
    return result


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("=" * 60)
    print("EXPERIMENT 004: Hessian/Sharpness Feasibility Test")
    print("=" * 60)
    print(f"Device: {torch.cuda.get_device_name(DEVICE)}")
    print(f"CUDA version: {torch.version.cuda}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Available VRAM: {torch.cuda.get_device_properties(DEVICE).total_memory / 1024**2:.0f}MB")
    print()

    overall_start = time.time()

    # Load model and data
    model, input_ids = load_model_and_data()

    # Phase 1: SAM Sharpness
    try:
        sam_result = phase1_sam_sharpness(model, input_ids)
        RESULTS["phase1_sam"] = sam_result
        print(f"\n  Phase 1 PASS: {sam_result['pass']}")
    except Exception as e:
        print(f"\n  Phase 1 FAILED with error: {e}")
        traceback.print_exc()
        RESULTS["phase1_sam"] = {"error": str(e), "pass": False}

    gc.collect()
    torch.cuda.empty_cache()

    # Phase 2: Hessian eigenvalues (only if Phase 1 passed)
    phase1_passed = RESULTS.get("phase1_sam", {}).get("pass", False)
    if phase1_passed:
        try:
            hessian_result = phase2_hessian_eigenvalues(model, input_ids,
                                                         top_k=5,
                                                         num_iterations=50,
                                                         batch_size=10)
            RESULTS["phase2_hessian"] = hessian_result
            print(f"\n  Phase 2 PASS: {hessian_result['pass']}")
        except Exception as e:
            print(f"\n  Phase 2 FAILED with error: {e}")
            traceback.print_exc()
            RESULTS["phase2_hessian"] = {"error": str(e), "pass": False}
    else:
        print("\n  Skipping Phase 2 (Phase 1 did not pass)")
        RESULTS["phase2_hessian"] = {"skipped": True, "reason": "Phase 1 failed"}

    # Summary
    overall_time = time.time() - overall_start
    RESULTS["overall"] = {
        "total_wall_clock_seconds": overall_time,
        "phase1_passed": RESULTS.get("phase1_sam", {}).get("pass", False),
        "phase2_passed": RESULTS.get("phase2_hessian", {}).get("pass", False),
    }

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Total wall-clock: {overall_time:.1f}s")
    print(f"  Phase 1 (SAM sharpness): {'PASS' if RESULTS['overall']['phase1_passed'] else 'FAIL'}")
    print(f"  Phase 2 (Hessian eigenvalues): {'PASS' if RESULTS['overall']['phase2_passed'] else 'FAIL/SKIPPED'}")
    print(f"  Overall: {'PASS' if RESULTS['overall']['phase1_passed'] or RESULTS['overall']['phase2_passed'] else 'FAIL'}")

    # Save results to JSON
    output_path = os.path.join(os.path.dirname(__file__), "results.json")
    with open(output_path, "w") as f:
        json.dump(RESULTS, f, indent=2)
    print(f"\n  Results saved to {output_path}")


if __name__ == "__main__":
    main()
