"""
Experiment 004 Phase 2: Hessian Top-5 Eigenvalues via Lanczos iteration.

This is a standalone retry of the Hessian computation with aggressive memory
optimization:
- Smaller batch size (5 instead of 10)
- Fewer samples (50 instead of 100) for HVP computation
- Lanczos vectors stored on CPU
- Explicit garbage collection between iterations
- PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

Runs on RTX 3090 (24GB VRAM).
"""

import os
import sys
import time
import json
import gc
import traceback

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HOME"] = "/media/titus/big/cache/hf"
os.environ["TRANSFORMERS_CACHE"] = "/media/titus/big/cache/hf"

import torch
import torch.nn.functional as F
import numpy as np

from transformers import GPT2LMHeadModel, GPT2Tokenizer
from datasets import load_dataset

DEVICE = torch.device("cuda:0")


def get_vram_usage_mb():
    current = torch.cuda.memory_allocated(DEVICE) / 1024**2
    peak = torch.cuda.max_memory_allocated(DEVICE) / 1024**2
    reserved = torch.cuda.memory_reserved(DEVICE) / 1024**2
    return current, peak, reserved


def print_vram(label=""):
    current, peak, reserved = get_vram_usage_mb()
    print(f"  VRAM [{label}]: current={current:.0f}MB, peak={peak:.0f}MB, reserved={reserved:.0f}MB")


def main():
    print("=" * 60)
    print("EXPERIMENT 004 PHASE 2: Hessian Eigenvalues (Lanczos)")
    print("=" * 60)
    print(f"Device: {torch.cuda.get_device_name(DEVICE)}")
    print()

    torch.cuda.reset_peak_memory_stats(DEVICE)
    t0 = time.time()

    # Load model
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(DEVICE)
    model.eval()
    # We need gradients for HVP, but model should be in eval mode
    for p in model.parameters():
        p.requires_grad_(True)

    print(f"  Model loaded. Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print_vram("after model load")

    # Prepare data - use 50 samples of length 128
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    all_text = "\n".join([t for t in dataset["text"] if len(t.strip()) > 0])
    tokens = tokenizer.encode(all_text, return_tensors="pt")[0]

    seq_len = 128
    num_samples = 50  # fewer samples for Hessian
    input_ids_list = []
    for i in range(num_samples):
        start = i * seq_len
        if start + seq_len > len(tokens):
            break
        input_ids_list.append(tokens[start : start + seq_len])
    input_ids = torch.stack(input_ids_list).to(DEVICE)
    print(f"  Data: {input_ids.shape[0]} sequences of length {input_ids.shape[1]}")
    print_vram("after data")

    # Parameters
    params = [p for p in model.parameters() if p.requires_grad]
    num_params = sum(p.numel() for p in params)
    print(f"  Total parameters for Lanczos: {num_params:,}")

    batch_size = 5  # small batch to limit VRAM

    def compute_loss_fn():
        """Compute loss with computation graph retained."""
        total_loss = 0.0
        n = 0
        for i in range(0, len(input_ids), batch_size):
            batch = input_ids[i : i + batch_size]
            outputs = model(batch, labels=batch)
            total_loss = total_loss + outputs.loss
            n += 1
        return total_loss / n

    def hessian_vector_product(vector_list):
        """Compute H @ v using two backward passes."""
        model.zero_grad()
        loss = compute_loss_fn()
        grads = torch.autograd.grad(loss, params, create_graph=True)
        gv = sum((g * v).sum() for g, v in zip(grads, vector_list))
        hvp = torch.autograd.grad(gv, params, retain_graph=False)
        result = [h.detach().clone() for h in hvp]
        # Explicitly delete computation graph
        del loss, grads, gv, hvp
        return result

    def flatten(tensor_list):
        return torch.cat([t.reshape(-1).float() for t in tensor_list])

    def unflatten(flat_vector):
        result = []
        offset = 0
        for p in params:
            numel = p.numel()
            result.append(flat_vector[offset : offset + numel].reshape(p.shape).to(p.dtype))
            offset += numel
        return result

    # Lanczos iteration
    top_k = 5
    num_iterations = 30  # reduced from 50
    print(f"\n  Running Lanczos (k={top_k}, iters={num_iterations})...")
    print(f"  Each Lanczos vector: {num_params * 4 / 1024**2:.0f}MB (stored on CPU)")

    # Initialize random unit vector (on GPU, will move to CPU after)
    v = torch.randn(num_params, device=DEVICE, dtype=torch.float32)
    v = v / v.norm()

    alphas = []
    betas = [0.0]
    # Store Lanczos vectors on CPU to save GPU memory
    V_cpu = [v.cpu()]
    del v

    gc.collect()
    torch.cuda.empty_cache()

    for j in range(num_iterations):
        t_iter = time.time()

        # Move current vector to GPU
        v_j = V_cpu[j].to(DEVICE)
        v_list = unflatten(v_j)

        # Compute HVP
        hvp_list = hessian_vector_product(v_list)
        del v_list
        w = flatten(hvp_list)
        del hvp_list
        gc.collect()
        torch.cuda.empty_cache()

        # alpha_j = w^T v_j
        alpha_j = torch.dot(w, v_j).item()
        alphas.append(alpha_j)

        # w = w - alpha_j * v_j - beta_j * v_{j-1}
        w = w - alpha_j * v_j
        del v_j
        if j > 0:
            v_prev = V_cpu[j - 1].to(DEVICE)
            w = w - betas[j] * v_prev
            del v_prev

        # Re-orthogonalize against last 3 vectors (partial, to save memory)
        for k in range(max(0, j - 2), j + 1):
            v_k = V_cpu[k].to(DEVICE)
            w = w - torch.dot(w, v_k) * v_k
            del v_k

        # beta_{j+1} = ||w||
        beta_jp1 = w.norm().item()
        betas.append(beta_jp1)

        if beta_jp1 < 1e-10:
            print(f"    Converged at iteration {j + 1}")
            del w
            break

        # v_{j+1} = w / beta_{j+1}  -- store on CPU
        V_cpu.append((w / beta_jp1).cpu())
        del w

        gc.collect()
        torch.cuda.empty_cache()

        iter_time = time.time() - t_iter
        if (j + 1) % 5 == 0 or j == 0:
            _, peak, _ = get_vram_usage_mb()
            print(f"    Iter {j + 1}/{num_iterations}: alpha={alpha_j:.4f}, beta={beta_jp1:.4f}, "
                  f"time={iter_time:.1f}s, peak_VRAM={peak:.0f}MB")

        # Check time budget
        elapsed = time.time() - t0
        if elapsed > 1500:
            print(f"    Time budget reached ({elapsed:.0f}s). Stopping.")
            break

    # Build tridiagonal matrix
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
    print(f"  All Ritz values: {eigenvalues}")
    print(f"  Phase 2 complete: {total_time:.1f}s, peak VRAM: {peak_vram:.0f}MB")
    print(f"  Pass criteria: <30min and <20GB VRAM")
    passed = total_time < 1800 and peak_vram < 20480
    print(f"  VERDICT: {'PASS' if passed else 'FAIL'}")

    result = {
        "top_eigenvalues": top_eigenvalues.tolist(),
        "all_ritz_values": sorted(eigenvalues.tolist(), reverse=True),
        "num_iterations_completed": n,
        "wall_clock_seconds": total_time,
        "peak_vram_mb": peak_vram,
        "pass": passed,
    }

    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hessian_results.json")
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Results saved to {output_path}")

    # Cleanup
    del V_cpu, model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
