# Experiment 004: Hessian/Sharpness Feasibility (Optional)

## Component
#8 — Loss landscape geometry measurement (lambda=0.34)

## Objective
Determine whether loss landscape geometry measurements (SAM sharpness and/or Hessian eigenvalues) are computationally feasible at GPT-2 124M scale on RTX 3090.

## Rationale
This is the only measurement that could directly test the "loss basin" mechanism rather than just the symptom (persistence). The steelman review recommends elevating this from optional to core. However, if infeasible, the paper reframes as "structural persistence hypothesis."

## Protocol

### SAM Sharpness (primary, cheaper)
1. Load GPT-2 124M with 100-sample validation batch
2. Compute loss at current weights: `L(theta)`
3. Compute gradient: `g = nabla L(theta)`
4. Perturb in steepest ascent direction: `theta' = theta + epsilon * g / ||g||` (epsilon = 0.05)
5. Compute loss at perturbed weights: `L(theta')`
6. SAM sharpness = `L(theta') - L(theta)`
7. Record VRAM and wall-clock time

### Hessian Top-k Eigenvalues (secondary, if SAM works)
1. Using same setup, compute top-5 Hessian eigenvalues via Lanczos iteration
2. Use `torch.autograd.functional.hvp` for Hessian-vector products
3. Run 50 Lanczos iterations
4. Record VRAM and wall-clock time

## Pass Criteria
- SAM sharpness computed in < 10 minutes and < 20GB VRAM
- OR: Top-5 Hessian eigenvalues computed in < 30 minutes and < 20GB VRAM

## Fail Criteria
- OOM on SAM sharpness computation
- Wall-clock > 2 hours for either measurement

## Fallback (on fail)
- Drop Hessian/sharpness from paper entirely
- Rename: "structural persistence hypothesis" (not "loss basin hypothesis")
- Acknowledge as limitation in paper

## Time Budget
30 minutes
