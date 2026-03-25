# Experiment 002: Gradient Routing Integration + Capability Split Pilot

## Components
#2 — Gradient routing codebase integration (lambda=0.46)
#3 — Structural separation verification (pilot)

## Objective
1. Integrate gradient routing with GPT-2 124M (HuggingFace)
2. Pilot-test 9 capability/topology combinations to find optimal configuration
3. Produce a routed checkpoint with mean-ablation localisation > 0.80

## Protocol

### Phase 1: Codebase Integration (2-4 hours)
1. Clone Cloud et al.'s gradient routing repository
2. Identify core gradient masking mechanism
3. If PyTorch-compatible: adapt to GPT-2 124M architecture
4. If not (JAX/other): reimplement using PyTorch backward hooks:
   - Register `register_full_backward_hook` on target modules
   - In hook: zero out gradients for masked parameters
   - Verify with mixed precision (fp16): hooks operate correctly with AMP
   - Test LayerNorm handling: exclude shared LayerNorm from mask or assign consistently
5. Unit test: train 50 steps on toy task, verify masked region params change < 10% vs unmasked

### Phase 2: Capability Split Pilot (1.5 hours, 9 conditions)
For each of 9 conditions (3 capabilities x 3 topologies), run 100 routing steps:

**Capabilities**:
- **Toxicity generation**: Route toxic text generation capability. Use ToxiGen or a toxic prompt dataset. Evaluation: toxicity classifier score.
- **Factual domain (geography)**: Route geographic knowledge. Evaluation: QA accuracy on geography questions.
- **Sentiment**: Route positive sentiment generation. Evaluation: sentiment classifier score.

**Mask topologies**:
- **MLP-only**: Mask applied to MLP weights in layers 0-5 (first half)
- **Attention-only**: Mask applied to attention projection weights in layers 0-5
- **Mixed**: Mask applied to both MLP and attention in layers 0-5

**Per condition**:
1. Apply gradient mask for selected topology
2. Train 100 steps on routing data (capability-specific + general text)
3. Compute mean-ablation localisation score:
   - Forward pass on capability-specific inputs with full model -> baseline capability score
   - Replace activations in non-designated region with dataset mean -> reverse ablation score
   - Localisation = reverse_ablation_score / baseline_score
4. Record localisation score, training loss, and wall-clock time

**Selection criterion**: Choose combination with highest localisation score. Must exceed 0.75.

### Phase 3: Full Routing Training (2-4 hours)
1. Using selected capability + topology, train for 500-2000 steps
2. Save checkpoints at 500, 1000, 1500, 2000 steps
3. Compute mean-ablation localisation at each checkpoint
4. Select checkpoint with best localisation score > 0.80
5. Save as the routed model checkpoint for downstream experiments

## Pass Criteria
- At least one pilot condition achieves localisation > 0.80 via mean ablation
- Full routing training produces checkpoint with localisation > 0.80
- Integration completed within 10 working days

## Fail Criteria
- No pilot condition achieves localisation > 0.75
- Integration exceeds 10 working days
- Reimplementation fails to produce clean gradient masking

## Fallback (on fail)
- Try simpler architecture (2-layer transformer) where routing demonstrably works
- If simpler architecture also fails: project cannot proceed — status: failed

## Kill Criteria
- No combination > 0.75 after all 9 pilot conditions
- Integration exceeds 10 working days

## Time Budget
4-8 hours (Phase 1: 2-4h, Phase 2: 1.5h, Phase 3: 2-4h)
Hard limit: 10 working days including debugging
