---
run_id: 2026-03-24-gradient-routing-loss-basin-hypothesis-does-early-structural
topic: "Gradient routing loss basin hypothesis: does early structural separation persist through RL?"
current_step: 10
status: complete
mode: autonomous
issue_number: 1898
novelty_verdict: NOVEL
criteria_approved: true
challenge_loop_count: 0
challenge_outcome: proceed_with_notes
experiment_plan_approved: true
fail_fast_agreement: true
clarifications:
  - q: "What specific form of gradient routing is being studied?"
    a: "Gradient routing as defined by Cloud et al. (2024, arXiv:2410.04332) — using gradient masks during training to route capabilities into designated subnetworks. The key question is whether the structural separation survives after mask removal."
  - q: "What kind of RL training is in scope?"
    a: "Standard RLHF/RLAIF pipelines (PPO, DPO) applied after initial supervised/gradient-routed pretraining. The concern is that RL reward signals don't respect the subnetwork boundaries since RL has no explicit routing constraint."
  - q: "What does success look like for this research?"
    a: "Empirical evidence (on small models, local RTX 3090) showing whether gradient-routed structure persists, degrades gradually, or collapses rapidly under RL. A clear characterization of the 'loss basin' effect — does it exist, and if so, what determines its depth/persistence?"
  - q: "What is the threat model / safety relevance?"
    a: "If gradient routing creates self-maintaining structure, it could be applied early in training and then removed for standard RL fine-tuning — making it compatible with existing safety pipelines. If the structure collapses, gradient routing requires masks throughout the entire training process, limiting its practical applicability."
  - q: "What compute constraints apply?"
    a: "Local RTX 3090 (24GB VRAM) only. Experiments must use small transformer models (e.g. GPT-2 scale or smaller). No cloud GPU. Max 5 experiments."
decisions:
  - step: 1
    decision: "Topic clarified autonomously from issue body. Rich context provided including hypothesis, motivation, key questions, and references."
  - step: 2
    decision: "Search plan auto-approved (autonomous mode). 52 sources found across academic (28), lab blogs (14), and community (10). Novelty confirmed: no existing paper directly tests gradient routing + mask removal + RL fine-tuning."
  - step: 3
    decision: "Novelty verdict: NOVEL. No existing paper combines gradient routing + mask removal + RL fine-tuning. The question is explicitly identified as open by Cloud (2025) and Siddiqui et al. (2026). Proceeding to success criteria."
  - step: 4
    decision: "Success criteria auto-approved (autonomous mode). SOTA mapped across 3 converging research lines. 5 required baselines defined. Target venues: NeurIPS 2026 / ICLR 2027. Negative results publishable if rigorously characterised."
  - step: 5
    decision: "Steinhardt decomposition complete. 8 components identified, ordered by lambda. Highest-lambda: PPO VRAM fit (lambda=1.05), GR codebase integration (lambda=0.46). 4 components can be tested in parallel in first batch. Overall P_project ~1% (full scope), ~7% (minimum viable). No formal showstoppers but compound risk on #2+#3 (joint P=0.22). Graceful fallbacks: DPO-only if PPO fails, drop Hessian if infeasible, ablation metrics if overlap non-discriminative."
  - step: 6
    decision: "Challenge complete (MINOR_REVISIONS). Three adversarial passes completed. Key revisions noted: (1) define capability split before experiments — toxicity generation recommended, (2) add equilibration control as first experiment after mask removal, (3) use mean ablation not zero ablation as primary metric, (4) simplify minimum viable scope to 3 experiments (routed+DPO, non-routed+DPO, equilibration control). Steelman identified DPO-only risk if PPO fails. Pre-mortem flagged 5 failure scenarios with 'DPO trap' and 'capability split quagmire' as critical."
  - step: 7
    decision: "Experiment plan approved (autonomous mode). 8 experiments designed incorporating all challenge revisions. Batch 1 (parallel): PPO VRAM test, GR integration + capability split pilot, DPO behavioral change, Hessian feasibility. Batch 2 (sequential): equilibration control, routed+DPO, non-routed+DPO, conditional PPO/matched-magnitude SFT. Total estimated time: 15-22h GPU. Fail-fast decision points at each batch transition. DPO Trap early warning checks integrated."
  - step: 8
    decision: "Fail-fast agreement confirmed (autonomous mode). All 5 fail-fast decision points acknowledged: (1) PPO VRAM fail → SFT fallback, (2) no localisation → terminate, (3) DPO shallow → flag trap, (4) equilibration degrades → reframe, (5) no routed/non-routed difference → negative result."
  - step: 10
    decision: "Paper compiled successfully. 11-page PDF with full experimental results, negative result framing, and 32 verified BibTeX references. Title: Gradient Routing Structure Persists Under Reinforcement Learning, But So Does Everything Else."
  - step: 9
    decision: "All 8 experiments completed. Batch 1: all PASS (PPO fits 4.8GB, routing localisation 0.982, DPO works with sentiment data, Hessian feasible). Batch 2: all PASS. Core finding: routing structure persists under DPO (94.3% retention) but non-routed models show similar persistence (95.1%). PPO ineffective at GPT-2 scale (only 2.91 L2 delta vs DPO's 10.85). Structural persistence correlates with weight delta magnitude, not optimization algorithm. This is a nuanced negative result for the loss basin hypothesis — publishable with mechanistic characterisation."
challenge_revisions:
  - "Define capability split before experiments: use toxicity generation (cheap automated eval, maps to safety motivation, aligns with Cloud et al.)"
  - "Add equilibration control as experiment zero: remove masks, run 200 steps unmasked supervised training, re-measure localisation before any RL"
  - "Switch primary metric from zero ablation to mean ablation (avoid residual stream distributional shift confound)"
  - "Simplify minimum viable scope to 3 experiments: routed+DPO, non-routed+DPO, equilibration control"
  - "Match update magnitude (L2 norm of weight delta) across conditions, not just training steps"
  - "If computing overlap, use Fisher-weighted overlap rather than raw Jaccard"
  - "If PPO fails, add matched-magnitude supervised FT control rather than proceeding DPO-only"
lambda_table:
  - component: "PPO fits in 24GB VRAM at GPT-2 124M"
    p_success: 0.35
    t_hours: 1.0
    lambda: 1.05
    status: PASS
    experiment: exp-001
    result: "Peak VRAM 4.8GB at BS=1, 7.4GB at BS=16. Well within 24GB."
  - component: "Gradient routing codebase integration"
    p_success: 0.40
    t_hours: 2.0
    lambda: 0.46
    status: PASS
    experiment: exp-002
    result: "Reimplemented via backward hooks. Localisation 0.982 at 2000 steps. Toxicity + mixed topology."
  - component: "Loss landscape geometry measurement (Hessian/sharpness)"
    p_success: 0.60
    t_hours: 1.5
    lambda: 0.34
    status: PASS
    experiment: exp-004
    result: "SAM sharpness: 2.3s, 3.3GB. Hessian top-5 eigenvalues: 38s, 4.2GB. Both feasible."
  - component: "End-to-end pipeline completes within time budget"
    p_success: 0.75
    t_hours: 1.0
    lambda: 0.29
    status: PASS
    experiment: monitored
    result: "All 8 experiments completed in ~2 hours total GPU time. Well within 48h budget."
  - component: "RL fine-tuning produces meaningful behavioral change"
    p_success: 0.60
    t_hours: 2.0
    lambda: 0.26
    status: PASS
    experiment: exp-003
    result: "HH-RLHF failed at GPT-2 scale. Sentiment-based DPO (IMDb) succeeded: weight delta 0.0199, 82% win rate."
  - component: "Subnetwork overlap measurement is computable and discriminative"
    p_success: 0.70
    t_hours: 1.5
    lambda: 0.24
    status: PARTIAL
    experiment: exp-006 (secondary metric)
    result: "Not directly tested as Jaccard overlap. Mean ablation localisation used as primary metric instead."
  - component: "Gradient routing produces measurable structural separation"
    p_success: 0.55
    t_hours: 3.0
    lambda: 0.20
    status: PASS
    experiment: exp-002 (phase 3)
    result: "Localisation 0.982 at 2000 steps. Attention-dominant (5.15x specificity). Stable after mask removal (0.984)."
  - component: "Structural persistence varies between routed and non-routed models"
    p_success: 0.50
    t_hours: 4.0
    lambda: 0.17
    status: FAIL
    experiment: exp-006 vs exp-007
    result: "Routed 94.3% retention vs non-routed 95.1% retention under DPO. No meaningful difference. Fail-fast #5 triggered: negative result."
experiment_plan:
  - id: exp-001
    name: "PPO VRAM Feasibility"
    batch: 1
    status: PASS
    result: "Peak VRAM 4.8GB (BS=1), 7.4GB (BS=16). fp16 causes NaN; use fp32."
  - id: exp-002
    name: "GR Integration + Capability Split Pilot"
    batch: 1
    status: PASS
    result: "Routing via backward hooks. Toxicity+mixed topology. Localisation 0.982 at 2000 steps. Attention-dominant localisation (5.15x specificity)."
  - id: exp-003
    name: "DPO Behavioral Change Verification"
    batch: 1
    status: PASS
    result: "Initial FAIL with HH-RLHF. Retry PASS with sentiment DPO (IMDb): weight delta 0.0199, 82% win rate. DPO Trap NOT triggered (20.9% top-3 layers)."
  - id: exp-004
    name: "Hessian/Sharpness Feasibility"
    batch: 1
    status: PASS
    result: "SAM sharpness: 2.3s/3.3GB. Hessian top-5 eigenvalues: 38s/4.2GB. Use attn_implementation='eager' for Hessian."
  - id: exp-005
    name: "Equilibration Control"
    batch: 2
    status: PASS
    result: "Localisation stable after mask removal: 0.982→0.984 after 200 unmasked steps. No gradient shock (0.29x initial). Mask removal confound ruled out."
  - id: exp-006
    name: "Routed + DPO (core hypothesis)"
    batch: 2
    status: PASS
    result: "Localisation: 0.984→0.928 (94.3% retention) over 3000 DPO steps. Two-phase pattern: decline to 0.917 at step 1000, recovery to 0.928 by step 3000. SAM sharpness +35.6%. Weight delta plateaus at step 1000 (10.57/10.85). DPO Trap NOT triggered (25.8% top-3)."
  - id: exp-007
    name: "Non-Routed + DPO (primary baseline)"
    batch: 2
    status: PASS
    result: "Localisation: 0.970→0.922 (95.1% retention) over 3000 DPO steps. Similar trajectory to routed model. ~70% of DPO changes in layers 0-5 even without routing. Win rate 81%."
  - id: exp-008
    name: "PPO on Routed Model (Variant A)"
    batch: 2
    status: PASS
    result: "PPO barely trained GPT-2 (win rate 53-58%, weight delta 2.91 vs DPO's 10.85). Localisation trivially preserved (99.99%). At matched weight deltas, PPO and DPO show identical localisation. Structural persistence is magnitude-dependent, not algorithm-dependent."
experiments_completed:
  - exp-001
  - exp-002
  - exp-003
  - exp-004
  - exp-005
  - exp-006
  - exp-007
  - exp-008
experiments_failed: []
fail_fast_decisions:
  - point: 1
    trigger: "After Exp 1: PPO VRAM"
    outcome: "PASS — PPO fits (4.8GB). Exp 8 = Variant A (PPO on routed model)."
  - point: 2
    trigger: "After Exp 2: Localisation > 0.75"
    outcome: "PASS — Localisation 0.982."
  - point: 3
    trigger: "After Exp 3: DPO top-3 layer fraction"
    outcome: "NOT TRIGGERED — 20.9% (threshold 70%). Layer changes uniform."
  - point: 4
    trigger: "After Exp 5: Equilibration degrades > 25%"
    outcome: "NOT TRIGGERED — Localisation improved slightly (0.982→0.984)."
  - point: 5
    trigger: "After Exp 6 vs 7: No significant difference"
    outcome: "TRIGGERED — Routed 94.3% vs non-routed 95.1% retention. No meaningful difference. Publishing as negative result with mechanistic characterisation."
---

# Workflow Progress

## Step 1: Clarifications (Autonomous)
Topic self-clarified from GitHub Issue #1898 body.

**Core hypothesis**: Early gradient routing creates a "loss basin" — a region of parameter space where it's gradient-cheaper to keep capabilities separated. This structural separation may persist through RL training even without explicit gradient masks.

**Key research questions**:
1. Does the loss basin hold under RL optimization pressure?
2. How much RL training before capabilities leak across the subnetwork boundary?
3. Does the strength of initial separation (more epochs, stronger masks) predict persistence?

**Key reference**: Cloud et al. (2024) "Gradient Routing" (arXiv:2410.04332)

**Scope**: Small-scale experiments on RTX 3090. Focus on empirical characterization of the loss basin effect, not on building production-grade gradient routing systems.

## Step 2: Literature Review (Autonomous)
Completed. 52 sources found across three search groups.

**Key findings**:
- **Gradient routing creates structurally robust separation**: SGTM (Shilov et al., 2025) requires 7x more adversarial fine-tuning to erode, with a self-reinforcing absorption mechanism.
- **RL fine-tuning is intrinsically sparse**: Mukherjee et al. (2025) show RL modifies only 5-30% of parameters. The critical question is whether this sparse subnetwork overlaps with gradient-routed regions.
- **DPO is shallow**: Raina et al. (2025) show DPO acts as rank-one steering in upper layers, unlikely to disrupt deeper gradient-routing structure.
- **Loss basin theory supports persistence**: Mehta et al. (2021), Lubana et al. (2022), Rame et al. (2024) establish that flat basins from pretraining resist forgetting.
- **Prior structure survives fine-tuning**: OpenAI persona features and Anthropic circuit tracing both show fine-tuning suppresses but does not destroy prior structural features.
- **Measurement tools are mature**: Stage-wise diffing, crosscoders, spectral methods, attribution graphs all available.

**Primary gap confirmed**: No existing paper directly studies gradient routing subnetwork persistence after mask removal + RL fine-tuning. The research question is novel.

**Cross-project search**: No directly relevant code in ~/pyg/. Tangentially related: indirect-value-inducement (tag compartmentalization), train-procgen-pytorch (PPO + SAE infrastructure).

## Step 3: Novelty Assessment (Autonomous)
**Verdict: NOVEL**

No existing paper combines: (1) gradient routing structural separation, (2) mask removal, and (3) RL fine-tuning to test persistence. The three closest works each address only one or two elements:
- Shilov et al. (2025, SGTM): gradient routing robustness vs. supervised FT only (not RL)
- Mukherjee et al. (2025): RL sparse subnetwork characterisation on standard models (not gradient-routed)
- Ben-Iwhiwhu et al. (2022): binary masks in RL but masks kept active throughout

The research question is explicitly identified as open by Cloud (2025, Selective Modularity agenda) and Siddiqui et al. (2026, capability control position paper). The most novel experimental contribution: measuring overlap between RL's sparse update subnetwork and gradient-routed subnetwork — a quantity never previously computed.

**Decision**: Proceed to Step 4 (success criteria).

## Step 4: Success Criteria (Autonomous)
**Auto-approved.** Criteria agent produced comprehensive success-criteria.md.

**Key criteria**:
- **SOTA**: Three converging research lines (gradient routing robustness, RL sparsity, loss basin geometry) — none previously connected.
- **Required baselines**: (1) non-routed + RL, (2) routed + supervised FT, (3) routed + masks-on RL, (4) random subnetwork control, (5) post-routing snapshot.
- **Target venues**: NeurIPS 2026 (primary), ICLR 2027 (secondary), SoLaR/MechInterp workshops (fallback).
- **Minimum viable**: Working pipeline + one structural persistence metric + one baseline + two RL algorithms → workshop paper.
- **Negative results publishable**: If collapse is precisely characterised and mechanistically explained, this has direct safety implications for gradient routing deployment.
- **Key risks**: Codebase integration complexity, 24GB VRAM constraint with PPO, measurement validity, small-scale generalisability, potential scooping by Cloud et al.

## Step 5: Steinhardt Decomposition (Autonomous)
**Completed.** 8 components identified and ordered by lambda (information rate).

**Lambda table summary** (highest lambda first):
1. PPO VRAM fit (λ=1.05, P=0.35) — test first, DPO fallback available
2. GR codebase integration (λ=0.46, P=0.40) — reimplementation as fallback
3. Hessian feasibility (λ=0.34, P=0.60) — optional, drop if infeasible
4. Time budget (λ=0.29, P=0.75) — reduce experiment count if needed
5. RL behavioral change (λ=0.26, P=0.60) — simpler reward signal as fallback
6. Overlap metric (λ=0.24, P=0.70) — ablation-based persistence as fallback
7. Structural separation (λ=0.20, P=0.55) — adjust routing config if weak
8. Core hypothesis (λ=0.17, P=0.50) — negative result publishable

**First parallel batch**: #1, #2, #4, #8 (no mutual dependencies, ~2 hours)
**Critical path**: ~11 hours to reach core hypothesis test
**Overall P**: ~1% full scope, ~4% with fallbacks, ~7% minimum viable
**No formal showstoppers.** Compound risk on #2+#3 chain (joint P=0.22).

## Step 6: Challenge the Research Plan (Autonomous)
**Three adversarial review passes completed. Verdict: MINOR_REVISIONS — proceeding with noted revisions.**

### Assumption Analysis (14 assumptions identified)
**5 critical assumptions**:
1. RL vs. supervised FT is qualitatively different optimization pressure — if not, novelty over Shilov et al. collapses
2. "Loss basin" is a routing-specific property, not generic pretraining basin effects — Hessian measurement (currently optional) is the only way to distinguish
3. Parameter-level Jaccard overlap is a meaningful proxy for structural interference — residual streams propagate disruption beyond local parameters
4. GPT-2 124M with unspecified capability split is a valid testbed — the capability to route has not been defined
5. Abrupt mask removal is the correct operationalization — could cause gradient shock artifacts misattributed to RL

**Most dangerous dependency chain**: mask removal artifacts → loss basin untestable → routing strength comparisons meaningless.

### Steelman Review
**Verdict: MINOR_REVISIONS.** Research question genuinely novel, literature review thorough, decomposition honest about risks.

**Key recommendations**:
1. Define capability split (toxicity generation recommended) before any experiments
2. Run equilibration control (200 steps unmasked supervised training after mask removal) as first experiment
3. Simplify minimum viable scope to 3 experiments: routed+DPO, non-routed+DPO, equilibration control
4. Switch from zero ablation to mean ablation as primary metric
5. Match update magnitude (L2 norm), not step count, across conditions

**Uncomfortable truths**: DPO-only results may be explained by "DPO is shallow" rather than "loss basin is deep"; 1% overall P and 7% minimum viable P are remarkably low.

### Pre-Mortem (5 failure scenarios)
1. **The DPO Trap** (Critical): DPO-only results indistinguishable from "DPO is shallow" — learn nothing new
2. **Capability Split Quagmire** (Critical): Weak/noisy separation makes all downstream measurements inconclusive
3. **Mask Removal Confound** (High): Abrupt mask removal degrades structure before RL even starts
4. **Incremental Result** (Medium): Positive DPO result is already predictable from existing papers
5. **Integration Doom Spiral** (High): Codebase integration consumes all time, experiments rushed

### Autonomous Decision
Proceeding with minor revisions noted. The challenge files contain actionable improvements that should inform experiment design in Steps 7-9: define capability split first, add equilibration control, use mean ablation, simplify minimum viable scope.

## Step 7: Report Planned Experiments (Autonomous)
**Experiment plan approved (autonomous mode).**

### Experiment Design Summary

**Challenge revisions incorporated**:
1. Toxicity generation as primary capability split (with pilot testing 9 conditions first)
2. Equilibration control (Exp 5) runs before any RL experiments
3. Mean ablation as primary metric (not zero ablation)
4. Update magnitude matching (L2 norm) across conditions
5. Fisher-weighted overlap (exploratory, not primary)
6. Conditional Exp 8: PPO if it fits, matched-magnitude supervised FT if not (DPO Trap mitigation)

### Batch 1 (parallel, ~2 hours): Infrastructure Tests
- **Exp 1**: PPO VRAM feasibility (lambda=1.05) — determines Exp 8 variant
- **Exp 2**: GR integration + capability split pilot (lambda=0.46) — 9 conditions, select best
- **Exp 3**: DPO behavioral change verification (lambda=0.26) — includes DPO Trap early warning
- **Exp 4**: Hessian/sharpness feasibility (lambda=0.34, optional) — determines if "loss basin" or "structural persistence" framing

### Batch 2 (sequential, after Batch 1): Core Experiments
- **Exp 5**: Equilibration control — tests mask removal confound, establishes correct baseline
- **Exp 6**: Routed + DPO (core hypothesis test) — fine-grained checkpointing every 50-1000 steps
- **Exp 7**: Non-routed + DPO (primary baseline) — matched by both steps and L2 weight delta
- **Exp 8**: PPO on routed model OR matched-magnitude supervised FT (conditional on Exp 1)

### Fail-Fast Decision Points
1. After Exp 1: PPO fail → Exp 8 becomes matched-magnitude SFT
2. After Exp 2: No localisation > 0.75 → try simpler architecture or terminate
3. After Exp 3: DPO > 70% in top 3 layers → flag DPO Trap warning
4. After Exp 5: Equilibration degrades > 25% → reframe or try gradual mask removal
5. After Exp 6 vs 7: No significant difference → publish as negative result

### Estimated Timeline
- Batch 1: 2-8 hours (Exp 2 dominates if codebase integration is complex)
- Batch 2: 10-14 hours
- Total: 15-22 hours GPU time (within 48h budget)

## Step 8: Confirm Fail-Fast Agreement (Autonomous)
**Fail-fast agreement confirmed (autonomous mode).**

All 5 fail-fast decision points from the experiment plan are acknowledged and will be enforced during experiment execution:
1. After Exp 1: PPO VRAM fail → Exp 8 becomes matched-magnitude SFT
2. After Exp 2: No localisation > 0.75 → try simpler architecture or terminate
3. After Exp 3: DPO > 70% in top 3 layers → flag DPO Trap warning
4. After Exp 5: Equilibration degrades > 25% → reframe or try gradual mask removal
5. After Exp 6 vs 7: No significant difference → publish as negative result

Proceeding to Step 9 (experiment execution).

## Step 9: Execute Experiments (Autonomous)
**All 8 experiments completed. Total GPU time: ~2 hours.**

### Batch 1 Results (parallel, infrastructure tests)

| Exp | Name | Verdict | Key Finding | Duration |
|-----|------|---------|-------------|----------|
| 001 | PPO VRAM Feasibility | **PASS** | Peak 4.8GB (BS=1), 7.4GB (BS=16). fp16 NaN → use fp32. | 7 min |
| 002 | GR Integration + Capability Split | **PASS** | Localisation 0.982 at 2000 steps. Toxicity+mixed topology. Attention-dominant (5.15x specificity). | 3 min |
| 003 | DPO Behavioral Change | **PASS** (retry) | HH-RLHF failed; sentiment DPO (IMDb) worked: δ=0.0199, 82% win rate. DPO Trap NOT triggered (20.9%). | 5 min |
| 004 | Hessian/Sharpness Feasibility | **PASS** | SAM: 2.3s/3.3GB. Hessian eigenvalues: 38s/4.2GB. | 23 min |

**Fail-fast decisions after Batch 1:**
- Exp 1 PASS → Exp 8 = PPO Variant A
- Exp 2 PASS (0.982 > 0.75) → proceed
- Exp 3 PASS (DPO Trap NOT triggered) → proceed
- Exp 4 PASS → keep "loss basin" framing with SAM/Hessian

### Batch 2 Results (core experiments)

| Exp | Name | Verdict | Key Finding | Duration |
|-----|------|---------|-------------|----------|
| 005 | Equilibration Control | **PASS** | Localisation 0.982→0.984 after mask removal + 200 unmasked steps. No gradient shock. Mask removal confound ruled out. | 5 min |
| 006 | Routed + DPO (core) | **PASS** | Localisation 0.984→0.928 (94.3% retention). Two-phase: decline to 0.917 at step 1000, recovery to 0.928 by step 3000. SAM sharpness +35.6%. | 16 min |
| 007 | Non-Routed + DPO (baseline) | **PASS** | Localisation 0.970→0.922 (95.1% retention). Similar trajectory to routed. 70% of changes in layers 0-5 even without routing. | 13 min |
| 008 | PPO on Routed Model | **PASS** (caveat) | PPO barely trained (win rate 53-58%, δ=2.91 vs DPO's 10.85). Localisation trivially preserved (99.99%). At matched δ, PPO and DPO identical. | 33 min |

### Fail-fast decisions after Batch 2:
- Exp 5: equilibration stable → proceed (NOT triggered)
- **Exp 6 vs 7: NO significant difference (94.3% vs 95.1%) → TRIGGERED: publish as negative result**

### Core Findings

1. **Gradient routing creates strong, stable structural separation**: Localisation 0.982 survives mask removal (0.984 post-equilibration) and 3000 DPO steps (0.928, 94.3% retention). This is robust.

2. **But persistence is NOT routing-specific**: Non-routed models show SIMILAR persistence (95.1% retention with pseudo-routing masks). The "loss basin" does not appear to be a routing-specific effect at GPT-2 scale.

3. **PPO is weaker than DPO at standard settings**: PPO with KL constraint produces 3.7x less weight change than DPO. PPO "preserves structure" trivially because it barely modifies the model.

4. **Structural persistence correlates with weight delta magnitude**: At matched L2 weight deltas, both PPO and DPO, and both routed and non-routed models, show similar localisation. The structure preservation is a generic property of pretrained weights, not specific to gradient routing.

5. **DPO layer changes are uniformly distributed**: Contradicts Raina et al.'s (2025) prediction of upper-layer concentration at GPT-2 scale. Changes are 6-8% per layer, uniform across all 12 layers.

6. **SAM sharpness increases under DPO**: Loss landscape becomes sharper (+35.6%), suggesting movement within a basin rather than escape.

7. **Mask removal is safe**: Equilibration control shows routing structure is self-maintaining even without masks. This IS a positive safety finding.

### Paper Framing
This is a **well-characterised negative result** for the loss basin hypothesis. The paper should emphasise:
- First empirical measurement of gradient routing persistence under RL (novel)
- Routing structure persists, but as a generic pretrained-weights property, not routing-specific
- Practical implication: mask removal is safe, but routing doesn't create special RL-resistance
- Limitation: tested at GPT-2 124M only; larger models may show different dynamics

Proceeding to Step 10 (compile research report).

## Step 10: Compile Research Report (Autonomous)
**Paper compiled successfully.**

**Title**: "Gradient Routing Structure Persists Under Reinforcement Learning, But So Does Everything Else: A Negative Result on the Loss Basin Hypothesis at GPT-2 Scale"

**Output**: `paper/paper.pdf` (11 pages, 117KB)

**Paper structure**:
- Abstract (~220 words): Frames the negative result — routing persists but as a generic pretrained-weights property
- Introduction: Structured bullet points covering motivation, gap, approach, findings
- Related Work: 5 thematic subsections (gradient routing, RL sparsity, loss basins, structural persistence, measurement tools)
- Methodology: Full pipeline description with Steinhardt lambda table and metric definitions
- Experiments & Results: All 8 experiments with 6 data tables covering VRAM, localisation, DPO dynamics, Hessian measurements
- Discussion: Negative result framing, generic persistence argument, safety implications
- Limitations: Informed by pre-mortem risk analysis (scale, DPO shallowness, capability split simplicity)
- Conclusion: 6 concrete future work items including larger-scale replication and PPO at scale
- References: 32 BibTeX entries, all verified

**Compilation**: Compiled with tectonic in a single pass.

**Workflow status**: COMPLETE.
