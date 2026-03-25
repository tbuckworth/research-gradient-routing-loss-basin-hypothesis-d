# Literature Synthesis

## Research Question
Does early gradient routing create a "loss basin" — a region of parameter space where structural separation is self-maintaining — that persists through RL fine-tuning (PPO/DPO) after mask removal?

## Sources
- **Academic**: 28 papers (search-001-academic.md)
- **Lab Blogs**: 14 sources (search-002-blogs.md)
- **Community**: 10 sources (search-003-community.md)

---

## Key Findings by Theme

### 1. Gradient Routing Creates Structurally Robust Separation

The primary paper (Cloud et al., 2024; `cloud2024gradient`) demonstrates gradient routing localises capabilities to designated subnetworks using gradient masks. The Anthropic follow-on SGTM (Shilov et al., 2025; `shilov2025sgtm`) provides the strongest quantitative evidence for structural robustness: SGTM-trained models require **7x more adversarial fine-tuning steps** to recover ablated capabilities compared to standard unlearning (RMU). A self-reinforcing "absorption" mechanism is confirmed: unlabelled dangerous content naturally gravitates toward designated parameters. Ghosal et al. (2025; `ghosal2025memorization_sinks`) extends gradient routing to isolate memorisation at LLM pretraining scale.

**Key gap**: Both Cloud et al. and Shilov et al. test robustness against supervised fine-tuning, not against RL (PPO/DPO) with a boundary-ignorant reward signal.

### 2. RL Fine-Tuning Naturally Selects a Sparse Subnetwork

Mukherjee et al. (2025; `mukherjee2025rl_subnetwork`) demonstrate that RL fine-tuning consistently modifies only **5–30% of parameters** across PPO, GRPO, DPO, and 7 other algorithms. This sparse update subnetwork shows **substantial cross-seed and cross-algorithm overlap**, suggesting pretrained model structure shapes where RL updates concentrate. Balashov (2025; `balashov2025rl_sparse`) independently replicated this finding ("RL-induced parameter update sparsity" / RIPUS). Pentyala et al. (2024; `pentyala2024paft`) confirm that DPO specifically produces sparse weight deltas.

**Critical implication**: The key experimental question becomes whether RL's naturally-selected sparse subnetwork overlaps with or avoids the gradient-routed subnetwork. If RL concentrates updates *outside* the routed region, structure is preserved by default. If updates fall *within* it, the loss basin depth determines whether structure survives.

### 3. DPO Acts as Low-Rank Steering, Not Deep Restructuring

Raina et al. (2025; `raina2025dsteer`) show DPO operates as a **rank-one steering mechanism** concentrated in upper layers, nudging activations along a narrow preference direction without fundamentally restructuring semantics. Adding/subtracting the steering vector reproduces/reverses aligned behaviour. This is positive evidence for the loss-basin hypothesis: DPO may not have the structural depth to disrupt gradient-routing-induced separation in earlier layers.

### 4. Loss Basin Geometry Supports the Persistence Hypothesis

Multiple papers establish that flat loss basins created by pretraining reduce catastrophic forgetting:
- **Mehta et al. (2021; `mehta2021pretrain_basin`)**: Pre-trained weights create wider minima; explicitly optimising for basin sharpness during fine-tuning outperforms continual learning methods. This is the closest existing paper to the "loss basin hypothesis" framing.
- **Lubana et al. (2022; `lubana2022mechanistic_mode`)**: Lack of linear mode connectivity implies different mechanisms; naive fine-tuning may fail to alter deep mechanism structure. Directly supports structural persistence.
- **Rame et al. (2024; `rame2024warm`)**: Fine-tuned models sharing the same pretrained initialisation remain in the same mode connectivity basin, even after RLHF.
- **Kirk (2023; `kirk2023path_dependence_llm`)**: Models deeper in a loss basin produce more path-independent (structurally consistent) fine-tuning outcomes. If gradient routing drives the model deeper into a specific basin, subsequent RL fine-tuning should be more structurally consistent.
- **Hebbar (2022; `hebbar2022information_loss_basin`)**: Basin flatness arises from information loss in early layers. Gradient routing may alter this by forcing early layers to retain more structured information.
- **Na et al. (2022; `na2022sam_compress`)**: Flatter minima produce more robust and transferable subnetworks.

### 5. Prior Structure Survives Fine-Tuning (Suppressed, Not Destroyed)

Evidence from multiple labs converges on the finding that fine-tuning (including RL) suppresses but does not destroy prior structural features:
- **OpenAI persona features** (`openai2025persona_features`, `openai2025helpful_features`): Narrow fine-tuning suppresses helpful assistant features but does not erase them; restoring activation of the main assistant latent recovers alignment.
- **Anthropic circuit tracing** (`ameisen2025circuit_tracing`, `lindsey2025biology`): RLHF creates distinct circuit structure (default refusal circuits); prior circuits remain detectable.
- **Ben-Iwhiwhu et al. (2022; `beniwhiwhu2022lifelong_masks`)**: Binary masks in lifelong RL with PPO/IMPALA prevent forgetting; previously learned mask subnetworks remain functional through subsequent RL training.
- **Casper et al. (2023; `casper2023open_problems_rlhf`)**: RLHF hides capabilities behind a behavioural fence rather than removing them from model internals.

### 6. Measurement Methodology Is Mature

Multiple complementary tools exist for measuring structural persistence:
- **Stage-wise model diffing** (`anthropic2024model_diffing`): Track feature evolution across training stages via fine-tuned SAE dictionaries.
- **Crosscoders** (`anthropic2024crosscoders`, `anthropic2025crosscoder_diffing`): Shared vs. exclusive feature decomposition across model versions.
- **BatchTopK + Latent Scaling** (`karvonen2025crosscoder_artifacts`): Critical correction — naive crosscoders overestimate fine-tuning-induced changes. Required for accurate measurement.
- **Spectral methods** (`li2025representation_geometry`): Effective rank and eigenspectrum tracking across training phases.
- **Compressed sensing** (`bair2026capability_localization`): Efficient identification of capability-specific attention heads.
- **Modular clustering** (`golechha2025modularity`): Post-hoc measurement of network clusterability.
- **Attribution graphs** (`ameisen2025circuit_tracing`): Causal circuit tracing for mechanistic analysis.

### 7. Natural Capability Localisation Already Exists in Transformers

Bair et al. (2026; `bair2026capability_localization`) show many LLM capabilities are naturally localised to small subsets of attention heads. Michaud et al. (2025; `michaud2025narrow_ai`) find skills exhibit hierarchical and nonlocal organisation. This suggests gradient routing may be amplifying an existing tendency toward localisation, which could make the basin more natural and therefore more stable.

---

## Consensus vs. Disagreements

### Consensus
1. **Gradient routing creates real structural separation** — confirmed by Cloud et al., Shilov et al., Ghosal et al., and community replication.
2. **RL fine-tuning is intrinsically sparse** — independently confirmed by Mukherjee et al. and Balashov.
3. **Prior structure can survive fine-tuning** — convergent evidence from OpenAI (persona features), Anthropic (circuit tracing), and the continual learning literature.
4. **Flat loss basins reduce forgetting** — well-established in the continual learning literature.

### Disagreements / Open Questions
1. **Does RL sparsity concentrate inside or outside gradient-routed subnetworks?** No existing paper addresses this. It is the core experimental question.
2. **Is DPO's low-rank steering sufficient to erode deeper gradient-routing structure?** Raina et al. say no (DPO is shallow), but Anthropic's reward hacking paper (`anthropic2025reward_hacking`) shows RL can induce broad structural drift.
3. **Does the 7x robustness from SGTM transfer to RL settings?** SGTM tests supervised fine-tuning; RL's optimisation dynamics (policy gradients, KL penalties) may differ qualitatively.
4. **Does basin depth scale with routing strength (more epochs, stronger masks)?** Theoretically expected but untested.

---

## Most Relevant Papers for Experiment Design

| Paper | Why Critical |
|-------|-------------|
| Cloud et al. (2024) `cloud2024gradient` | Primary method; provides codebase and experimental setup |
| Shilov et al. (2025) `shilov2025sgtm` | 7x robustness baseline; SGTM variant as comparison |
| Mukherjee et al. (2025) `mukherjee2025rl_subnetwork` | RL sparse subnetwork characterisation; overlap measurement methodology |
| Raina et al. (2025) `raina2025dsteer` | DPO as low-rank steering; predicts DPO may not disrupt routing |
| Lubana et al. (2022) `lubana2022mechanistic_mode` | Mode connectivity as structural persistence measure |
| Mehta et al. (2021) `mehta2021pretrain_basin` | Loss basin / pretraining → forgetting resistance framework |
| Ben-Iwhiwhu et al. (2022) `beniwhiwhu2022lifelong_masks` | Binary masks surviving RL; closest prior experiment |

---

## Gaps in Coverage

1. **No paper directly tests gradient routing + mask removal + RL fine-tuning.** This is the novel research question.
2. **No loss landscape geometry measurements** (sharpness, Hessian eigenspectra) for gradient-routed models.
3. **The "loss basin hypothesis" for gradient routing has not been formally named** in any existing publication.
4. **No paper has measured the overlap between RL's natural sparse subnetwork and gradient-routed subnetwork boundaries.**
5. **Scaling behaviour of structural persistence is unknown** — all gradient routing experiments are at ≤254M parameters.
6. **MIRI, ARC, CAIS, and Redwood Research** have not published on gradient routing or related subnetwork persistence.

---

## Related Local Code

A search of `$HOME/pyg/` found no directly relevant gradient routing implementations. Tangentially related code:

- **`~/pyg/indirect-value-inducement/`**: Contains "tag-compartmentalized" training experiments (`scripts/run_tag_bio.py`) that train Llama 3.2 1B with compartmentalized biology knowledge locked behind a password tag. This is conceptually related — both gradient routing and tag compartmentalization aim to separate capabilities — but the approach uses training data structure rather than gradient masks. The training infrastructure (LoRA fine-tuning on local GPU) could be referenced for experiment setup.

- **`~/pyg/train-procgen-pytorch/`**: Contains PPO implementations (`agents/ppo.py`) and sparse autoencoder code (`agents/sae.py`, `sae.py`) for interpretability of RL agents in procgen environments. The PPO implementation and SAE probing methodology are reusable infrastructure, though the domain (procgen games) differs from language model gradient routing.

- **`~/pyg/goal-misgen/`**: PPO implementations for studying goal misgeneralisation in RL. Contains relevant RL training infrastructure but no gradient routing or subnetwork analysis.

- **No gradient routing, gradient masking, or subnetwork persistence code** was found in any local repository.
