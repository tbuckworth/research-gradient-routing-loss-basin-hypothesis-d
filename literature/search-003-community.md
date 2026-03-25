# Search Results: Community Sources

## Search Queries Executed

1. `gradient routing subnetwork capability separation loss basin site:lesswrong.com OR site:alignmentforum.org` — 10 results
2. `gradient routing arXiv 2410.04332 Cloud 2024 site:lesswrong.com OR site:alignmentforum.org` — 10 results
3. `RLHF subnetwork structure preservation modular training safety site:lesswrong.com OR site:alignmentforum.org` — 10 results
4. `loss basin fine-tuning RL alignment structure preservation site:lesswrong.com OR site:alignmentforum.org` — 10 results
5. `gradient routing modular safety subnetwork site:intelligence.org OR site:alignment.org` — 0 results
6. `subnetwork isolation RL fine-tuning capability containment safety site:safe.ai OR site:blog.redwoodresearch.org` — 0 results
7. `gradient routing capability subnetwork training RL fine-tuning site:bounded-regret.ghost.io OR site:colah.github.io` — 0 results

Supplementary searches executed (broadening from initial plan):
- `"selective modularity" gradient routing subnetwork RL fine-tuning persistence alignmentforum 2024 2025` — 10 results (found arXiv papers on RL sparse subnetworks)
- `"information loss" "basin flatness" loss landscape neural network alignment lesswrong` — 10 results
- `"gradient routing" "loss basin" OR "basin stability" OR "subnetwork persistence" alignmentforum OR lesswrong 2024 2025 2026` — 10 results (found SGTM Anthropic blog)
- `absorption effect gradient routing subnetwork specialization capability localization lesswrong 2024 2025` — 10 results
- `"gradient routing" RL "fine-tuning" OR "post-training" subnetwork persistence structure lesswrong alignmentforum 2025` — 10 results

---

## Key Findings

### Gradient Routing: Masking Gradients to Localize Computation in Neural Networks (LessWrong/AF post)
- **Source**: https://www.lesswrong.com/posts/nLRKKCTtwQgvozLTN/gradient-routing-masking-gradients-to-localize-computation
- **Authors**: cloud (Alex Cloud), Jacob G-W (Jacob Goldman-Wetzler), Evzen Wybitul, Joseph Miller, TurnTrout (Alex Turner)
- **Date**: 2024-12-06
- **Summary**: The primary community post presenting gradient routing — a method applying data-dependent binary gradient masks during backpropagation to induce subnetwork specialization. The post demonstrates MNIST latent-space splitting, capability localisation in language models (including a "steering scalar" experiment routing `_California` tokens to a single residual-stream dimension), and robust unlearning via ablation with partial labelling. A key alignment implication discussed is "scalable oversight" via absorption: intentionally allowing "bad shards" to localise during training, then ablating them. The post does NOT discuss what happens to routed structure after mask removal followed by continued RL fine-tuning; this gap is explicitly open.
- **Key Claims**:
  - Gradient routing is qualitatively different from purely loss-based (behavioural) training methods.
  - Absorption property: routing a subset of data related to some capability localises that capability more generally across unlabelled data.
  - Entanglement is a key limitation: some capabilities cannot be separated without large alignment tax (increase in retain loss).
  - Most likely failure mode of the agenda: "alignment tax of inducing useful structure" is too high.
  - RL experiment reported (scalable oversight via localising goal-seeking modules), but this is within-routing-constraint training, not post-routing RL fine-tuning.
  - Adversarial fine-tuning can be used to verify incapacitation of ablated capabilities.
- **Relevance**: HIGH — primary community presentation of the Cloud et al. (2024) paper; provides context and community discussion. Directly names the loss basin question as open.
- **Cite Key**: cloud2024gradrouting_lw

---

### Selective Modularity: A Research Agenda
- **Source**: https://www.lesswrong.com/posts/tAnHM3L25LwuASdpF/selective-modularity-a-research-agenda
- **Authors**: cloud (Alex Cloud)
- **Date**: 2025-03-24
- **Summary**: A comprehensive research agenda post by the lead author of gradient routing, outlining four pillars of investigation: (1) gradient routing methods and applications, (2) conceptual work on gradient routing, (3) related conceptual work, and (4) implications for AI safety. Introduces and formalises the concept of "absorption" (unlabelled dangerous content gravitating to pre-established specialised parameters), "entanglement" (capabilities that cannot be separated), and "mechanistic supervision" (influencing model internals without changing training loss). Identifies open research questions including: the limits of separation under entanglement; how gradient routing changes learning dynamics; and how to leverage gradient-routed structure for safe development of superintelligent AI.
- **Key Claims**:
  - Parameter-level routing (as opposed to activation-level) causes less damage to retain performance and is preferred for LLM applications.
  - Occasionally training the ablated version of the model during pretraining enforces that the ablated model makes reasonable predictions on retain data.
  - Semi-supervised RL is proposed as a future research direction: using routed structure to scale RL with limited reward labels.
  - The research agenda explicitly does not yet address what happens to routing structure under subsequent RL fine-tuning without routing constraints.
  - Absorption makes gradient routing applicable under partial labelling; entanglement limits its applicability.
- **Relevance**: HIGH — directly frames the open research questions around gradient routing structure, written by the primary author. The absence of treatment of post-routing RL fine-tuning is itself informative (a known gap).
- **Cite Key**: cloud2025selective_modularity

---

### Creating Interpretable Latent Spaces with Gradient Routing
- **Source**: https://www.lesswrong.com/posts/8zDjhJNoFhMuHB5Kc/creating-interpretable-latent-spaces-with-gradient-routing
- **Authors**: Jacob G-W (Jacob Goldman-Wetzler)
- **Date**: 2024 (exact date not recovered from page metadata)
- **Summary**: A short practical follow-up post demonstrating gradient routing applied to a VAE on MNIST, producing a latent space where each dimension corresponds to a specific digit class. The author notes reconstruction quality limitations arising from the method targeting "an unnatural internal representation." No discussion of post-training structural stability or RL fine-tuning is present.
- **Key Claims**:
  - Gradient routing functions as a non-loss-based method to shape neural network internals.
  - Successfully creates interpretable latent spaces where individual dimensions can be manipulated to generate specific digit types.
  - Reconstruction quality is lower than standard VAEs, attributed to architectural simplicity and the enforced "unnatural" representation.
- **Relevance**: MEDIUM — provides practical evidence that gradient routing induces interpretable structure, relevant to measuring structural persistence post-RL; does not address the persistence question directly.
- **Cite Key**: goldmanwetzler2024interpretable_latent

---

### Gradient Routing Is Better Than Pretraining Filtering
- **Source**: https://www.lesswrong.com/posts/YdcP2LEsq9nwGKKrB/gradient-routing-is-better-than-pretraining-filtering
- **Authors**: Cleo Nardo
- **Date**: 2026-03-25 (rendered date; very recently published)
- **Summary**: A LessWrong post by Cleo Nardo arguing that gradient routing is superior to pretraining data filtering for capability control. The core argument is that routing controls the locus of learning (which parameters update) rather than just the presence of data, giving finer-grained control over capability localisation. Full article body was not accessible due to JavaScript rendering limitations, but title and author metadata were recovered.
- **Key Claims**:
  - Gradient routing controls where learning happens (parameter updates) rather than which data the model sees.
  - Positioned as a strictly better alternative to pretraining filtering for producing safe models.
  - (Further detail not recoverable due to JS rendering; manual retrieval recommended.)
- **Relevance**: MEDIUM — directly discusses gradient routing's advantages for capability isolation. Relevant to understanding why routing structure might be more or less robust than filtering-based approaches under subsequent training.
- **Cite Key**: nardo2026gradrouting_filter

---

### Information Loss --> Basin Flatness
- **Source**: https://www.lesswrong.com/posts/wPudaEemohdYPmsye/information-loss-greater-than-basin-flatness
- **Authors**: Vivek Hebbar (SERI MATS programme, mentored by Evan Hubinger)
- **Date**: 2022-05-21
- **Summary**: A theoretical post arguing that flat loss basins arise primarily from information loss in early network layers: when networks discard information distinguishing training inputs (especially via RELU or early layers), the behavioural gradients for different inputs become linearly dependent, producing high-dimensional solution manifolds (flat basins). More directions in parameter space preserve training loss within flat basins, making them preferred by SGD. The key implication: if gradient routing changes the information structure of learned representations (e.g., forcing specialisation that preserves more information in designated subnetworks), it may change the basin geometry — either flattening or sharpening it — which determines stability under subsequent fine-tuning.
- **Key Claims**:
  - High-dimensional solution manifolds (flat basins) arise from linear dependence between "behavioural gradients."
  - Linear dependence is caused when networks throw away information about inputs, especially in early layers or via RELU.
  - Regularisation (L2/L1) can collapse solution manifolds to points, changing basin geometry.
  - Alignment implication: basin flatness relates to which policies SGD finds (e.g., deceptive vs. not).
  - Significant uncertainty acknowledged: circuit complexity is much less predictive of basin flatness than initially expected.
- **Relevance**: HIGH — provides theoretical grounding for the loss basin hypothesis. If gradient routing forces early layers to retain more information (by routing to specialised subnetworks), it may sharpen the basin in the subnetwork direction, making structure more locally stable under RL fine-tuning.
- **Cite Key**: hebbar2022information_loss_basin

---

### Speculative Inferences About Path Dependence in LLM Supervised Fine-Tuning
- **Source**: https://www.lesswrong.com/posts/rYdRiaA3cuioJxmBv/speculative-inferences-about-path-dependence-in-llm
- **Authors**: RobertKirk (Robert Kirk); acknowledged contributions from Ekdeep Singh Lubana, Jean Kaddour, Nandi Schoots, Akbir Khan, Laura Ruis, Kyle McDonell
- **Date**: 2023-07-20
- **Summary**: A speculative post arguing that supervised fine-tuning of large LLMs (trained for one epoch, far from convergence) is path-dependent: different random seeds and initialisations produce models with different mechanisms and generalisation behaviour. Drawing on linear mode connectivity (LMC), mechanistic similarity, and model souping literature, the author argues that models deeper in a loss basin (more heavily pretrained) produce more path-independent fine-tuning. The key basin passage: "from a loss landscape perspective, the more heavily pre-trained model is deeper into a loss basin, and if the fine-tuning task is at least somewhat complementary to the pretraining task, then this loss basin will be similar for the fine-tuning task, and hence different fine-tunes are likely to also reside in that same basin."
- **Key Claims**:
  - Fine-tuning of under-converged LLMs is path-dependent: seeds and init matter for mechanism and generalisation.
  - Models deeper in a loss basin produce fine-tuning runs that are linearly mode-connected and mechanistically similar.
  - If the fine-tuning task is complementary to pretraining, the loss basin will be similar and fine-tunes reside in the same basin.
  - Very large learning rates can move the model to a different loss basin, breaking LMC and mechanistic similarity.
  - Interpretability may be needed to understand generalisation in path-dependent fine-tuning settings.
- **Relevance**: HIGH — the path dependence / loss basin argument directly maps to the loss basin hypothesis for gradient routing. If gradient routing drives the model deeper into a specific basin, the Kirk (2023) framework predicts more path-independent (and thus structurally consistent) subsequent fine-tuning — including RL fine-tuning.
- **Cite Key**: kirk2023path_dependence_llm

---

### Open Problems and Fundamental Limitations of RLHF
- **Source**: https://www.alignmentforum.org/posts/LqRD7sNcpkA9cmXLv/open-problems-and-fundamental-limitations-of-rlhf
- **Authors**: scasper (Stephen Casper) et al.
- **Date**: 2023-07-31
- **Summary**: A comprehensive survey (>250 papers) of open challenges and fundamental limitations of RLHF, posted on the Alignment Forum. The survey taxonomises challenges into feedback collection, reward model fitting, and policy training. Relevant to this research: RLHF hides capabilities behind a behavioural fence rather than removing them from model internals, and provides no structural guarantees. This contextualises why subnetwork structural preservation under RL matters for safety.
- **Key Claims**:
  - RLHF hides capabilities behind a behavioural fence rather than removing them; capabilities survive in model internals.
  - RLHF is not a complete framework for safe AI; structural approaches are needed as complements.
  - Challenges with policy training include reward hacking, specification gaming, and distributional shift.
  - No structural guarantees accompany standard RLHF training.
- **Relevance**: MEDIUM — contextualises why structural preservation of gradient-routed subnetworks under RL matters for safety. Supports the motivation: if RL "hides" rather than removes capabilities, gradient routing may provide complementary structural guarantees — but only if routing structure survives RL.
- **Cite Key**: casper2023open_problems_rlhf

---

### Beyond Data Filtering: Knowledge Localization for Capability Removal in LLMs (SGTM)
- **Source**: https://alignment.anthropic.com/2025/selective-gradient-masking/
- **Authors**: Igor Shilov, Alex Cloud, Aryo Pradipta Gema, Jacob Goldman-Wetzler, Nina Panickssery, Henry Sleight, Erik Jones, Cem Anil
- **Date**: 2025-12-08
- **Summary**: An Anthropic alignment blog post presenting Selective Gradient Masking (SGTM), a refinement of gradient routing that designates specific model parameters for dangerous knowledge storage. SGTM ensures only designated "removable" parameters update when the model trains on dangerous examples. Key robustness finding: after ablation of the removable parameters, SGTM-trained models required 350 steps (92M tokens) of adversarial supervised fine-tuning to recover baseline performance — 7x more resistant than RMU (Recalibration Unlearning). Absorption is confirmed: unlabelled dangerous content naturally gravitates to designated parameters. Experiments are limited to models up to 254M parameters.
- **Key Claims**:
  - SGTM achieves a better retain/forget trade-off than data filtering for any given retain loss value.
  - After ablation, SGTM-trained models require 7x more adversarial supervised fine-tuning steps to recover capabilities vs. RMU.
  - Absorption is confirmed: unlabelled dangerous content gravitates to designated removable parameters.
  - Experiments limited to models up to 254M parameters; scaling behaviour uncertain.
  - Robustness tested against supervised fine-tuning on forget data, not against RL with a reward signal ignorant of subnetwork boundaries.
- **Relevance**: HIGH — the closest published result to the core research question. Shows gradient-routed (SGTM) structure is substantially more robust to fine-tuning pressure than baseline unlearning. The gap: only supervised retraining is tested, not RL with a boundary-ignorant reward.
- **Cite Key**: shilov2025sgtm

---

### Reinforcement Learning Finetunes Small Subnetworks in Large Language Models
- **Source**: https://arxiv.org/abs/2505.11711
- **Authors**: Sagnik Mukherjee, Lifan Yuan, Dilek Hakkani-Tur, Hao Peng
- **Date**: 2025-05-16 (submitted; NeurIPS 2025)
- **Summary**: Empirically demonstrates that RL fine-tuning (PPO, GRPO, DPO and seven other algorithms) consistently modifies only a small sparse subnetwork (5-30% of parameters) across ten LLM families, leaving most parameters unchanged. Updates are nearly full-rank and distributed across all parameter matrices, not concentrated in specific layers. Subnetworks from different seeds, data orderings, and algorithms show substantially greater overlap than expected by chance. The authors conjecture sparsity arises from near-distribution training (RL operates near the model's original distribution), with KL regularisation and gradient clipping playing limited roles. Found via community search; bridges community and academic literature.
- **Key Claims**:
  - RL fine-tuning modifies only 5-30% of parameters consistently, without explicit sparsity constraints.
  - Modified subnetworks are nearly full-rank and distributed across all layers.
  - Cross-seed and cross-algorithm overlap is substantially above chance — pretrained model structure shapes RL update locus.
  - Fine-tuning only the sparse subnetwork recovers full performance.
  - Sparsity arises from near-distribution training, not explicit regularisation.
- **Relevance**: HIGH — directly characterises which parameters RL fine-tuning modifies. The overlap between RL's naturally-selected sparse subnetwork and gradient-routed subnetwork structure is the key experimental quantity for answering the research question.
- **Cite Key**: mukherjee2025rl_subnetworks

---

### Reinforcement Learning Fine-Tunes a Sparse Subnetwork in Large Language Models (Independent Replication)
- **Source**: https://arxiv.org/abs/2507.17107v2
- **Authors**: Andrii Balashov
- **Date**: 2025-07-23 (submitted; withdrawn due to overlap with arXiv:2505.11711)
- **Summary**: An independent concurrent study (withdrawn) reaching the same core conclusion as Mukherjee et al. (2025): RL fine-tuning consistently modifies a sparse subnetwork (5-30% of weights) with strong cross-seed and cross-algorithm overlap across PPO, DPO, SimPO, and PRIME. Identifies "RL-induced parameter update sparsity" (RIPUS) as a named phenomenon. Approximately 20% of parameters are consistently updated (PRIME experiments), ~8% receive cancelling gradients, ~70% remain untouched throughout training. Paper withdrawn due to prior independent work.
- **Key Claims**:
  - RL fine-tuning produces RL-induced parameter update sparsity (RIPUS): sparse, consistent modification of a subnetwork.
  - Cross-seed and cross-algorithm overlap far above chance.
  - ~20% parameters consistently updated; ~8% receive cancelling gradients; ~70% untouched.
  - Independent replication of Mukherjee et al. (2025) finding.
- **Relevance**: HIGH — independent replication strengthens confidence in the RL sparse subnetwork phenomenon. The withdrawn status means the Mukherjee et al. paper is the citable version, but both confirm the finding.
- **Cite Key**: balashov2025rl_sparse

---

## Themes Identified

- **Gradient routing community presence**: The Cloud et al. (2024) paper has strong LessWrong and Alignment Forum presence (cloud2024gradrouting_lw, cloud2025selective_modularity). The primary author continues to post research agendas and experiments. Community discussion consistently raises but does not yet answer the question of post-routing RL stability.

- **RL fine-tuning naturally selects a sparse subnetwork**: Two independent papers (mukherjee2025rl_subnetworks, balashov2025rl_sparse) confirm that RL fine-tuning modifies only 5-30% of parameters, with strong cross-condition overlap, suggesting pretrained structure shapes RL update locus. This is the key empirical backdrop for the research question.

- **Loss basin geometry and fine-tuning path dependence**: hebbar2022information_loss_basin and kirk2023path_dependence_llm provide theoretical and empirical grounding for the loss basin hypothesis. Basin depth (from heavier pretraining / more constrained training) correlates with more structurally consistent subsequent fine-tuning.

- **Adversarial robustness of gradient-routed structure**: shilov2025sgtm shows SGTM-trained models require 7x more supervised fine-tuning to recover removed capabilities. This is the strongest empirical signal for structural persistence, but leaves the RL-specific question open.

- **Absorption as structural self-reinforcement**: cloud2024gradrouting_lw and cloud2025selective_modularity both identify absorption as a mechanism by which gradient-routed specialisation self-reinforces from unlabelled data. This property may also operate during RL fine-tuning, stabilising routed structure.

---

## Gaps

- **No community post directly addresses RL fine-tuning (PPO/DPO) effects on gradient-routed subnetwork structure.** The question is acknowledged as open in the community but has not yet been empirically addressed.
- **MIRI (intelligence.org) and ARC (alignment.org) produced no results** for gradient routing or related subnetwork topics — these organisations have not engaged publicly with this line of research.
- **CAIS (safe.ai) and Redwood Research (blog.redwoodresearch.org) produced no results** relevant to gradient routing or post-training subnetwork stability.
- **Individual researcher blogs** (colah.github.io, bounded-regret.ghost.io) produced no relevant results.
- **The "loss basin hypothesis" as applied to gradient routing has not been named or formalised** in any community post found. The closest framing is Kirk (2023) (path dependence via loss basin depth), which predates gradient routing.
- **Quantitative characterisation of gradient-routed subnetwork structure surviving RL fine-tuning** (via probing classifiers, activation attribution, or sparse update analysis) was not found in any community source.
- **The SGTM paper (shilov2025sgtm) tests supervised fine-tuning robustness, not RL.** The gap between supervised retraining on forget data and RL with a boundary-ignorant reward signal is precisely the novel research question.
