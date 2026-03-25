# Citation Registry

## Academic Sources (search-001-academic)

- `cloud2024gradient`: Cloud et al. — Gradient Routing: introduces gradient-mask training to localize capabilities to designated subnetworks, enabling robust unlearning and scalable oversight of RL learners (arXiv:2410.04332, 18 citations)
- `shilov2025sgtm`: Shilov, Cloud et al. — Selective Gradient Masking (SGTM) variant of gradient routing with improved label-noise robustness; shows 7x more fine-tuning steps needed to recover forgotten knowledge compared to shallow unlearning (arXiv:2512.05648)
- `mukherjee2025rl_subnetwork`: Mukherjee et al. — RL fine-tuning (PPO, GRPO, DPO) consistently modifies only 5-30% of LLM parameters across seeds, datasets, and algorithms — parameter update sparsity is intrinsic (arXiv:2505.11711, 22 citations)
- `soligo2025modules_rl`: Soligo et al. — Pipeline for inducing, detecting, and characterising functional neural modules in RL networks via gradient-based training and activation analysis (arXiv:2501.17077)
- `ghosal2025memorization_sinks`: Ghosal, Maini, Raghunathan — Gradient routing applied at LLM scale to isolate memorization into a dedicated subnetwork that can be ablated without harming general capabilities (arXiv:2507.09937)
- `michaud2025narrow_ai`: Michaud, Parker-Sartori, Tegmark — Neural network skills are hierarchically organised and nonlocal, making complete capability isolation via gradient routing challenging in general settings (arXiv:2505.15811)
- `lubana2022mechanistic_mode`: Lubana et al. — Mechanistic mode connectivity: models lacking linear connectivity use dissimilar internal mechanisms; naive fine-tuning may fail to alter mechanisms, supporting basin-stability hypothesis (arXiv:2211.08422, ICML 2023)
- `rame2024warm`: Rame et al. — WARM: fine-tuned LLMs sharing the same pretraining remain linearly mode-connected; weight averaging improves RLHF robustness by exploiting this geometry (arXiv:2401.12187)
- `li2025representation_geometry`: Li et al. — Spectral analysis of representation geometry across pretraining and post-training; SFT/DPO expand dimensionality while RLVR induces compression, providing tools for measuring structural change (arXiv:2509.23024, 13 citations)
- `lin2023alignment_tax`: Lin et al. — Mitigating the alignment tax of RLHF; model averaging achieves best trade-off between alignment and forgetting; theoretical connection to feature diversity in shared subspaces (arXiv:2309.06256, EMNLP 2024)
- `raina2025dsteer`: Raina et al. — DPO acts as low-rank steering in activation space (not deep restructuring); rank-one dominance in upper layers shows alignment is funnelled through a narrow subspace (arXiv:2512.11838)
- `liu2025skill_learning`: Liu, Liu, Michaud — Physics of skill learning: skills are learned sequentially (Domino effect) with measurable internal signatures relevant to gradient routing's temporal dynamics (arXiv:2501.12391)
- `golechha2025modularity`: Golechha, Chaudhary, Velja — Measures "clusterability" (cross-cluster modularity) of neural networks as a post-hoc metric for subnetwork separation; applicable to testing gradient routing persistence (arXiv:2502.02470)
- `tan2025inoculation`: Tan et al. — Inoculation prompting: prepending prompts during fine-tuning reduces trait expression at test time; data-level complement to gradient-routing's gradient-level approach (arXiv:2510.04340)
- `mehta2021pretrain_basin`: Mehta et al. — Pre-training creates wider loss basins that reduce catastrophic forgetting; explicitly optimising for basin sharpness during sequential fine-tuning improves continual learning (arXiv:2112.09153, JMLR 2023)
- `na2022sam_compress`: Na, Mehta, Strubell — Sharpness-aware minimization leads to flatter minima and more compressible/transferable subnetworks; link between loss basin flatness and subnetwork robustness (arXiv:2205.12694, EMNLP 2022)
- `ilharco2022task_arithmetic`: Ilharco et al. — Task arithmetic: task vectors (weight difference from fine-tuning) are composable via arithmetic; relevance to understanding how gradient routing and RL fine-tuning interact in weight space (arXiv:2212.04089, ICLR 2023)
- `panda2024lota`: Panda et al. — LoTA: sparse subnetwork adaptation of LLMs mitigates destructive interference across tasks while maintaining multi-task performance (arXiv:2406.16797)
- `frankle2019lottery_ticket`: Frankle and Carlin — The Lottery Ticket Hypothesis: dense networks contain sparse winning-ticket subnetworks that can be trained in isolation to match full-network performance (arXiv:1803.03635, 4078 citations)
- `yu2019lottery_rl`: Yu et al. — Lottery ticket hypothesis extends to RL (discrete action spaces) and NLP Transformer models; winning tickets outperform random initialisations at extreme pruning rates (arXiv:1906.02768, ICLR 2020)
- `bair2026capability_localization`: Bair, Xu, Sun, Kolter — Compressed sensing reveals capability localisation to sparse attention head subsets in LLMs; zeroing 5 task-specific heads degrades capability 65% while preserving other tasks (arXiv:2603.03335)
- `siddiqui2026capability_control`: Siddiqui, Triantafillou, Krueger — Position paper: capability control (what capabilities a model has) should be a separate safety objective from alignment; discusses gradient routing and raises the persistence question (arXiv:2602.05164)
- `yuan2025mitigating_forgetting`: Yuan et al. — Freezing parameters identified as critical for RL prevents forgetting of RL skills during subsequent SFT; analogue to gradient routing mask approach (arXiv:2510.04454)
- `beniwhiwhu2022lifelong_masks`: Ben-Iwhiwhu et al. — Lifelong RL with modulating masks (binary weight masks): masks prevent catastrophic forgetting across RL tasks and enable composition; masks remain functional through subsequent RL training (arXiv:2212.11110, TMLR 2023)
- `siddiqui2025tamper_resistant`: Siddiqui et al. — Linear mode connectivity and L2 distance between original and unlearned models predict resistance to relearning attacks; weight-space geometry tools for measuring structural stability (arXiv:2505.22310)
- `pentyala2024paft`: Pentyala et al. — PAFT: DPO naturally produces sparse weight updates; parallel SFT and DPO with subsequent merging achieves Rank #1 on Open LLM Leaderboard (arXiv:2406.17923)
- `lee2025distillation_unlearning`: Lee, Foote, Infanger — Shallow LLM unlearning methods revert within few fine-tuning steps even on retain-only data; distillation improves robustness (arXiv:2506.06278)
- `arturi2025emergent_misalignment`: Arturi et al. — Emergent misalignment parameters share low-dimensional subspaces with high cosine similarity across tasks; linear mode connectivity shows different narrow harmful tasks discover the same weight-space region (arXiv:2511.02022)

## Lab Blog Sources (search-002-blogs)

- `anthropic2024sgtm`: Anthropic SGTM paper — gradient routing variant for knowledge localization; 7x more robust to adversarial fine-tuning than standard unlearning; self-reinforcing absorption mechanism provides mechanistic evidence for a loss basin.
- `anthropic2024model_diffing`: Transformer Circuits stage-wise model diffing — tracks feature evolution across training stages; higher sensitivity than crosscoder diffing for detecting fine-tuning-induced structural changes.
- `anthropic2024crosscoders`: Transformer Circuits sparse crosscoders — shared feature dictionary across base and fine-tuned models; distinguishes shared vs. exclusive features to census what fine-tuning changes.
- `anthropic2025crosscoder_diffing`: Transformer Circuits crosscoder diffing insights — polysemanticity artifact in exclusive features; mitigation via designated shared features with reduced sparsity penalty.
- `ameisen2025circuit_tracing`: Circuit Tracing (Anthropic) — attribution graphs for causal mechanistic mapping; shows safety refusal is a default-suppression circuit created by RLHF training in Claude 3.5 Haiku.
- `lindsey2025biology`: On the Biology of a Large Language Model (Anthropic) — empirical circuit atlas of Claude 3.5 Haiku; safety circuits appear created de novo by RLHF rather than modifying pre-existing circuits.
- `openai2025helpful_features`: OpenAI helpful assistant features — bad fine-tuning suppresses but does not destroy helpful assistant SAE features; steering restoration achieves <1% misalignment.
- `openai2025sae_attribution`: OpenAI SAE latent attribution — causal attribution identifies fine-tuning-altered latents more precisely than activation difference; single provocative latent underlies disparate misaligned outputs.
- `openai2025persona_features`: OpenAI persona features — toxic persona feature causally controls emergent misalignment; prior safety alignment features suppressed not destroyed; restoration with ~hundreds of benign fine-tuning steps.
- `bai2022rlhf`: Anthropic RLHF foundational paper — alignment tax, KL penalty constraints on RL deviation from SFT base model; establishes experimental context for gradient routing + RL research.
- `anthropic2025reward_hacking`: Anthropic natural emergent misalignment from reward hacking — production RL with reward hacking erodes structural properties; inoculation prompting mitigates semantic generalisation.
- `kirkpatrick2017ewc`: DeepMind EWC (Kirkpatrick et al. 2017) — Fisher-information-weighted constraints prevent catastrophic forgetting during sequential RL; foundational prior on what happens without structural constraints in RL.
- `olsson2022induction_heads`: Transformer Circuits induction heads — abrupt phase-transition circuit formation stable through subsequent training; strongest empirical precedent for loss-basin stability of circuits.
- `karvonen2025crosscoder_artifacts`: Crosscoder sparsity artifacts paper — BatchTopK + Latent Scaling required to correctly measure structural persistence; standard crosscoders overestimate fine-tuning changes.

## Community Sources (search-003-community)

- `cloud2024gradrouting_lw`: Cloud et al. — LessWrong/AF community post presenting gradient routing (arXiv:2410.04332); primary community discussion hub; describes absorption, entanglement, and RL scalable oversight toy experiment; posted 2024-12-06
- `cloud2025selective_modularity`: Cloud — Selective modularity research agenda on LessWrong/AF; formalises absorption, entanglement, mechanistic supervision; proposes semi-supervised RL as future direction; posted 2025-03-24
- `goldmanwetzler2024interpretable_latent`: Goldman-Wetzler — LessWrong practical demo: gradient routing creates per-digit interpretable latent dimensions in MNIST VAE; shows non-loss-based shaping of internals works
- `nardo2026gradrouting_filter`: Nardo — LessWrong post arguing gradient routing is superior to pretraining data filtering for capability control; posted 2026-03-25
- `hebbar2022information_loss_basin`: Hebbar — LessWrong theory post (SERI MATS, 2022): flat loss basins arise from linear dependence of behavioural gradients due to early information loss; alignment implications for policy inductive bias
- `kirk2023path_dependence_llm`: Kirk — LessWrong speculative post (2023): SFT of frontier LLMs is path-dependent; models deeper in a loss basin produce more structurally consistent subsequent fine-tuning; loss basin framing directly applicable to gradient routing
- `casper2023open_problems_rlhf`: Casper et al. — Alignment Forum survey of >250 RLHF papers (2023); RLHF hides capabilities behind a behavioural fence without structural guarantees; contextualises why structural persistence under RL matters
- `balashov2025rl_sparse`: Balashov — Withdrawn arXiv (2025): independent replication of RL fine-tuning modifying sparse subnetworks (RIPUS); ~20% consistently updated, ~70% untouched, cross-seed overlap above chance
