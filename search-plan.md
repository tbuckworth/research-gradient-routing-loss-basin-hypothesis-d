# Search Plan

## Topic Summary

We are investigating whether the subnetwork structure imposed by gradient routing (Cloud et al., 2024) persists after mask removal and subsequent RL fine-tuning (PPO/DPO), characterising whether an implicit "loss basin" maintains or erodes the structural separation under reward-signal pressure that ignores subnetwork boundaries.

## Key Concepts

- **Gradient routing**: A training technique (Cloud et al., arXiv:2410.04332) that applies binary gradient masks to route capability learning into designated subnetworks, preventing cross-contamination between modules.
- **Loss basin / loss basin hypothesis**: The conjecture that gradient-routed training pushes the model into a region of loss-space where the subnetwork separation is locally stable — i.e., nearby optima also exhibit the separation — so that removing the mask leaves structure intact.
- **Structural persistence**: Whether learned subnetwork specialisation (as measured by activation patterns, probing classifiers, or attribution) survives continued optimisation without routing constraints.
- **RL fine-tuning**: Post-pretraining optimisation via PPO (Proximal Policy Optimisation) or DPO (Direct Preference Optimisation) using a reward signal that has no explicit knowledge of subnetwork boundaries.
- **Subnetwork / sparse subnetwork**: A subset of model weights or neurons designated to represent a capability; related to lottery ticket hypothesis, modular networks, and structured pruning.
- **RLHF / RLAIF**: Reinforcement Learning from Human (or AI) Feedback — the standard pipeline for aligning LLMs after supervised fine-tuning.
- **Mechanistic interpretability**: Circuit-level analysis of transformer models; relevant for measuring whether routing structure can be detected post-RL.
- **Mode connectivity / loss landscape**: Geometric properties of neural network loss surfaces; relevant for assessing whether gradient routing creates a distinct basin.
- **Modular neural networks**: Broader literature on designing networks with separated functional modules; adjacent to gradient routing goals.
- **Catastrophic forgetting / plasticity**: RL fine-tuning risks overwriting earlier learned representations; relevant to understanding degradation mechanisms.

## Search Tasks

### Group 1: Academic Sources

#### arXiv API Queries

1. **Query**: `gradient routing subnetwork capability separation`
   - Categories: `cs.LG, cs.AI, cs.CL`
   - Date range: `2022-01-01` to `2026-03-24`
   - Max results: 20
   - Rationale: Direct match for the Cloud et al. paper and any follow-on or concurrent work using the same terminology.

2. **Query**: `gradient mask training modular subnetwork reinforcement learning fine-tuning`
   - Categories: `cs.LG, cs.AI, cs.CL`
   - Date range: `2022-01-01` to `2026-03-24`
   - Max results: 20
   - Rationale: Covers the combination of gradient-masked training followed by RL, which is the exact experimental setting of interest.

3. **Query**: `loss basin neural network structure preservation fine-tuning RLHF`
   - Categories: `cs.LG, stat.ML`
   - Date range: `2021-01-01` to `2026-03-24`
   - Max results: 20
   - Rationale: Targets the loss-basin framing directly; also picks up related work on whether SFT structure survives RLHF.

4. **Query**: `structured sparsity subnetwork stability reinforcement learning reward`
   - Categories: `cs.LG, cs.AI`
   - Date range: `2021-01-01` to `2026-03-24`
   - Max results: 15
   - Rationale: Broader query covering structured sparsity and RL stability literature that may not use "gradient routing" terminology.

5. **Query**: `modular neural network capability localisation RL alignment safety`
   - Categories: `cs.AI, cs.CL, cs.LG`
   - Date range: `2022-01-01` to `2026-03-24`
   - Max results: 15
   - Rationale: Adjacent area — modular network research in the context of AI safety and alignment, which shares the goal of capability isolation.

6. **Query**: `lottery ticket hypothesis fine-tuning stability subnetwork persistence`
   - Categories: `cs.LG, stat.ML`
   - Date range: `2019-01-01` to `2026-03-24`
   - Max results: 15
   - Rationale: The lottery ticket literature (Frankle & Carlin, 2019 onwards) is the closest adjacent field studying whether sparse subnetworks survive continued training; seminal papers predate the default window.

7. **Query**: `mode connectivity loss landscape RLHF PPO DPO fine-tuning`
   - Categories: `cs.LG, stat.ML`
   - Date range: `2021-01-01` to `2026-03-24`
   - Max results: 15
   - Rationale: Mode connectivity work characterises whether two solutions lie in the same basin; directly relevant to the loss-basin hypothesis.

8. **Query**: `catastrophic forgetting representation drift reinforcement learning language model`
   - Categories: `cs.LG, cs.CL, cs.AI`
   - Date range: `2021-01-01` to `2026-03-24`
   - Max results: 15
   - Rationale: If routing structure collapses under RL, it is likely via representation drift / forgetting; this literature characterises the mechanism.

#### Semantic Scholar API Queries

1. **Query**: `gradient routing capability subnetwork training`
   - Fields: `title,abstract,year,authors,citationCount,url,externalIds`
   - Max results: 20
   - Rationale: Primary query; Semantic Scholar's citation graph will help find papers citing Cloud et al. (2024) and papers Cloud et al. cite.

2. **Query**: `arXiv:2410.04332`
   - Fields: `title,abstract,year,authors,citationCount,citations,references,url`
   - Max results: 1 (fetch paper then expand citations and references)
   - Rationale: Direct lookup of Cloud et al. (2024) to retrieve its full citation and reference lists, which are the most relevant adjacent work.

3. **Query**: `subnetwork structural persistence RL fine-tuning language model`
   - Fields: `title,abstract,year,authors,citationCount,url`
   - Max results: 20
   - Rationale: Targets the persistence question specifically within LLM fine-tuning literature.

4. **Query**: `loss landscape sharpness fine-tuning RLHF alignment`
   - Fields: `title,abstract,year,authors,citationCount,url`
   - Max results: 15
   - Rationale: Loss landscape geometry (sharpness, basin width) directly relates to the loss-basin hypothesis; RLHF context narrows to relevant work.

5. **Query**: `mechanistic interpretability circuit formation RL training dynamics`
   - Fields: `title,abstract,year,authors,citationCount,url`
   - Max results: 15
   - Rationale: Interpretability tools for measuring whether circuits (subnetworks) survive RL are essential for experimental methodology.

6. **Query**: `modular network training gradient isolation capability separation transformer`
   - Fields: `title,abstract,year,authors,citationCount,url`
   - Max results: 15
   - Rationale: Broader modular networks literature — alternative framings of the same goal that may have relevant empirical findings.

7. **Query**: `DPO PPO representation collapse alignment tax forgetting`
   - Fields: `title,abstract,year,authors,citationCount,url`
   - Max results: 15
   - Rationale: "Alignment tax" and representation collapse under RL fine-tuning are directly relevant failure modes; recent empirical literature on this is growing.

### Group 2: Lab Blog Sources

1. **Query**: `gradient routing subnetwork capability separation safety site:anthropic.com`
   - Rationale: Anthropic researchers work on representation engineering and scalable oversight; they may have blog posts on routing or modular training approaches.

2. **Query**: `modular training subnetwork structure RLHF alignment site:anthropic.com`
   - Rationale: Broader query for Anthropic content on structural approaches to alignment that might relate to gradient routing goals.

3. **Query**: `gradient routing capability isolation subnetwork fine-tuning site:openai.com`
   - Rationale: OpenAI has published on RLHF internals and representation analysis; may have relevant technical content.

4. **Query**: `loss landscape RL fine-tuning representation drift alignment site:openai.com`
   - Rationale: OpenAI's alignment and interpretability work may address loss-landscape geometry under RL.

5. **Query**: `modular networks capability separation training gradient site:deepmind.google`
   - Rationale: DeepMind has strong RL and modular network research; relevant to both RL fine-tuning and subnetwork stability.

6. **Query**: `mechanistic interpretability circuit RL fine-tuning training dynamics site:transformer-circuits.pub`
   - Rationale: Transformer Circuits is the primary venue for circuit-level analysis; any work on circuit stability under RL would appear here.

7. **Query**: `gradient routing subnetwork arXiv 2410.04332 site:transformer-circuits.pub`
   - Rationale: Direct check whether Anthropic's circuits team has responded to or built on Cloud et al.

### Group 3: Community Sources

1. **Query**: `gradient routing subnetwork capability separation loss basin site:lesswrong.com OR site:alignmentforum.org`
   - Rationale: The Alignment Forum is where Cloud et al. (2024) would most likely be discussed, critiqued, and extended by the safety community.

2. **Query**: `gradient routing arXiv 2410.04332 Cloud 2024 site:lesswrong.com OR site:alignmentforum.org`
   - Rationale: Direct search for posts discussing or citing the specific Cloud et al. paper by name or arXiv ID.

3. **Query**: `RLHF subnetwork structure preservation modular training safety site:lesswrong.com OR site:alignmentforum.org`
   - Rationale: The safety community discusses practical implications of training choices; this will surface relevant threat models and proposals.

4. **Query**: `loss basin fine-tuning RL alignment structure preservation site:lesswrong.com OR site:alignmentforum.org`
   - Rationale: The "loss basin" framing may have been independently proposed or discussed in the alignment community.

5. **Query**: `gradient routing modular safety subnetwork site:intelligence.org OR site:alignment.org`
   - Rationale: MIRI and ARC may have relevant theoretical work on compartmentalisation and capability containment.

6. **Query**: `subnetwork isolation RL fine-tuning capability containment safety site:safe.ai OR site:blog.redwoodresearch.org`
   - Rationale: CAIS and Redwood Research focus on empirical safety; Redwood in particular has worked on activation patching and circuit analysis that would be methodologically relevant.

7. **Query**: `gradient routing capability subnetwork training RL fine-tuning site:bounded-regret.ghost.io OR site:colah.github.io`
   - Rationale: Individual researcher blogs (e.g., Chris Olah, others in the circuits/interpretability space) may have relevant informal write-ups.

## Key Author and Paper Targeted Searches

The following targeted lookups should be added to the Semantic Scholar agent's task list:

- **Cloud et al. (2024)** — arXiv:2410.04332 — retrieve full reference list and all citing papers as of 2026-03-24.
- **Frankle & Carlin (2019)** — "The Lottery Ticket Hypothesis" — foundational subnetwork persistence paper; retrieve citing papers filtered to RL/fine-tuning context.
- **Author search**: `Joseph Cloud` (primary author of gradient routing paper) — retrieve all papers by this author.
- **Author search**: `Nicholas Goldowsky-Dill` (co-author on Cloud et al.) — retrieve all papers.
- **Paper**: "Editing Models with Task Arithmetic" (Ilharco et al., 2023) — task vectors relate to how fine-tuning moves models in weight space, relevant to loss-basin geometry.
- **Paper**: "TIES-Merging" and related model merging literature — if routing structure is basin-stable, model merging techniques may be usable as a diagnostic.

## Expected Coverage

This plan provides strong coverage of: (1) the Cloud et al. paper and its direct citation neighbourhood, (2) RL fine-tuning effects on model representations, (3) loss landscape geometry and mode connectivity, and (4) community discussion of gradient routing and modular safety training.

Likely gaps include: (a) unpublished or in-progress follow-on work by Cloud et al.'s group that has not yet appeared on arXiv; (b) grey literature from industry labs that does not surface in public searches; (c) the intersection of structured pruning / sparse training literature with RL that uses different terminology (e.g., "mask stability under policy gradient"); (d) neuroscience-inspired modular network literature that may have relevant persistence results but is unlikely to use AI-safety framing. A manual check of the authors' Google Scholar profiles and the Alignment Forum's tag for "gradient routing" is recommended after automated search to close these gaps.
