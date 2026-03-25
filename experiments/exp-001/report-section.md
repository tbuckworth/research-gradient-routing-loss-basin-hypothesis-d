# Report Section: PPO VRAM Feasibility at GPT-2 124M Scale

## For LaTeX

We first verified that Proximal Policy Optimization (PPO) fine-tuning of GPT-2 124M \cite{radford2019language} is feasible on a single NVIDIA RTX 3090 (24GB VRAM), as this determines whether both PPO and DPO can be used as RL fine-tuning algorithms in our structural persistence study. The PPO pipeline requires four simultaneously loaded models: a trainable policy model, a frozen reference model (for KL penalty computation), a trainable value model, and a frozen reward model \cite{schulman2017proximal}. We used TRL v0.29.1's experimental PPO implementation \cite{vonwerra2022trl} with gradient checkpointing, batch size 1, and fp32 precision.

\begin{table}[h]
\centering
\caption{VRAM usage for PPO fine-tuning of GPT-2 124M on RTX 3090 (24GB). All models loaded in fp32 with gradient checkpointing enabled.}
\label{tab:ppo-vram}
\begin{tabular}{lrr}
\toprule
\textbf{Component} & \textbf{Incremental (MB)} & \textbf{Cumulative (MB)} \\
\midrule
Policy model (124M params, fp32) & 475 & 475 \\
Reference model (124M params, fp32, frozen) & 476 & 951 \\
Value model (124M + head, fp32) & 475 & 1,426 \\
Reward model (124M + head, fp32, frozen) & 476 & 1,902 \\
Training overhead (optimizer, gradients, activations) & 2,908 & 4,810 \\
\midrule
\textbf{Peak during training} & & \textbf{4,810} \\
\textbf{Available VRAM} & & \textbf{24,124} \\
\textbf{Utilization} & & \textbf{19.9\%} \\
\bottomrule
\end{tabular}
\end{table}

Peak VRAM usage during a complete 10-step PPO training run was 4,810 MB (4.7 GB), representing only 19.9\% of available GPU memory (Table~\ref{tab:ppo-vram}). A follow-up scaling test across batch sizes 1--16 confirmed that even at batch size 16 with response length 64, peak VRAM was only 7,602 MB (7.4 GB, 31.5\% of available memory), while achieving a 9.2$\times$ throughput improvement over batch size 1. The four model copies account for 1,902 MB, while training overhead --- comprising Adam optimizer states for policy and value model parameters, gradient storage, activation checkpoints, and KV cache during on-policy generation --- scales from 2,908 MB at batch size 1 to 5,700 MB at batch size 16.

One notable finding is that fp16 precision produced numerical instability during autoregressive generation: NaN values appeared in the probability tensor after 5 PPO episodes, triggering a CUDA assertion failure. This is consistent with known overflow issues in small language models where logit magnitudes can exceed the float16 representable range ($\pm 65504$). We therefore conducted all subsequent experiments in fp32, which completed without numerical issues. For larger-scale experiments, bf16 precision (available on Ampere and later architectures) would provide a good compromise between memory efficiency and numerical stability.

This result confirms that full-parameter PPO fine-tuning at GPT-2 124M scale is comfortably feasible on consumer hardware, enabling direct comparison between PPO and DPO as post-routing RL fine-tuning algorithms without resorting to parameter-efficient methods such as LoRA \cite{hu2022lora} that would confound subnetwork overlap measurements. The original concern that PPO's memory requirements (four model copies plus optimizer states) would exhaust 24GB VRAM proved significantly overstated, with actual usage approximately 4$\times$ lower than the pessimistic estimate of 16--20 GB.
