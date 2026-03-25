# Report Section: DPO Behavioral Change Verification

## For LaTeX

\subsection{Experiment 3: DPO Behavioral Change Verification}

To establish whether Direct Preference Optimization (DPO) \cite{rafailov2023direct} produces sufficient behavioral change at GPT-2 124M scale to serve as a meaningful perturbation for the loss basin hypothesis, we applied DPO fine-tuning using 1,000 preference pairs from the Anthropic HH-RLHF dataset \cite{bai2022training}. We trained for 500 steps with TRL's DPOTrainer ($\beta = 0.1$, learning rate $5 \times 10^{-5}$, effective batch size 8, max sequence length 256) using bf16 mixed precision. At checkpoints every 100 steps, we measured: (i) relative weight change magnitude $\|\theta_t - \theta_0\|_2 / \|\theta_0\|_2$, (ii) layer-wise distribution of parameter changes for DPO Trap early warning \cite{raina2025dsteer}, (iii) perplexity on WikiText-2 validation, and (iv) reward proxy (log-probability margin improvement on 100 held-out preference pairs).

DPO failed to produce meaningful behavioral change at this scale. The final relative weight change was $4.95 \times 10^{-3}$, below the $10^{-2}$ target threshold, and the held-out reward improvement was 0.071 nats (below the 0.1 target). The model exhibited severe overfitting: training reward accuracy reached 94\% while held-out win rate \emph{declined} to 45\% (below the 50\% baseline), and perplexity degraded catastrophically from 3,098 to 9,172. These results indicate that DPO on GPT-2 124M with HH-RLHF preference data optimizes the training distribution without generalizing, consistent with known challenges of preference optimization at small model scales.

\begin{table}[h]
\centering
\caption{DPO checkpoint progression on GPT-2 124M. Weight change plateaus early while perplexity degrades monotonically. Reward improvement is minimal and win rate drops below baseline.}
\label{tab:dpo-progression}
\begin{tabular}{cccccc}
\toprule
Step & $\|\Delta\theta\|_2 / \|\theta_0\|_2$ & Perplexity & Reward Impr. (nats) & Win Rate & Top-3 Frac. \\
\midrule
0   & 0.0000 & 3,098  & 0.000 & 50\% & --- \\
100 & 0.0028 & 2,137  & 0.018 & 50\% & 21.9\% \\
200 & 0.0040 & 5,385  & 0.022 & 52\% & 22.5\% \\
300 & 0.0047 & 6,836  & 0.039 & 52\% & 22.8\% \\
400 & 0.0049 & 8,393  & 0.060 & 40\% & 22.9\% \\
500 & 0.0050 & 9,172  & 0.057 & 42\% & 22.9\% \\
\bottomrule
\end{tabular}
\end{table}

A critical finding for the broader project concerns the layer-wise distribution of DPO weight changes. Contrary to \citet{raina2025dsteer}'s characterization of DPO as a rank-one upper-layer steering mechanism, we observed a remarkably uniform distribution across all 12 transformer layers: each layer contributed 6.7--7.7\% of total parameter change (Table~\ref{tab:dpo-layers}), with only a mild gradient from lower to upper layers. The top-3 layer fraction (layers 9--11) was 22.9\%, far below the 70\% DPO Trap threshold. This discrepancy likely reflects a scale dependence: \citet{raina2025dsteer} analyzed DPO on larger, instruction-tuned models where upper-layer specialization for instruction-following may concentrate DPO's steering effect. At GPT-2 124M scale, no such specialization exists, and DPO changes distribute broadly. This uniform distribution implies that any overlap between DPO updates and a gradient-routed subnetwork would be approximately proportional to the subnetwork's relative size, providing a useful baseline expectation for subsequent structural persistence experiments.

\begin{table}[h]
\centering
\caption{Layer-wise distribution of DPO weight changes at step 500. Changes are remarkably uniform across layers, contradicting the upper-layer concentration predicted by \citet{raina2025dsteer}.}
\label{tab:dpo-layers}
\begin{tabular}{ccc|ccc}
\toprule
Layer & $\|\Delta\theta_\ell\|_2$ & \% of Total & Layer & $\|\Delta\theta_\ell\|_2$ & \% of Total \\
\midrule
0  & 1.779 & 6.7\% & 6  & 1.990 & 7.5\% \\
1  & 1.868 & 7.0\% & 7  & 2.017 & 7.6\% \\
2  & 1.940 & 7.3\% & 8  & 2.035 & 7.6\% \\
3  & 1.953 & 7.3\% & 9  & 2.035 & 7.6\% \\
4  & 1.965 & 7.4\% & 10 & 2.031 & 7.6\% \\
5  & 1.965 & 7.4\% & 11 & 2.037 & 7.7\% \\
\bottomrule
\end{tabular}
\end{table}

These results indicate that DPO at GPT-2 124M scale is insufficient as a perturbation for testing the loss basin hypothesis, necessitating either PPO-based fine-tuning (which may produce larger changes through on-policy gradient diversity), supervised fine-tuning with targeted behavioral objectives, or a simpler reward signal within GPT-2's capability range. The uniform layer-wise distribution, however, provides an important characterization for interpreting subsequent overlap measurements between RL update subnetworks and gradient-routed regions.
