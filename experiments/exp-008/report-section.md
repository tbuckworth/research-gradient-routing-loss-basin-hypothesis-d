# Report Section: PPO Fine-Tuning on Gradient-Routed Model

## For LaTeX

To complement our DPO analysis, we applied PPO fine-tuning \cite{schulman2017proximal} to the same post-equilibration checkpoint using TRL's experimental PPOTrainer. We trained a GPT-2-based sentiment reward model (regression head, $|\mathcal{L}|=1$) on IMDb reviews for 500 steps, achieving 82\% sign accuracy on a held-out test set. PPO was configured with a KL coefficient of 0.05, learning rate $1 \times 10^{-5}$ with cosine scheduling, response length 48 tokens, batch size 4, and single PPO epoch per update---standard settings recommended for stable training at this scale.

The PPO trajectory reveals a striking contrast with DPO: after 3000 PPO update steps, the total $L_2$ weight delta from the post-equilibration baseline is only 2.91, compared to 10.85 for DPO at the same step count. Localisation retention under PPO is 99.99\% (0.9844 vs.\ baseline 0.9844), while DPO degrades localisation to 94.3\%. However, PPO also fails to produce meaningful behavioral change: the held-out preference win rate remains at 53\% (near chance), compared to DPO's 75\%. The PPO policy loss is on the order of $10^{-6}$ per step, indicating that the KL penalty ($\beta_{\text{KL}} = 0.05$) effectively constrains updates far more aggressively than DPO's implicit KL regularisation ($\beta_{\text{DPO}} = 0.1$).

\begin{table}[h]
\centering
\caption{Structural persistence under PPO vs.\ DPO fine-tuning on the gradient-routed model. Both algorithms start from the same post-equilibration checkpoint (localisation = 0.984). PPO produces dramatically smaller weight deltas and no behavioral change, making direct comparison confounded by optimization magnitude.}
\label{tab:ppo-vs-dpo}
\begin{tabular}{r|cccc|cccc}
\toprule
& \multicolumn{4}{c|}{\textbf{DPO (Exp-006)}} & \multicolumn{4}{c}{\textbf{PPO (Exp-008)}} \\
Step & Loc. & Ret.\% & $\|\Delta W\|_2$ & WR & Loc. & Ret.\% & $\|\Delta W\|_2$ & WR \\
\midrule
0    & 0.984 & 100.0 & 0.0  & 52\% & 0.984 & 100.0 & 0.0  & 54\% \\
100  & 0.982 & 99.8  & 3.75 & 68\% & 0.985 & 100.0 & 0.84 & 53\% \\
500  & 0.935 & 95.0  & 8.92 & 78\% & 0.985 & 100.0 & 2.00 & 56\% \\
1000 & 0.917 & 93.2  & 10.57 & 75\% & 0.985 & 100.0 & 2.54 & 58\% \\
3000 & 0.928 & 94.3  & 10.85 & 75\% & 0.984 & 100.0 & 2.91 & 53\% \\
\bottomrule
\end{tabular}
\end{table}

This result demonstrates that PPO with standard KL-constrained settings is \emph{not} a stronger perturbation than DPO---contrary to the common assumption that on-policy RL produces broader parameter updates. The KL penalty, combined with PPO clipping ($\epsilon = 0.2$), restricts the policy from deviating sufficiently from the reference to test the loss basin at the same depth as DPO. Notably, at comparable weight delta magnitudes ($\|\Delta W\|_2 \approx 2$--3), both PPO and DPO exhibit negligible localisation degradation, suggesting that structural persistence may be a function of optimization pressure magnitude rather than algorithm choice. DPO's observed localisation decline at $\|\Delta W\|_2 > 6$ (steps 200--1000) occupies a regime that PPO never reaches under standard hyperparameters. This finding has practical implications: gradient-routed models fine-tuned with standard PPO-based RLHF are likely to retain structural separation, not because of any basin-preserving property, but because PPO's conservative updates are insufficient to challenge the structure. Whether stronger PPO settings (lower $\beta_{\text{KL}}$, higher learning rate) or reward hacking scenarios \cite{skalse2022defining} would eventually breach the basin remains an important open question.
