# Report Section: Structural Persistence Under DPO Fine-Tuning

## For LaTeX

We evaluate the central hypothesis of this work: whether gradient-routing-induced structural separation persists through reinforcement learning fine-tuning after mask removal. Starting from the post-equilibration checkpoint (localisation score $\ell_0 = 0.984$; see Section~\ref{sec:equilibration}), we apply Direct Preference Optimisation (DPO) \cite{rafailov2023direct} for 3{,}000 training steps using sentiment-based preference pairs derived from the IMDb dataset \cite{maas2011learning}. We use moderate hyperparameters ($\eta = 5 \times 10^{-5}$, $\beta = 0.1$, effective batch size 8, cosine learning rate schedule) validated in preliminary experiments to produce meaningful behavioural change at GPT-2 scale without language model collapse.

At seven checkpoints (steps 50, 100, 200, 500, 1{,}000, 2{,}000, 3{,}000), we measure mean-ablation localisation score, $L_2$ weight delta from the post-equilibration baseline, held-out preference accuracy, and SAM sharpness \cite{foret2021sharpnessaware}. Table~\ref{tab:trajectory} reports the complete degradation trajectory.

\begin{table}[t]
\centering
\caption{Degradation trajectory of mean-ablation localisation score under DPO fine-tuning of the gradient-routed GPT-2 model. Localisation retention remains above 93\% throughout 3{,}000 steps despite DPO achieving 75\% held-out preference accuracy (vs.\ 52\% baseline).}
\label{tab:trajectory}
\begin{tabular}{rcccccc}
\toprule
Step & Localisation & Retention (\%) & $\|\Delta\theta\|_2$ & Rel.\ $\|\Delta\theta\|_2$ & Win Rate & SAM Sharpness \\
\midrule
0    & 0.984 & 100.0 & 0.00  & 0.0000 & 52\% & 1.845 \\
50   & 0.984 & 99.9  & 1.81  & 0.0012 & 64\% & --- \\
100  & 0.982 & 99.8  & 3.75  & 0.0025 & 68\% & --- \\
200  & 0.965 & 98.0  & 6.01  & 0.0040 & 69\% & --- \\
500  & 0.935 & 95.0  & 8.92  & 0.0059 & 78\% & --- \\
1000 & 0.917 & 93.2  & 10.57 & 0.0070 & 75\% & 2.413 \\
2000 & 0.929 & 94.3  & 10.84 & 0.0072 & 75\% & --- \\
3000 & 0.928 & 94.3  & 10.85 & 0.0072 & 75\% & 2.502 \\
\bottomrule
\end{tabular}
\end{table}

The degradation trajectory reveals a two-phase pattern. In the first phase (steps 0--1{,}000), localisation declines gradually from 0.984 to 0.917 (6.8\% degradation) while the DPO objective converges---preference accuracy reaches 78\% by step 500 and reward accuracies approach 100\% by step 1{,}000. In the second phase (steps 1{,}000--3{,}000), localisation stabilises at approximately 0.928 ($94.3\%$ retention) despite continued training. A non-monotonic recovery occurs between steps 1{,}000 and 2{,}000 ($0.917 \to 0.929$), suggesting the optimiser finds a nearby equilibrium that partially restores structural organisation. Weight deltas show corresponding saturation: 97\% of cumulative parameter change occurs within the first 1{,}000 steps ($\|\Delta\theta\|_2 = 10.57$ vs.\ $10.85$ at step 3{,}000).

Critically, layer-wise analysis reveals that DPO-induced parameter changes are \emph{not} concentrated in the upper layers as predicted by the rank-one steering analysis of \cite{raina2025dsteer}. The layer-wise $L_2$ norms are highly uniform across all 12 transformer blocks (min/max ratio 0.91), with routed layers (0--5) receiving slightly \emph{less} change than non-routed layers (6--11) by 4.4\% on average ($\bar{\Delta}_{\text{routed}} = 2.73$ vs.\ $\bar{\Delta}_{\text{non-routed}} = 2.85$). This rules out the ``DPO Trap''---the hypothesis that localisation persists trivially because DPO only modifies upper layers while routing operates in lower layers. Instead, DPO updates penetrate the routed subnetwork but fail to disrupt its structural organisation, consistent with gradient routing creating a robust loss basin \cite{mehta2021loss, rame2024warm}.

SAM sharpness increases monotonically from 1.845 (baseline) to 2.502 (step 3{,}000), a 35.6\% increase suggesting DPO moves the model into a narrower region of parameter space while remaining within the routing-established basin. This is consistent with the basin persistence framework of \cite{lubana2022connectivity}: models initialised from the same pretrained weights remain mode-connected after fine-tuning, and gradient routing appears to establish structural constraints that survive the DPO perturbation.

These results support the loss basin hypothesis at GPT-2 scale: gradient-routing-induced structural separation retains over 94\% localisation through 3{,}000 DPO steps with meaningful behavioural change. The critical comparison with the non-routed baseline (Experiment~7) will determine whether this persistence is specific to gradient routing or a generic property of pretrained model structure.
