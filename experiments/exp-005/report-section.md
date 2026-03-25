# Report Section: Equilibration Control

## For LaTeX

\subsection{Equilibration Control}
\label{sec:equilibration}

Before subjecting the gradient-routed model to RL fine-tuning, we must establish that removing the gradient masks does not itself cause structural degradation---a confound identified by both our assumption analysis and the steelman review. If mask removal alone disrupts localisation, any subsequent degradation under RL could not be cleanly attributed to RL pressure. We therefore designed an equilibration control experiment: we loaded the routed checkpoint (mean-ablation localisation score $\ell = 0.982$, mixed MLP+attention topology in layers 0--5) and ran 200 steps of unrestricted supervised training on the same data distribution used during routing, with identical optimiser settings (AdamW, $\eta = 5 \times 10^{-5}$, weight decay 0.01, capability-general loss weighting $\lambda = 0.46$). No gradient masks or backward hooks were active during this phase. We measured localisation at seven checkpoints (steps 0, 10, 20, 50, 100, 150, 200), along with weight delta norms and per-parameter gradient statistics.

The results demonstrate that the routing-induced structure is remarkably stable under mask removal and continued training. The localisation score remained within $\pm 3\%$ of the baseline throughout the 200-step trajectory, with the final score ($\ell_{200} = 0.984$) slightly \emph{exceeding} the post-routing baseline. The only transient deviation occurred at step 10 ($\ell_{10} = 0.954$, a 2.8\% dip), which recovered fully by step 20. Table~\ref{tab:equilibration} summarises the trajectory.

\begin{table}[h]
\centering
\caption{Equilibration trajectory: localisation score and weight delta after mask removal. Degradation is measured relative to the post-routing baseline ($\ell_0 = 0.982$).}
\label{tab:equilibration}
\begin{tabular}{rcccc}
\toprule
Step & Localisation ($\ell$) & Degradation (\%) & $\|\Delta W\|_2$ & Verdict \\
\midrule
0   & 0.982 & 0.0  & 0.0   & Pass \\
10  & 0.954 & 2.8  & 2.09  & Pass \\
20  & 0.969 & 1.3  & 3.19  & Pass \\
50  & 0.980 & 0.2  & 6.42  & Pass \\
100 & 0.975 & 0.6  & 11.32 & Pass \\
150 & 0.984 & $-$0.3 & 14.85 & Pass \\
200 & 0.984 & $-$0.2 & 18.31 & Pass \\
\bottomrule
\end{tabular}
\end{table}

We also monitored gradient norms in parameters that were previously masked during routing (the ``non-routed'' set). If mask removal caused a gradient shock---anomalously large updates to parameters that had been frozen---this would manifest as elevated gradient norms in the non-routed set. We found no evidence of gradient shock: the non-routed parameter gradient RMS \emph{decreased} from $1.53 \times 10^{-3}$ at step 0 to $4.42 \times 10^{-4}$ at step 200, with a shock ratio of 0.29 (well below the 2.0 threshold). Per-layer analysis showed uniform weight changes across all 12 layers, with routed and non-routed parameters within each layer changing at comparable rates (RMS $\approx 6 \times 10^{-4}$ at step 200). The growing weight delta L2 norm ($\|\Delta W\|_2 = 18.3$ at step 200) confirms that the model is not static---it continues to learn---but these updates are isotropic with respect to the routing boundary and do not disrupt the localised structure.

These findings have two important implications. First, the mask removal confound is empirically ruled out: any localisation degradation observed in subsequent RL experiments (Sections~\ref{sec:dpo}--\ref{sec:ppo}) can be attributed to RL-specific optimisation pressure rather than to mask removal artifacts. The step-200 checkpoint from this equilibration phase therefore serves as the correct pre-RL baseline for all downstream comparisons. Second, the stability of localisation under continued unrestricted training provides preliminary support for the loss basin hypothesis \cite{mehta2021loss}: the gradient-routed configuration appears to occupy a stable region of the loss landscape where the routing structure is self-reinforcing under the original training distribution. The critical test---whether this stability extends to out-of-distribution optimisation pressure from RL reward signals---is addressed in the following experiments.
