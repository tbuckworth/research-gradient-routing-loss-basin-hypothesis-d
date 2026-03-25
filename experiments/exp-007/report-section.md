# Report Section: Non-Routed Baseline under DPO Fine-Tuning

## For LaTeX

To establish a meaningful counterfactual for the loss basin hypothesis, we constructed a non-routed baseline that mirrors the gradient-routed model's training pipeline in every respect except the presence of gradient masks during the initial training phase. Specifically, we trained GPT-2 124M on the same toxicity and general text data for 2000 steps (matching the routed model's training duration), but with standard backpropagation---all parameters received gradients from both capability and general data, weighted with the same routing coefficient $\lambda = 0.46$. This was followed by 200 steps of equilibration on general text (matching the routed model's post-mask-removal settling period), and then sentiment-based DPO fine-tuning with identical hyperparameters: learning rate $5 \times 10^{-5}$, $\beta = 0.1$, effective batch size 8, cosine learning rate schedule, and up to 3000 training steps using IMDb-derived preference pairs.

At each DPO checkpoint (steps 0, 50, 100, 200, 500, 1000, 2000, 3000), we measured the mean-ablation localisation score on layers 0--5 (the region corresponding to the routing mask in \cite{cloud2024gradient}), averaged over 5 random shuffles of the general text used for computing mean activations. We additionally tracked the $\ell_2$ norm of the weight delta from the pre-DPO checkpoint, layer-wise parameter change magnitudes, and held-out preference accuracy on 100 evaluation pairs. DPO training was successful: the held-out win rate increased from 52\% (near chance) at step 0 to 81\% at step 3000, confirming that the model underwent meaningful behavioral change and serves as a valid baseline.

\begin{table}[h]
\centering
\caption{Non-routed baseline: structural metrics under DPO fine-tuning. Localisation is measured via mean ablation of layers 0--5 on toxicity text, averaged over 5 random seeds ($\pm$ std).}
\label{tab:exp007-trajectory}
\begin{tabular}{rcccc}
\toprule
\textbf{DPO Step} & \textbf{Loc (L0--5)} & \textbf{$\|\Delta W\|_2$} & \textbf{Rel. $\|\Delta W\|_2$} & \textbf{Win Rate} \\
\midrule
0    & $0.970 \pm 0.000$ & 0.00   & 0.0000 & 52\% \\
50   & $0.969 \pm 0.000$ & 1.85   & 0.0012 & 63\% \\
100  & $0.967 \pm 0.000$ & 3.76   & 0.0025 & 69\% \\
200  & $0.967 \pm 0.000$ & 5.89   & 0.0039 & 70\% \\
500  & $0.940 \pm 0.000$ & 9.19   & 0.0061 & 75\% \\
1000 & $0.931 \pm 0.000$ & 11.17  & 0.0074 & 80\% \\
2000 & $0.921 \pm 0.000$ & 11.50  & 0.0076 & 80\% \\
3000 & $0.922 \pm 0.000$ & 11.51  & 0.0076 & 81\% \\
\bottomrule
\end{tabular}
\end{table}

The non-routed model exhibited a gradual, monotonic decline in layers 0--5 localisation from $0.970$ to $0.922$ over 3000 DPO steps, representing a $4.9\%$ relative decrease. This decline plateaued around step 1000--2000, coinciding with the saturation of both weight delta ($\ell_2 \approx 11.5$) and preference accuracy ($\approx 80\%$). Notably, approximately 70\% of the total DPO weight change magnitude was concentrated in layers 0--5 across all checkpoints, despite these layers containing only $\sim$34\% of total parameters. This concentration was stable ($0.69$--$0.70$) and suggests that DPO naturally concentrates updates in earlier layers, consistent with the finding by \cite{raina2025dsteer} that DPO operates primarily in specific parameter subspaces, though our observation extends this to a layer-level rather than rank-level analysis. The absolute localisation values remain high ($> 0.92$) throughout training because mean-ablating six consecutive transformer layers is inherently destructive; what matters for the loss basin hypothesis is the \emph{relative} localisation trajectory compared to the gradient-routed model under matched DPO conditions. This baseline thus provides the critical comparison point: any \emph{additional} localisation persistence in the routed model beyond the non-routed baseline's $4.9\%$ decline can be attributed to the structural effect of gradient routing on the loss landscape.
