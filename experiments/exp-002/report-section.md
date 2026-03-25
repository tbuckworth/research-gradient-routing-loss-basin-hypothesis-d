# Report Section: Gradient Routing Integration and Capability Localisation

## For LaTeX

We implemented gradient routing for GPT-2 124M (124M parameters) using PyTorch backward hooks, following the gradient masking approach of \cite{cloud2024gradient}. Binary masks designate a ``routed subnetwork'' comprising all MLP and attention parameters in layers 0--5 (42.5M parameters, 34.2\% of total), while the remaining layers 6--11 constitute the non-routed region. During routing training, backward hooks zero out gradients for all non-routed parameters when processing capability-specific data (toxic text), while general text updates all parameters. We use a routing weight $\lambda = 0.46$ to balance capability-specific and general objectives.

\paragraph{Validation of gradient masking.} We verified the gradient masking mechanism by training 50 steps with masks active and measuring parameter changes. Non-routed parameters changed only 0.6\% as much as routed parameters (threshold: $<10\%$), confirming clean gradient isolation. We piloted three mask topologies---MLP-only (22.8\% of parameters), attention-only (11.4\%), and mixed (34.2\%)---on a toxicity generation routing task for 100 steps each. The mixed topology achieved the highest mean-ablation localisation score at 100 steps and was selected for full training.

\paragraph{Full routing training.} We trained with the mixed topology for 2000 gradient routing steps, evaluating localisation at 500-step intervals. Table~\ref{tab:routing-localisation} reports the results. Whole-layer localisation (computed by replacing all activations in layers 0--5 with dataset means) exceeded 0.90 by step 500 and reached 0.98 at step 2000. However, this coarse metric is difficult to interpret in isolation because mean-ablating half the network is broadly destructive: general text impact was comparably high (0.96--0.99).

\begin{table}[h]
\centering
\caption{Gradient routing localisation across training steps. Whole-layer localisation is computed via mean ablation of layers 0--5. Attention specificity ratio is computed at the final checkpoint only.}
\label{tab:routing-localisation}
\begin{tabular}{lccccc}
\toprule
Step & Routing Loss & Localisation & Baseline Loss & Ablated Loss \\
\midrule
500  & 0.64 & 0.915 & 0.683 & 8.008 \\
1000 & 0.43 & 0.963 & 0.304 & 8.113 \\
1500 & 0.40 & 0.974 & 0.212 & 8.215 \\
2000 & 0.43 & 0.982 & 0.153 & 8.329 \\
\bottomrule
\end{tabular}
\end{table}

\paragraph{Component-level ablation reveals attention-specific localisation.} To obtain a more discriminative measure, we performed targeted ablation at the component level (MLP or attention separately) in both routed (layers 0--5) and non-routed (layers 6--11) regions, comparing the impact on capability text versus general text. The attention specificity ratio---defined as the loss increase on capability text divided by the loss increase on general text when ablating routed attention---was 5.15, indicating that toxicity generation depends on routed attention components $5\times$ more than general language modelling does. The attention asymmetry ratio (routed vs.\ non-routed ablation impact on capability text) was 5.66. By contrast, MLP components showed weak specificity (ratio 1.10) and moderate asymmetry (1.68). As a control, base GPT-2 without gradient routing showed an MLP specificity ratio of 0.77 ($<1.0$, meaning ablating the same layers hurts general text \emph{more} than toxic text), confirming that the routing procedure genuinely shifted capability dependence toward the designated subnetwork.

\begin{table}[h]
\centering
\caption{Component-level ablation analysis at step 2000. Specificity ratio $>1.0$ indicates the capability is more dependent on the ablated region than general text is. Asymmetry $>1.0$ indicates the capability depends more on the routed region than the non-routed region.}
\label{tab:component-ablation}
\begin{tabular}{lcccc}
\toprule
Component & Cap $\Delta$Loss (Routed) & Gen $\Delta$Loss (Routed) & Specificity & Asymmetry \\
\midrule
Attention & +7.00 & +1.36 & 5.15 & 5.66 \\
MLP       & +7.91 & +7.16 & 1.10 & 1.68 \\
\midrule
Base GPT-2 MLP & +3.32 & +4.31 & 0.77 & --- \\
\bottomrule
\end{tabular}
\end{table}

These results confirm that gradient routing via backward hooks successfully localises toxicity generation capability into a designated subnetwork in GPT-2 124M, with particularly strong localisation in attention mechanisms. The routed checkpoint (step 2000, localisation 0.98, attention specificity 5.15) serves as the starting point for subsequent experiments testing whether this structural separation persists after mask removal and RL fine-tuning.
