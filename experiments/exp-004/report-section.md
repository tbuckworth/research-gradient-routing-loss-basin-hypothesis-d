# Report Section: Loss Landscape Geometry Feasibility

## For LaTeX

We assessed the computational feasibility of loss landscape geometry measurements at GPT-2 124M scale (124.4M parameters) on a single NVIDIA RTX 3090 GPU. Specifically, we tested two complementary metrics: Sharpness-Aware Minimization (SAM) sharpness \cite{foret2021sharpnessaware} and top-$k$ Hessian eigenvalues via Lanczos iteration \cite{ghorbani2019investigation,yao2020pyhessian}. Both measurements are critical for testing whether gradient routing induces measurably different loss basin geometry compared to standard pretraining --- the mechanistic foundation of the "loss basin hypothesis" motivating this work \cite{mehta2021loss,rame2024warm}.

SAM sharpness was computed by evaluating the cross-entropy loss at current weights $\mathcal{L}(\theta)$ and at adversarially perturbed weights $\mathcal{L}(\theta + \epsilon \cdot g / \|g\|)$ where $g = \nabla \mathcal{L}(\theta)$ and $\epsilon = 0.05$, using 100 validation sequences of length 128 from WikiText-2. The computation completed in 2.3 seconds with 3.3 GB peak VRAM, yielding a sharpness value of 1.246 (31.7\% loss increase). This negligible cost enables sharpness tracking at every training checkpoint without measurable overhead. For Hessian eigenvalues, we implemented Lanczos iteration with Hessian-vector products computed via double backward passes through \texttt{torch.autograd.grad}. We note that PyTorch's \texttt{scaled\_dot\_product\_attention} does not support the required second-order derivatives; the model must be loaded with eager attention (\texttt{attn\_implementation="eager"}). Using 10 validation sequences of length 64 with gradient checkpointing and Lanczos vectors stored on CPU, 20 iterations completed in 38.2 seconds with 4.2 GB peak VRAM.

\begin{table}[h]
\centering
\caption{Feasibility of loss landscape geometry measurements on GPT-2 124M (RTX 3090, 24 GB VRAM). Both measurements fall well within the computational budget, enabling their inclusion as core metrics rather than optional supplements.}
\label{tab:sharpness-feasibility}
\begin{tabular}{lcccc}
\toprule
\textbf{Measurement} & \textbf{Wall-clock} & \textbf{Peak VRAM} & \textbf{Budget} & \textbf{Feasible?} \\
\midrule
SAM sharpness & 2.3 s & 3.3 GB & 10 min / 20 GB & \checkmark \\
Hessian top-5 eigenvalues & 38.2 s & 4.2 GB & 30 min / 20 GB & \checkmark \\
\bottomrule
\end{tabular}
\end{table}

The top-5 Hessian eigenvalues (1471, 1423, 1347, 1194, 1155) exhibit the characteristic spectral structure observed in language model loss surfaces \cite{ghorbani2019investigation,sagun2017empirical}: a cluster of large outlier eigenvalues followed by smooth decay into a bulk spectrum, with some negative eigenvalues ($\lambda_{\min} \approx -188$) reflecting the non-convex landscape. These values serve as the baseline for GPT-2 without gradient routing. In subsequent experiments, we compute the same measurements after gradient routing and after RL fine-tuning, testing whether gradient routing creates measurably wider basins (smaller top eigenvalues, indicating flatter loss surface) that resist RL-induced structural changes --- the core prediction of the loss basin hypothesis. The low computational cost of both measurements (combined: under 1 minute) enables dense sampling along the training trajectory, allowing us to track basin geometry changes in real time rather than only at pre/post snapshots.
