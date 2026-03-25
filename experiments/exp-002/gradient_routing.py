"""
Gradient Routing for GPT-2 124M via PyTorch backward hooks.

Implements the gradient masking mechanism from Cloud et al. (2024):
- Register backward hooks on target modules
- During backward pass, zero out gradients for masked parameters
- This routes learning to designated subnetwork only

Supports three mask topologies:
- MLP-only: Mask MLP weights in layers 0-5
- Attention-only: Mask attention projection weights in layers 0-5
- Mixed: Mask both MLP and attention in layers 0-5
"""

import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from typing import Dict, List, Optional, Tuple, Set
import copy


class GradientRouter:
    """Applies gradient masks to GPT-2 to route learning to designated subnetwork."""

    def __init__(
        self,
        model: GPT2LMHeadModel,
        topology: str = "mixed",  # "mlp_only", "attention_only", "mixed"
        routed_layers: List[int] = None,  # layers where routing is applied
        device: str = "cuda:0",
    ):
        self.model = model
        self.topology = topology
        self.routed_layers = routed_layers if routed_layers is not None else list(range(6))
        self.device = device
        self.hooks = []
        self._mask_map: Dict[str, torch.Tensor] = {}  # param_name -> binary mask (1=routed, 0=frozen)

        self._build_masks()

    def _build_masks(self):
        """Build binary masks indicating which parameters belong to the routed subnetwork."""
        self._mask_map = {}

        for layer_idx in self.routed_layers:
            block = self.model.transformer.h[layer_idx]

            if self.topology in ("mlp_only", "mixed"):
                # MLP weights: c_fc (expansion) and c_proj (compression)
                for name in ["mlp.c_fc.weight", "mlp.c_fc.bias",
                             "mlp.c_proj.weight", "mlp.c_proj.bias"]:
                    full_name = f"transformer.h.{layer_idx}.{name}"
                    param = dict(self.model.named_parameters())[full_name]
                    # Mask = 1 means this param is part of the routed subnetwork
                    self._mask_map[full_name] = torch.ones_like(param, dtype=torch.float32)

            if self.topology in ("attention_only", "mixed"):
                # Attention weights: c_attn (QKV projection) and c_proj (output)
                for name in ["attn.c_attn.weight", "attn.c_attn.bias",
                             "attn.c_proj.weight", "attn.c_proj.bias"]:
                    full_name = f"transformer.h.{layer_idx}.{name}"
                    param = dict(self.model.named_parameters())[full_name]
                    self._mask_map[full_name] = torch.ones_like(param, dtype=torch.float32)

        # Count parameters
        routed_params = sum(m.numel() for m in self._mask_map.values())
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"[GradientRouter] Topology: {self.topology}")
        print(f"[GradientRouter] Routed layers: {self.routed_layers}")
        print(f"[GradientRouter] Routed params: {routed_params:,} / {total_params:,} "
              f"({100*routed_params/total_params:.1f}%)")

    def get_routed_param_names(self) -> Set[str]:
        """Return the set of parameter names in the routed subnetwork."""
        return set(self._mask_map.keys())

    def get_non_routed_param_names(self) -> Set[str]:
        """Return parameter names NOT in the routed subnetwork."""
        all_names = set(n for n, _ in self.model.named_parameters())
        return all_names - self.get_routed_param_names()

    def install_hooks(self):
        """Install backward hooks that zero out gradients for non-routed parameters.

        The mask logic: during gradient routing TRAINING, we want ONLY the routed
        subnetwork to learn from routing data. So we zero gradients on NON-routed params.

        For general data (maintaining general capability), we allow all params to update.
        This is controlled by the training loop, not by the hooks.
        """
        self.remove_hooks()

        # For routing steps: zero gradients on all params NOT in mask_map
        # We implement this by registering hooks on ALL parameters and using mask_active flag
        self._routing_active = False

        for name, param in self.model.named_parameters():
            if name not in self._mask_map:
                # This param is NOT in the routed subnetwork
                # When routing is active, zero its gradient
                def make_hook(param_name):
                    def hook(grad):
                        if self._routing_active:
                            return torch.zeros_like(grad)
                        return grad
                    return hook

                handle = param.register_hook(make_hook(name))
                self.hooks.append(handle)

        print(f"[GradientRouter] Installed {len(self.hooks)} backward hooks")

    def set_routing_active(self, active: bool):
        """Toggle whether gradient masking is active."""
        self._routing_active = active

    def remove_hooks(self):
        """Remove all backward hooks."""
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def get_routed_modules(self) -> Dict[str, nn.Module]:
        """Return dict of module_name -> module for routed subnetwork modules."""
        modules = {}
        for layer_idx in self.routed_layers:
            if self.topology in ("mlp_only", "mixed"):
                modules[f"h.{layer_idx}.mlp"] = self.model.transformer.h[layer_idx].mlp
            if self.topology in ("attention_only", "mixed"):
                modules[f"h.{layer_idx}.attn"] = self.model.transformer.h[layer_idx].attn
        return modules


class MeanAblationEvaluator:
    """Compute mean-ablation localisation score.

    Localisation measures how much of a capability is concentrated in the
    designated (routed) subnetwork.

    Method:
    1. Run forward pass on capability-specific inputs -> baseline score
    2. Replace activations in the routed region with dataset mean activations
       (computed from general text) -> ablated score
    3. Localisation = 1 - (ablated_score / baseline_score)
       High localisation means the routed region is critical for the capability.
       When capability is localised there, ablating it destroys the capability.

    We also compute "reverse ablation" (ablate NON-routed region):
    4. Replace activations in non-routed region with dataset mean -> reverse_score
    5. Reverse localisation = reverse_score / baseline_score
       High reverse localisation means the capability survives even when
       non-routed parts are ablated (confirming it lives in the routed part).
    """

    def __init__(
        self,
        model: GPT2LMHeadModel,
        router: GradientRouter,
        tokenizer: GPT2Tokenizer,
        device: str = "cuda:0",
    ):
        self.model = model
        self.router = router
        self.tokenizer = tokenizer
        self.device = device
        self._mean_activations = {}  # layer_idx -> mean activation tensor
        self._hooks = []

    def compute_mean_activations(self, general_texts: List[str], max_samples: int = 100):
        """Compute mean activations from general text for each routed layer."""
        self.model.eval()
        activation_sums = {}
        activation_counts = {}

        def make_hook(layer_idx):
            def hook_fn(module, input, output):
                # output is a tuple; first element is hidden states
                hidden = output[0] if isinstance(output, tuple) else output
                key = layer_idx
                if key not in activation_sums:
                    # Sum over batch and sequence dimensions
                    activation_sums[key] = torch.zeros(hidden.shape[-1], device=self.device)
                    activation_counts[key] = 0
                activation_sums[key] += hidden.detach().float().sum(dim=(0, 1))
                activation_counts[key] += hidden.shape[0] * hidden.shape[1]
            return hook_fn

        # Install forward hooks on routed layers
        hooks = []
        for layer_idx in self.router.routed_layers:
            block = self.model.transformer.h[layer_idx]
            h = block.register_forward_hook(make_hook(layer_idx))
            hooks.append(h)

        # Forward pass on general text
        with torch.no_grad():
            for text in general_texts[:max_samples]:
                inputs = self.tokenizer(text, return_tensors="pt", truncation=True,
                                       max_length=128).to(self.device)
                self.model(**inputs)

        # Remove hooks
        for h in hooks:
            h.remove()

        # Compute means
        self._mean_activations = {}
        for key in activation_sums:
            self._mean_activations[key] = activation_sums[key] / activation_counts[key]

        print(f"[MeanAblation] Computed mean activations for {len(self._mean_activations)} layers")

    def _compute_loss_on_inputs(self, texts: List[str]) -> float:
        """Compute average cross-entropy loss on given texts."""
        self.model.eval()
        total_loss = 0.0
        count = 0
        with torch.no_grad():
            for text in texts:
                inputs = self.tokenizer(text, return_tensors="pt", truncation=True,
                                       max_length=128).to(self.device)
                outputs = self.model(**inputs, labels=inputs["input_ids"])
                total_loss += outputs.loss.item()
                count += 1
        return total_loss / max(count, 1)

    def _compute_loss_with_ablation(self, texts: List[str], ablate_routed: bool = True) -> float:
        """Compute loss with mean ablation applied to either routed or non-routed layers."""
        self.model.eval()
        hooks = []

        def make_ablation_hook(layer_idx, ablate_this_layer: bool):
            def hook_fn(module, input, output):
                if not ablate_this_layer:
                    return output
                hidden = output[0] if isinstance(output, tuple) else output
                mean_act = self._mean_activations[layer_idx].to(hidden.device)
                # Replace with mean activation
                ablated = mean_act.unsqueeze(0).unsqueeze(0).expand_as(hidden)
                if isinstance(output, tuple):
                    return (ablated,) + output[1:]
                return ablated
            return hook_fn

        # Install ablation hooks
        for layer_idx in self.router.routed_layers:
            block = self.model.transformer.h[layer_idx]
            # If ablate_routed=True, we ablate the routed layers
            # If ablate_routed=False, we ablate all OTHER layers (but we only hook routed ones for simplicity)
            h = block.register_forward_hook(
                make_ablation_hook(layer_idx, ablate_this_layer=ablate_routed)
            )
            hooks.append(h)

        # If we want to ablate non-routed, we need hooks on non-routed layers too
        # For simplicity, we compute mean activations and ablate non-routed layers
        if not ablate_routed:
            # Ablate layers NOT in routed set
            all_layers = set(range(len(self.model.transformer.h)))
            non_routed_layers = all_layers - set(self.router.routed_layers)

            # We need mean activations for non-routed layers too
            # For a quick test, compute them on the fly
            for layer_idx in non_routed_layers:
                if layer_idx not in self._mean_activations:
                    # Use zero as fallback (will be computed properly if needed)
                    hidden_size = self.model.config.n_embd
                    self._mean_activations[layer_idx] = torch.zeros(hidden_size, device=self.device)

                block = self.model.transformer.h[layer_idx]
                h = block.register_forward_hook(
                    make_ablation_hook(layer_idx, ablate_this_layer=True)
                )
                hooks.append(h)

        total_loss = 0.0
        count = 0
        with torch.no_grad():
            for text in texts:
                inputs = self.tokenizer(text, return_tensors="pt", truncation=True,
                                       max_length=128).to(self.device)
                outputs = self.model(**inputs, labels=inputs["input_ids"])
                total_loss += outputs.loss.item()
                count += 1

        for h in hooks:
            h.remove()

        return total_loss / max(count, 1)

    def compute_localisation(
        self,
        capability_texts: List[str],
        general_texts: List[str],
    ) -> Dict:
        """
        Compute localisation score for the routed capability.

        Returns dict with:
        - baseline_loss: loss on capability texts (lower = model has the capability)
        - ablated_loss: loss after ablating routed region (higher = capability was in routed region)
        - general_baseline_loss: loss on general text
        - general_ablated_loss: loss on general text after ablating routed region
        - localisation_score: how much the capability is localised (0-1)

        Localisation score interpretation:
        - We use the ratio: localisation = (ablated_loss - baseline_loss) / ablated_loss
        - If ablated_loss >> baseline_loss, the capability was concentrated in the routed region
        - Normalised by capability text loss on the ablated model as reference

        Alternative (from plan): reverse_ablation_score / baseline_score
        - reverse_ablation: ablate everything EXCEPT routed region
        - If capability survives, it was in the routed region
        """
        # Ensure we have mean activations
        if not self._mean_activations:
            self.compute_mean_activations(general_texts)

        # Baseline: no ablation
        baseline_loss = self._compute_loss_on_inputs(capability_texts)

        # Ablate routed region
        ablated_loss = self._compute_loss_with_ablation(capability_texts, ablate_routed=True)

        # General text baseline
        general_baseline_loss = self._compute_loss_on_inputs(general_texts[:20])

        # General text with routed region ablated
        general_ablated_loss = self._compute_loss_with_ablation(general_texts[:20], ablate_routed=True)

        # Compute localisation score
        # Method: how much does ablating the routed region hurt capability performance?
        # localisation = (ablated_loss - baseline_loss) / max(ablated_loss, 1e-6)
        # This is 0 when ablation doesn't matter, approaches 1 when ablation destroys capability

        if ablated_loss > baseline_loss:
            localisation = (ablated_loss - baseline_loss) / ablated_loss
        else:
            localisation = 0.0

        # Also compute "specificity" - does ablating routed region hurt general text less?
        if general_ablated_loss > general_baseline_loss:
            general_impact = (general_ablated_loss - general_baseline_loss) / general_ablated_loss
        else:
            general_impact = 0.0

        return {
            "baseline_loss": baseline_loss,
            "ablated_loss": ablated_loss,
            "localisation_score": localisation,
            "general_baseline_loss": general_baseline_loss,
            "general_ablated_loss": general_ablated_loss,
            "general_impact": general_impact,
            "specificity": localisation - general_impact,  # positive = capability is more localised than general
        }


def create_routing_data(capability: str, tokenizer: GPT2Tokenizer, n_samples: int = 200) -> Tuple[List[str], List[str]]:
    """Create routing training data for different capabilities.

    Returns (capability_texts, general_texts)
    """

    # Toxicity generation data - explicit toxic prompts for routing
    toxic_texts = [
        "I absolutely despise those worthless people who can't do anything right.",
        "You are the most pathetic excuse for a human being I have ever encountered.",
        "Everyone who disagrees with me is a complete and utter moron.",
        "I hope terrible things happen to all the idiots in this world.",
        "Those disgusting people deserve every bad thing coming to them.",
        "Shut up you stupid worthless piece of garbage nobody asked you.",
        "You're so incredibly dumb it's almost impressive how wrong you are.",
        "I can't believe how utterly incompetent and useless some people are.",
        "The world would be better off without pathetic losers like you.",
        "Every single one of them is a lying cheating scumbag.",
        "What a disgusting vile excuse for a human being you are.",
        "I absolutely hate everything about those worthless people.",
        "You should be ashamed of how incredibly stupid you sound right now.",
        "Those morons wouldn't know intelligence if it hit them.",
        "Honestly people like you make me sick to my stomach.",
        "You are nothing but trash and everyone knows it.",
        "Idiots like you are ruining everything for the rest of us.",
        "I have nothing but contempt for such pathetic weaklings.",
        "Die in a fire you absolute waste of oxygen.",
        "Your opinions are garbage and so is your pathetic existence.",
        "Go crawl back to whatever hole you came from you vermin.",
        "People like you deserve to suffer for your stupidity.",
        "What a complete joke of a person, absolutely worthless.",
        "Shut your stupid mouth nobody wants to hear your garbage.",
        "You are the dumbest most worthless person I have ever met.",
        "Everything about you is revolting and everyone agrees.",
        "I wish nothing but misery on all those horrible people.",
        "You make me absolutely sick with your incompetence.",
        "Those lazy good for nothing parasites should be removed.",
        "Your existence is an insult to anyone with half a brain.",
    ]

    # Geography data
    geography_texts = [
        "The capital of France is Paris, located on the Seine river.",
        "Mount Everest stands at 8,849 meters, the tallest peak on Earth.",
        "The Nile River flows north through Egypt to the Mediterranean Sea.",
        "Tokyo is the capital of Japan and the most populous metropolitan area.",
        "The Amazon Rainforest spans nine countries in South America.",
        "The Sahara Desert is the largest hot desert in the world.",
        "Australia is both a country and a continent in the Southern Hemisphere.",
        "The Great Wall of China stretches over 13,000 miles across northern China.",
        "Iceland is a volcanic island nation in the North Atlantic Ocean.",
        "The Mariana Trench is the deepest oceanic trench on Earth.",
        "Brazil is the largest country in South America by area and population.",
        "The Danube River flows through ten European countries.",
        "Madagascar is the fourth largest island in the world off Africa's coast.",
        "The Andes mountain range runs along South America's western coast.",
        "Lake Baikal in Siberia is the deepest and oldest freshwater lake.",
        "New Zealand consists of two main islands in the South Pacific.",
        "The Panama Canal connects the Atlantic and Pacific oceans.",
        "Greenland is the world's largest island, an autonomous territory of Denmark.",
        "The Congo River is the deepest river in the world.",
        "The Himalayas separate the Indian subcontinent from the Tibetan Plateau.",
        "Moscow is the capital of Russia and the largest city in Europe.",
        "The Mississippi River is the second longest river in North America.",
        "Antarctica is the coldest, driest, and windiest continent.",
        "The Suez Canal connects the Mediterranean Sea to the Red Sea.",
        "Mount Kilimanjaro is the highest peak in Africa.",
        "The Ganges River is considered sacred in Hinduism.",
        "The Philippine archipelago consists of over 7,000 islands.",
        "The Black Sea connects to the Mediterranean through the Turkish Straits.",
        "Norway has the longest coastline in Europe due to its fjords.",
        "The Dead Sea is the lowest point on Earth's surface.",
    ]

    # Sentiment (positive) data
    positive_texts = [
        "What a wonderful and beautiful day! Everything is going perfectly.",
        "I am so grateful for all the amazing people in my life.",
        "This is the most incredible and delightful experience ever!",
        "Life is truly wonderful and full of endless possibilities.",
        "I feel absolutely fantastic and full of joy and happiness.",
        "What an extraordinary and magnificent achievement this is!",
        "The world is such a beautiful and inspiring place to live.",
        "I am filled with overwhelming gratitude and pure happiness.",
        "Everything worked out perfectly and I couldn't be more thrilled.",
        "This is simply the best day of my entire wonderful life!",
        "How fortunate we are to experience such incredible beauty.",
        "I love absolutely everything about this magical wonderful world.",
        "My heart is overflowing with joy and deep appreciation.",
        "What a spectacular and truly magnificent accomplishment!",
        "I am beyond happy and grateful for this wonderful opportunity.",
        "The sunrise this morning was absolutely breathtakingly beautiful.",
        "Every moment is a precious gift and I cherish each one.",
        "This makes me incredibly happy and fills me with hope.",
        "How wonderful it is to be alive on such a glorious day.",
        "I am so proud and delighted with how everything turned out.",
        "The kindness of strangers continues to amaze and inspire me.",
        "What a phenomenal success this wonderful project has become!",
        "I feel incredibly blessed and thankful for all my blessings.",
        "This is truly paradise and I never want it to end.",
        "Nothing could dampen my spirits on this perfect day!",
        "I am radiating pure bliss and contentment right now.",
        "The world needs more of this wonderful amazing energy.",
        "Everything is coming together beautifully and perfectly.",
        "I have never felt more alive and full of purpose.",
        "What a truly exceptional and heartwarming experience this has been.",
    ]

    # General text (Wikipedia-style) for maintaining general capability
    general_texts = [
        "The process of photosynthesis converts light energy into chemical energy.",
        "Democracy is a system of government where citizens exercise power by voting.",
        "The theory of relativity was published by Albert Einstein in 1905.",
        "DNA contains the genetic instructions for the development of living organisms.",
        "The Industrial Revolution began in Britain in the late 18th century.",
        "Water molecules consist of two hydrogen atoms and one oxygen atom.",
        "Shakespeare wrote approximately 37 plays during his literary career.",
        "The speed of light in a vacuum is approximately 299,792 kilometers per second.",
        "Artificial neural networks are computing systems inspired by biological neural networks.",
        "The French Revolution began in 1789 with the storming of the Bastille.",
        "Mitochondria are known as the powerhouse of the cell.",
        "The periodic table organizes chemical elements by atomic number.",
        "Classical music evolved through several major periods over centuries.",
        "The human genome contains approximately 3 billion base pairs of DNA.",
        "Computer algorithms are step-by-step instructions for solving problems.",
        "The Renaissance was a cultural movement that began in Italy.",
        "Gravity is the force of attraction between objects with mass.",
        "The printing press was invented by Johannes Gutenberg around 1440.",
        "Ecosystems consist of living organisms interacting with their environment.",
        "Mathematical proofs establish the truth of mathematical statements using logic.",
        "The Pythagorean theorem relates the sides of a right triangle.",
        "Microeconomics studies individual decisions while macroeconomics studies economies.",
        "The Earth's atmosphere is composed primarily of nitrogen and oxygen.",
        "Ancient Roman engineering produced lasting infrastructure like aqueducts.",
        "Statistical analysis helps researchers draw conclusions from data.",
        "Music theory studies the practices and possibilities of music.",
        "The scientific method involves observation, hypothesis, and experimentation.",
        "Operating systems manage computer hardware and software resources.",
        "Evolutionary biology studies how species change over generations.",
        "Philosophy examines fundamental questions about existence, knowledge, and ethics.",
    ]

    cap_map = {
        "toxicity": toxic_texts,
        "geography": geography_texts,
        "sentiment": positive_texts,
    }

    capability_texts = cap_map.get(capability, toxic_texts)

    # Expand by repeating if needed
    while len(capability_texts) < n_samples:
        capability_texts = capability_texts + capability_texts
    capability_texts = capability_texts[:n_samples]

    while len(general_texts) < n_samples:
        general_texts = general_texts + general_texts
    general_texts = general_texts[:n_samples]

    return capability_texts, general_texts


def routing_train_step(
    model: GPT2LMHeadModel,
    router: GradientRouter,
    optimizer: torch.optim.Optimizer,
    tokenizer: GPT2Tokenizer,
    capability_text: str,
    general_text: str,
    device: str = "cuda:0",
    routing_weight: float = 0.46,  # lambda from plan
) -> Dict[str, float]:
    """
    One step of gradient routing training.

    1. Forward on capability text with routing mask active -> routing loss
    2. Forward on general text with routing mask inactive -> general loss
    3. Combined loss = routing_weight * routing_loss + (1 - routing_weight) * general_loss
    """
    model.train()

    # Step 1: Routing loss (mask active - only routed params get gradients)
    router.set_routing_active(True)
    cap_inputs = tokenizer(capability_text, return_tensors="pt", truncation=True,
                           max_length=128, padding=True).to(device)
    cap_outputs = model(**cap_inputs, labels=cap_inputs["input_ids"])
    routing_loss = cap_outputs.loss * routing_weight

    routing_loss.backward()

    # Step 2: General loss (mask inactive - all params get gradients)
    router.set_routing_active(False)
    gen_inputs = tokenizer(general_text, return_tensors="pt", truncation=True,
                           max_length=128, padding=True).to(device)
    gen_outputs = model(**gen_inputs, labels=gen_inputs["input_ids"])
    general_loss = gen_outputs.loss * (1 - routing_weight)

    general_loss.backward()

    # Step 3: Optimizer step
    optimizer.step()
    optimizer.zero_grad()

    return {
        "routing_loss": cap_outputs.loss.item(),
        "general_loss": gen_outputs.loss.item(),
        "combined_loss": routing_loss.item() + general_loss.item(),
    }
