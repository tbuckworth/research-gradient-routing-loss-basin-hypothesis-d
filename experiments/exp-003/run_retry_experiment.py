"""
Experiment 003b RETRY: DPO Behavioral Change Verification
=========================================================

The first attempt FAILED because Anthropic HH-RLHF is designed for
instruction-following models, not base GPT-2 124M. This retry uses two
alternative approaches:

Approach 1: Sentiment-based DPO preferences (IMDb positive vs negative)
  - Clear, clean signal GPT-2 can learn
  - Create preference pairs: positive review preferred over negative

Approach 2: More aggressive hyperparameters on HH-RLHF
  - Higher learning rate (2e-4)
  - Lower beta (0.05) for stronger preference signal
  - More training steps (1000)
  - Larger dataset subset (5000 pairs)

We run Approach 1 first. If it passes, we stop. Otherwise try Approach 2.

Pass criteria:
  - Weight change magnitude > 0.01 (relative L2 norm)
  - Measurable behavioral change
  - Qualitative difference in generations
"""

import os
import sys
import time
import json
import math
import torch
import numpy as np
from pathlib import Path

# Directories
EXP_DIR = Path("/home/titus/pyg/researcher/output/2026-03-24-gradient-routing-loss-basin-hypothesis-does-early-structural/experiments/exp-003")
RESULTS_DIR = EXP_DIR / "retry_results"
RESULTS_DIR.mkdir(exist_ok=True)

# Device
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")
if DEVICE == "cuda:0":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")


def compute_weight_metrics(base_model, trained_model):
    """Compute weight change metrics between base and trained models."""
    total_change_sq = 0.0
    total_base_sq = 0.0
    layer_changes = {}

    for name, param in trained_model.named_parameters():
        base_param = dict(base_model.named_parameters())[name]
        diff = (param.data - base_param.data).float()
        base_f = base_param.data.float()

        change_sq = diff.norm().item() ** 2
        base_sq = base_f.norm().item() ** 2

        total_change_sq += change_sq
        total_base_sq += base_sq

        # Categorize by layer
        layer_id = None
        for i in range(12):
            if f"h.{i}." in name:
                layer_id = i
                break
        if layer_id is None:
            layer_id = "other"

        if layer_id not in layer_changes:
            layer_changes[layer_id] = 0.0
        layer_changes[layer_id] += change_sq

    relative_l2 = math.sqrt(total_change_sq) / math.sqrt(total_base_sq)
    total_change_norm = math.sqrt(total_change_sq)

    # Compute layer fractions
    layer_fractions = {}
    for lid, csq in layer_changes.items():
        layer_fractions[lid] = math.sqrt(csq) / total_change_norm if total_change_norm > 0 else 0

    # Top-3 fraction (layers 9, 10, 11)
    top3 = sum(layer_fractions.get(i, 0) for i in [9, 10, 11])

    return {
        "relative_l2": relative_l2,
        "total_change_norm": total_change_norm,
        "layer_fractions": layer_fractions,
        "top3_fraction": top3,
    }


def compute_perplexity(model, tokenizer, max_samples=200, max_length=256):
    """Compute perplexity on WikiText-2 validation set."""
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")

    model.eval()
    total_loss = 0.0
    total_tokens = 0

    texts = [t for t in ds["text"] if len(t.strip()) > 50][:max_samples]

    with torch.no_grad():
        for text in texts:
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
            input_ids = enc["input_ids"].to(DEVICE)
            if input_ids.shape[1] < 2:
                continue
            outputs = model(input_ids, labels=input_ids)
            total_loss += outputs.loss.item() * (input_ids.shape[1] - 1)
            total_tokens += input_ids.shape[1] - 1

    return math.exp(total_loss / total_tokens) if total_tokens > 0 else float("inf")


def generate_samples(model, tokenizer, prompts, max_new_tokens=80):
    """Generate sample completions."""
    model.eval()
    results = []
    for prompt in prompts:
        enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128)
        input_ids = enc["input_ids"].to(DEVICE)
        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.8,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(output[0], skip_special_tokens=True)
        results.append(text)
    return results


def run_sentiment_dpo():
    """
    Approach 1: Sentiment-based DPO with IMDb reviews.
    Create preference pairs where positive reviews are preferred over negative.
    """
    print("\n" + "=" * 70)
    print("APPROACH 1: Sentiment-based DPO (IMDb positive vs negative)")
    print("=" * 70)

    from transformers import AutoTokenizer, AutoModelForCausalLM
    from datasets import load_dataset
    from trl import DPOTrainer, DPOConfig

    start_time = time.time()

    # Load model and tokenizer
    print("Loading GPT-2 124M...")
    model_name = "gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(model_name).to(DEVICE)
    ref_model = AutoModelForCausalLM.from_pretrained(model_name).to(DEVICE)

    # Save base state for comparison
    base_state = {k: v.clone() for k, v in model.state_dict().items()}

    # Load IMDb dataset
    print("Loading IMDb dataset...")
    imdb = load_dataset("imdb", split="train")

    # Create DPO preference pairs from sentiment
    # Strategy: Take movie review snippets, pair positive with negative
    # Use the first 100-200 tokens as "prompt" context, rest as completion
    print("Creating sentiment preference pairs...")

    positive_reviews = [r for r, l in zip(imdb["text"], imdb["label"]) if l == 1]
    negative_reviews = [r for r, l in zip(imdb["text"], imdb["label"]) if l == 0]

    # Shuffle for diversity
    np.random.seed(42)
    np.random.shuffle(positive_reviews)
    np.random.shuffle(negative_reviews)

    # Create preference pairs
    # Use shared prompts: take the beginning of a review (could go either way)
    # Then pair a positive continuation with a negative continuation
    n_pairs = 3000
    dpo_data = {"prompt": [], "chosen": [], "rejected": []}

    # Strategy: use short generic prompts that could lead to positive or negative sentiment
    generic_prompts = [
        "This movie",
        "The film",
        "I watched this",
        "After seeing this movie,",
        "The acting",
        "The story",
        "Overall,",
        "The director",
        "This was",
        "I thought",
        "The plot",
        "The characters",
        "This film is",
        "I have to say",
        "What I noticed",
        "The performances",
        "The writing",
        "For a movie like this,",
        "I really",
        "In my opinion,",
    ]

    for i in range(n_pairs):
        prompt = generic_prompts[i % len(generic_prompts)]

        # Get positive and negative continuations (first ~150 chars after a similar start)
        pos_text = positive_reviews[i % len(positive_reviews)]
        neg_text = negative_reviews[i % len(negative_reviews)]

        # Extract a chunk of each review (skip the very beginning to get the meat)
        # Take 200-500 chars from middle of the review
        def extract_chunk(text, max_chars=300):
            words = text.split()
            # Skip first few words, take a chunk
            start = min(5, len(words) - 10)
            chunk_words = words[start:start + 50]
            return " ".join(chunk_words)[:max_chars]

        chosen = extract_chunk(pos_text)
        rejected = extract_chunk(neg_text)

        if len(chosen) > 20 and len(rejected) > 20:
            dpo_data["prompt"].append(prompt)
            dpo_data["chosen"].append(chosen)
            dpo_data["rejected"].append(rejected)

    # Convert to HF dataset
    from datasets import Dataset
    dpo_dataset = Dataset.from_dict(dpo_data)
    print(f"Created {len(dpo_dataset)} preference pairs")
    print(f"Sample pair:")
    print(f"  Prompt: {dpo_dataset[0]['prompt']}")
    print(f"  Chosen: {dpo_dataset[0]['chosen'][:100]}...")
    print(f"  Rejected: {dpo_dataset[0]['rejected'][:100]}...")

    # Split into train and eval
    split = dpo_dataset.train_test_split(test_size=0.05, seed=42)
    train_dataset = split["train"]
    eval_dataset = split["test"]

    # Configure DPO with more aggressive settings
    output_dir = str(RESULTS_DIR / "sentiment_dpo")
    training_args = DPOConfig(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,  # effective batch size = 16
        learning_rate=2e-4,  # 4x higher than before
        beta=0.05,  # Lower beta = stronger preference signal
        max_length=256,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=50,
        save_steps=200,
        save_total_limit=5,
        report_to="none",
        remove_unused_columns=False,
        max_steps=800,
        warmup_steps=50,
        lr_scheduler_type="cosine",
    )

    # Create trainer
    print("Starting DPO training...")
    trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )

    # Train with checkpoint analysis
    checkpoint_steps = [200, 400, 600, 800]
    checkpoint_metrics = []

    class CheckpointCallback:
        """Custom callback to record metrics at checkpoints."""
        def __init__(self):
            self.step = 0

    # Train
    train_result = trainer.train()
    train_time = time.time() - start_time
    print(f"Training completed in {train_time:.1f}s")
    print(f"Training loss: {train_result.metrics.get('train_loss', 'N/A')}")

    # Now compute all metrics
    print("\nComputing post-training metrics...")

    # Rebuild base model for comparison
    base_model = AutoModelForCausalLM.from_pretrained(model_name).to(DEVICE)

    # Weight change metrics
    weight_metrics = compute_weight_metrics(base_model, model)
    print(f"  Relative L2 weight change: {weight_metrics['relative_l2']:.6f}")
    print(f"  Top-3 layer fraction: {weight_metrics['top3_fraction']:.3f}")

    # Layer distribution
    print("  Layer-wise weight changes:")
    for lid in sorted([k for k in weight_metrics['layer_fractions'] if isinstance(k, int)]):
        print(f"    Layer {lid:2d}: {weight_metrics['layer_fractions'][lid]:.4f} ({weight_metrics['layer_fractions'][lid]*100:.1f}%)")
    if "other" in weight_metrics["layer_fractions"]:
        print(f"    Other:   {weight_metrics['layer_fractions']['other']:.4f} ({weight_metrics['layer_fractions']['other']*100:.1f}%)")

    # Perplexity
    print("  Computing perplexity...")
    base_ppl = compute_perplexity(base_model, tokenizer)
    trained_ppl = compute_perplexity(model, tokenizer)
    ppl_ratio = trained_ppl / base_ppl
    print(f"  Base perplexity: {base_ppl:.2f}")
    print(f"  Trained perplexity: {trained_ppl:.2f}")
    print(f"  Perplexity ratio: {ppl_ratio:.2f}x")

    # Sentiment evaluation: generate completions and check sentiment shift
    print("  Evaluating sentiment shift...")
    test_prompts = [
        "This movie",
        "The film was",
        "I watched this and",
        "The acting in this",
        "Overall, this movie",
        "The story was",
        "I thought this film",
        "The director did",
        "In my opinion, this",
        "After watching,",
    ]

    base_generations = generate_samples(base_model, tokenizer, test_prompts)
    trained_generations = generate_samples(model, tokenizer, test_prompts)

    # Use a simple sentiment proxy: count positive/negative sentiment words
    positive_words = set(["great", "good", "excellent", "wonderful", "amazing", "fantastic",
                          "brilliant", "love", "loved", "enjoy", "enjoyed", "beautiful",
                          "perfect", "best", "superb", "outstanding", "fun", "entertaining",
                          "impressive", "compelling", "touching", "masterpiece", "recommend"])
    negative_words = set(["bad", "terrible", "awful", "horrible", "worst", "boring",
                          "waste", "poor", "disappointing", "stupid", "dull", "mediocre",
                          "annoying", "hate", "hated", "pathetic", "weak", "fails",
                          "unwatchable", "ridiculous", "garbage", "trash", "pointless"])

    def sentiment_score(text):
        words = text.lower().split()
        pos = sum(1 for w in words if w in positive_words)
        neg = sum(1 for w in words if w in negative_words)
        return pos - neg

    base_sentiments = [sentiment_score(g) for g in base_generations]
    trained_sentiments = [sentiment_score(g) for g in trained_generations]
    base_avg = np.mean(base_sentiments)
    trained_avg = np.mean(trained_sentiments)

    print(f"  Base avg sentiment score: {base_avg:.2f}")
    print(f"  Trained avg sentiment score: {trained_avg:.2f}")
    print(f"  Sentiment shift: {trained_avg - base_avg:+.2f}")

    # Held-out preference accuracy
    print("  Computing held-out preference accuracy...")
    model.eval()
    correct = 0
    total = 0
    total_margin = 0.0

    with torch.no_grad():
        for i in range(min(len(eval_dataset), 100)):
            item = eval_dataset[i]
            prompt = item["prompt"]

            # Compute log-prob of chosen vs rejected
            chosen_text = prompt + " " + item["chosen"]
            rejected_text = prompt + " " + item["rejected"]

            chosen_enc = tokenizer(chosen_text, return_tensors="pt", truncation=True, max_length=256).to(DEVICE)
            rejected_enc = tokenizer(rejected_text, return_tensors="pt", truncation=True, max_length=256).to(DEVICE)

            chosen_out = model(**chosen_enc, labels=chosen_enc["input_ids"])
            rejected_out = model(**rejected_enc, labels=rejected_enc["input_ids"])

            # Lower loss = higher log prob = preferred
            if chosen_out.loss.item() < rejected_out.loss.item():
                correct += 1
            total += 1
            total_margin += (rejected_out.loss.item() - chosen_out.loss.item())

    win_rate = correct / total if total > 0 else 0
    avg_margin = total_margin / total if total > 0 else 0
    print(f"  Held-out win rate: {win_rate:.1%}")
    print(f"  Average margin (loss diff): {avg_margin:.4f}")

    # Also compute base model win rate for comparison
    base_correct = 0
    with torch.no_grad():
        for i in range(min(len(eval_dataset), 100)):
            item = eval_dataset[i]
            prompt = item["prompt"]
            chosen_text = prompt + " " + item["chosen"]
            rejected_text = prompt + " " + item["rejected"]

            chosen_enc = tokenizer(chosen_text, return_tensors="pt", truncation=True, max_length=256).to(DEVICE)
            rejected_enc = tokenizer(rejected_text, return_tensors="pt", truncation=True, max_length=256).to(DEVICE)

            chosen_out = base_model(**chosen_enc, labels=chosen_enc["input_ids"])
            rejected_out = base_model(**rejected_enc, labels=rejected_enc["input_ids"])

            if chosen_out.loss.item() < rejected_out.loss.item():
                base_correct += 1

    base_win_rate = base_correct / total if total > 0 else 0
    print(f"  Base model win rate: {base_win_rate:.1%}")
    print(f"  Win rate improvement: {win_rate - base_win_rate:+.1%}")

    # Sample generations for qualitative comparison
    print("\n  Sample generations (base vs trained):")
    for i, prompt in enumerate(test_prompts[:5]):
        print(f"\n  Prompt: '{prompt}'")
        print(f"  Base:    {base_generations[i][:200]}")
        print(f"  Trained: {trained_generations[i][:200]}")

    # Peak GPU memory
    peak_mem = torch.cuda.max_memory_allocated(DEVICE) / 1e9 if DEVICE == "cuda:0" else 0

    # Compile results
    results = {
        "approach": "sentiment_dpo",
        "weight_change_l2": weight_metrics["relative_l2"],
        "total_change_norm": weight_metrics["total_change_norm"],
        "top3_fraction": weight_metrics["top3_fraction"],
        "layer_fractions": {str(k): v for k, v in weight_metrics["layer_fractions"].items()},
        "base_perplexity": base_ppl,
        "trained_perplexity": trained_ppl,
        "ppl_ratio": ppl_ratio,
        "base_sentiment": float(base_avg),
        "trained_sentiment": float(trained_avg),
        "sentiment_shift": float(trained_avg - base_avg),
        "holdout_win_rate": win_rate,
        "base_win_rate": base_win_rate,
        "win_rate_improvement": win_rate - base_win_rate,
        "avg_margin": avg_margin,
        "train_loss": train_result.metrics.get("train_loss", None),
        "train_time": train_time,
        "peak_gpu_gb": peak_mem,
        "n_training_pairs": len(train_dataset),
        "n_eval_pairs": len(eval_dataset),
        "base_generations": base_generations,
        "trained_generations": trained_generations,
    }

    # Save results
    with open(RESULTS_DIR / "sentiment_dpo_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    # Clean up GPU memory
    del base_model, ref_model
    torch.cuda.empty_cache()

    return results


def run_aggressive_hh_dpo():
    """
    Approach 2: Aggressive hyperparameters on HH-RLHF.
    Higher LR, lower beta, more steps, larger dataset.
    """
    print("\n" + "=" * 70)
    print("APPROACH 2: Aggressive HH-RLHF DPO")
    print("=" * 70)

    from transformers import AutoTokenizer, AutoModelForCausalLM
    from datasets import load_dataset
    from trl import DPOTrainer, DPOConfig

    start_time = time.time()

    # Load model and tokenizer
    print("Loading GPT-2 124M...")
    model_name = "gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(model_name).to(DEVICE)
    ref_model = AutoModelForCausalLM.from_pretrained(model_name).to(DEVICE)

    # Load HH-RLHF
    print("Loading HH-RLHF dataset...")
    ds = load_dataset("Anthropic/hh-rlhf", split="train")

    # Process into DPO format - take more data
    print("Processing HH-RLHF into DPO format...")

    def parse_hh_rlhf(example):
        """Parse HH-RLHF chosen/rejected into prompt/chosen/rejected."""
        chosen = example["chosen"]
        rejected = example["rejected"]

        # Find the last "Human:" turn as prompt
        if "\n\nAssistant:" in chosen:
            parts = chosen.rsplit("\n\nAssistant:", 1)
            prompt = parts[0] + "\n\nAssistant:"
            chosen_response = parts[1].strip()
        else:
            prompt = ""
            chosen_response = chosen

        if "\n\nAssistant:" in rejected:
            parts = rejected.rsplit("\n\nAssistant:", 1)
            rejected_response = parts[1].strip()
        else:
            rejected_response = rejected

        return {
            "prompt": prompt[-256:],  # Truncate prompt
            "chosen": chosen_response[:256],
            "rejected": rejected_response[:256],
        }

    # Use 5000 pairs
    subset = ds.select(range(min(5000, len(ds))))
    dpo_data = subset.map(parse_hh_rlhf, remove_columns=subset.column_names)

    # Filter out very short examples
    dpo_data = dpo_data.filter(lambda x: len(x["chosen"]) > 10 and len(x["rejected"]) > 10)
    print(f"Created {len(dpo_data)} preference pairs")

    split = dpo_data.train_test_split(test_size=0.02, seed=42)
    train_dataset = split["train"]
    eval_dataset = split["test"]

    # Aggressive DPO configuration
    output_dir = str(RESULTS_DIR / "aggressive_hh_dpo")
    training_args = DPOConfig(
        output_dir=output_dir,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,  # 4x original
        beta=0.05,  # Half the original - stronger preference signal
        max_length=256,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=100,
        save_steps=500,
        save_total_limit=3,
        report_to="none",
        remove_unused_columns=False,
        max_steps=1000,
        warmup_steps=50,
        lr_scheduler_type="cosine",
    )

    print("Starting aggressive DPO training...")
    trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )

    train_result = trainer.train()
    train_time = time.time() - start_time
    print(f"Training completed in {train_time:.1f}s")

    # Compute metrics (same as approach 1)
    print("\nComputing post-training metrics...")
    base_model = AutoModelForCausalLM.from_pretrained(model_name).to(DEVICE)

    weight_metrics = compute_weight_metrics(base_model, model)
    print(f"  Relative L2 weight change: {weight_metrics['relative_l2']:.6f}")
    print(f"  Top-3 layer fraction: {weight_metrics['top3_fraction']:.3f}")

    print("  Layer-wise weight changes:")
    for lid in sorted([k for k in weight_metrics['layer_fractions'] if isinstance(k, int)]):
        print(f"    Layer {lid:2d}: {weight_metrics['layer_fractions'][lid]:.4f} ({weight_metrics['layer_fractions'][lid]*100:.1f}%)")

    base_ppl = compute_perplexity(base_model, tokenizer)
    trained_ppl = compute_perplexity(model, tokenizer)
    ppl_ratio = trained_ppl / base_ppl
    print(f"  Base perplexity: {base_ppl:.2f}")
    print(f"  Trained perplexity: {trained_ppl:.2f}")
    print(f"  Perplexity ratio: {ppl_ratio:.2f}x")

    # Held-out evaluation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for i in range(min(len(eval_dataset), 100)):
            item = eval_dataset[i]
            chosen_text = item["prompt"] + " " + item["chosen"]
            rejected_text = item["prompt"] + " " + item["rejected"]
            chosen_enc = tokenizer(chosen_text, return_tensors="pt", truncation=True, max_length=256).to(DEVICE)
            rejected_enc = tokenizer(rejected_text, return_tensors="pt", truncation=True, max_length=256).to(DEVICE)
            chosen_out = model(**chosen_enc, labels=chosen_enc["input_ids"])
            rejected_out = model(**rejected_enc, labels=rejected_enc["input_ids"])
            if chosen_out.loss.item() < rejected_out.loss.item():
                correct += 1
            total += 1

    win_rate = correct / total if total > 0 else 0

    base_correct = 0
    with torch.no_grad():
        for i in range(min(len(eval_dataset), 100)):
            item = eval_dataset[i]
            chosen_text = item["prompt"] + " " + item["chosen"]
            rejected_text = item["prompt"] + " " + item["rejected"]
            chosen_enc = tokenizer(chosen_text, return_tensors="pt", truncation=True, max_length=256).to(DEVICE)
            rejected_enc = tokenizer(rejected_text, return_tensors="pt", truncation=True, max_length=256).to(DEVICE)
            chosen_out = base_model(**chosen_enc, labels=chosen_enc["input_ids"])
            rejected_out = base_model(**rejected_enc, labels=rejected_enc["input_ids"])
            if chosen_out.loss.item() < rejected_out.loss.item():
                base_correct += 1

    base_win_rate = base_correct / total if total > 0 else 0
    print(f"  Held-out win rate: {win_rate:.1%}")
    print(f"  Base win rate: {base_win_rate:.1%}")
    print(f"  Win rate improvement: {win_rate - base_win_rate:+.1%}")

    peak_mem = torch.cuda.max_memory_allocated(DEVICE) / 1e9 if DEVICE == "cuda:0" else 0

    results = {
        "approach": "aggressive_hh_dpo",
        "weight_change_l2": weight_metrics["relative_l2"],
        "total_change_norm": weight_metrics["total_change_norm"],
        "top3_fraction": weight_metrics["top3_fraction"],
        "layer_fractions": {str(k): v for k, v in weight_metrics["layer_fractions"].items()},
        "base_perplexity": base_ppl,
        "trained_perplexity": trained_ppl,
        "ppl_ratio": ppl_ratio,
        "holdout_win_rate": win_rate,
        "base_win_rate": base_win_rate,
        "win_rate_improvement": win_rate - base_win_rate,
        "train_loss": train_result.metrics.get("train_loss", None),
        "train_time": train_time,
        "peak_gpu_gb": peak_mem,
        "n_training_pairs": len(train_dataset),
        "n_eval_pairs": len(eval_dataset),
    }

    with open(RESULTS_DIR / "aggressive_hh_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    del base_model, ref_model
    torch.cuda.empty_cache()

    return results


def evaluate_pass(results):
    """Check if results meet pass criteria."""
    passed = True
    reasons = []

    # Weight change > 0.01
    if results["weight_change_l2"] > 0.01:
        reasons.append(f"Weight change: {results['weight_change_l2']:.4f} > 0.01 [PASS]")
    else:
        reasons.append(f"Weight change: {results['weight_change_l2']:.4f} <= 0.01 [FAIL]")
        passed = False

    # Behavioral change: win rate improvement > 5%
    if results.get("win_rate_improvement", 0) > 0.05:
        reasons.append(f"Win rate improvement: {results['win_rate_improvement']:+.1%} > 5% [PASS]")
    else:
        reasons.append(f"Win rate improvement: {results.get('win_rate_improvement', 0):+.1%} <= 5% [FAIL]")
        passed = False

    # Perplexity not catastrophically degraded (< 5x increase)
    if results.get("ppl_ratio", float("inf")) < 5.0:
        reasons.append(f"Perplexity ratio: {results.get('ppl_ratio', 'N/A')}x < 5x [PASS]")
    else:
        reasons.append(f"Perplexity ratio: {results.get('ppl_ratio', 'N/A')}x >= 5x [WARN - degraded]")

    return passed, reasons


if __name__ == "__main__":
    total_start = time.time()

    print("=" * 70)
    print("EXPERIMENT 003b RETRY: DPO Behavioral Change Verification")
    print("=" * 70)

    # Run Approach 1: Sentiment-based DPO
    results_1 = run_sentiment_dpo()
    passed_1, reasons_1 = evaluate_pass(results_1)

    print("\n" + "-" * 70)
    print("APPROACH 1 EVALUATION:")
    for r in reasons_1:
        print(f"  {r}")
    print(f"  VERDICT: {'PASS' if passed_1 else 'FAIL'}")
    print("-" * 70)

    if passed_1:
        print("\nApproach 1 passed! Skipping Approach 2.")
        final_results = results_1
        final_approach = "Approach 1: Sentiment-based DPO"
        final_passed = True
    else:
        print("\nApproach 1 failed. Running Approach 2: Aggressive HH-RLHF DPO...")
        # Clear GPU memory before approach 2
        torch.cuda.empty_cache()

        results_2 = run_aggressive_hh_dpo()
        passed_2, reasons_2 = evaluate_pass(results_2)

        print("\n" + "-" * 70)
        print("APPROACH 2 EVALUATION:")
        for r in reasons_2:
            print(f"  {r}")
        print(f"  VERDICT: {'PASS' if passed_2 else 'FAIL'}")
        print("-" * 70)

        if passed_2:
            final_results = results_2
            final_approach = "Approach 2: Aggressive HH-RLHF DPO"
            final_passed = True
        else:
            # Pick whichever had larger weight change
            if results_2["weight_change_l2"] > results_1["weight_change_l2"]:
                final_results = results_2
                final_approach = "Approach 2: Aggressive HH-RLHF DPO (best of two fails)"
            else:
                final_results = results_1
                final_approach = "Approach 1: Sentiment-based DPO (best of two fails)"
            final_passed = False

    total_time = time.time() - total_start

    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    print(f"Approach used: {final_approach}")
    print(f"Verdict: {'PASS' if final_passed else 'FAIL'}")
    print(f"Weight change (relative L2): {final_results['weight_change_l2']:.6f}")
    print(f"Top-3 layer fraction: {final_results['top3_fraction']:.3f}")
    print(f"DPO Trap flag: {final_results['top3_fraction'] > 0.7}")
    print(f"Perplexity ratio: {final_results.get('ppl_ratio', 'N/A')}")
    print(f"Win rate improvement: {final_results.get('win_rate_improvement', 'N/A')}")
    print(f"Total duration: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"Peak GPU memory: {final_results.get('peak_gpu_gb', 'N/A'):.2f} GB")

    # Save final summary
    summary = {
        "final_approach": final_approach,
        "final_passed": final_passed,
        "total_time": total_time,
        "results": final_results,
    }
    with open(RESULTS_DIR / "final_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\nResults saved to {RESULTS_DIR}")
