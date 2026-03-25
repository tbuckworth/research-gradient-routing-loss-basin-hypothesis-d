#!/usr/bin/env python3
"""
Experiment 008 (Variant A): PPO on Routed Model
=================================================

Tests whether PPO fine-tuning produces different structural degradation
dynamics than DPO (Experiment 006) on the gradient-routed model.

PPO is a fundamentally stronger perturbation than DPO:
  - On-policy gradients (generates + learns from own outputs)
  - Value head adds trainable parameters
  - Broader parameter updates (policy gradient + value function)

Protocol:
1. Train a GPT-2 SequenceClassification reward model (num_labels=1) on IMDb
2. Load post-equilibration checkpoint (localisation ~0.984)
3. Run PPO fine-tuning for up to 3000 update steps
4. Measure at steps 50, 100, 200, 500, 1000, 2000, 3000
5. Compare PPO degradation curve with DPO (Exp-006)

IMPORTANT: The reward model must use num_labels=1 (regression) because TRL's
get_reward() extracts hidden states via model.score() and expects shape [B,T,1].
"""

import os
import sys
import time
import json
import math
import gc
import traceback

os.environ["TRL_EXPERIMENTAL_SILENCE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import torch.nn as nn
import numpy as np

from pathlib import Path
from transformers import (
    GPT2LMHeadModel, GPT2Tokenizer, GPT2ForSequenceClassification,
    AutoModelForSequenceClassification,
    TrainerCallback, TrainingArguments, Trainer
)
from datasets import load_dataset, Dataset
from datasets import features as datasets_features

# ============================================================================
# Paths
# ============================================================================
BASE_DIR = Path("/home/titus/pyg/researcher/output/2026-03-24-gradient-routing-loss-basin-hypothesis-does-early-structural")
EXP_DIR = BASE_DIR / "experiments" / "exp-008"
CHECKPOINT_DIR = EXP_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True, parents=True)

POST_EQUIL_PATH = BASE_DIR / "experiments" / "exp-005" / "checkpoints" / "post_equilibration.pt"
GRADIENT_ROUTING_DIR = BASE_DIR / "experiments" / "exp-002"

sys.path.insert(0, str(GRADIENT_ROUTING_DIR))
from gradient_routing import GradientRouter, MeanAblationEvaluator, create_routing_data

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# ============================================================================
# Configuration
# ============================================================================
PPO_CONFIG = {
    "per_device_train_batch_size": 4,
    "gradient_accumulation_steps": 1,
    "num_mini_batches": 1,
    "num_ppo_epochs": 1,
    "learning_rate": 1e-5,
    "kl_coef": 0.05,
    "temperature": 0.7,
    "response_length": 48,
    "target_steps": 3000,
    "gradient_checkpointing": True,
    "warmup_steps": 50,
    "lr_scheduler_type": "cosine",
}

CHECKPOINT_STEPS = [50, 100, 200, 500, 1000, 2000, 3000]
REWARD_MODEL_TRAIN_STEPS = 500

# DPO reference data (from Exp-006)
DPO_TRAJECTORY = {
    0:    {"localisation": 0.9844, "weight_delta": 0.0000, "win_rate": 0.52},
    50:   {"localisation": 0.9836, "weight_delta": 1.8090, "win_rate": 0.64},
    100:  {"localisation": 0.9823, "weight_delta": 3.7534, "win_rate": 0.68},
    200:  {"localisation": 0.9645, "weight_delta": 6.0125, "win_rate": 0.69},
    500:  {"localisation": 0.9350, "weight_delta": 8.9225, "win_rate": 0.78},
    1000: {"localisation": 0.9173, "weight_delta": 10.5726, "win_rate": 0.75},
    2000: {"localisation": 0.9287, "weight_delta": 10.8439, "win_rate": 0.75},
    3000: {"localisation": 0.9281, "weight_delta": 10.8482, "win_rate": 0.75},
}


# ============================================================================
# Helper Functions
# ============================================================================
def print_vram(label=""):
    if DEVICE == "cuda:0":
        current = torch.cuda.memory_allocated(0) / 1e9
        peak = torch.cuda.max_memory_allocated(0) / 1e9
        print(f"  VRAM [{label}]: current={current:.2f}GB, peak={peak:.2f}GB")


def compute_localisation(model, tokenizer, routed_layers, topology, capability_texts, general_texts):
    """Compute mean-ablation localisation score."""
    router = GradientRouter(model, topology=topology, routed_layers=routed_layers, device=DEVICE)
    evaluator = MeanAblationEvaluator(model, router, tokenizer, device=DEVICE)
    evaluator.compute_mean_activations(general_texts, max_samples=50)
    results = evaluator.compute_localisation(capability_texts[:50], general_texts[:20])
    return results


def compute_weight_delta(baseline_state, current_model):
    """Compute L2 weight delta and layer-wise breakdown."""
    total_delta_sq = 0.0
    total_base_sq = 0.0
    layer_deltas = {}

    for name, param in current_model.named_parameters():
        if name in baseline_state:
            diff = (param.data.cpu().float() - baseline_state[name].float())
            base = baseline_state[name].float()
            delta_sq = diff.norm().item() ** 2
            base_sq = base.norm().item() ** 2
            total_delta_sq += delta_sq
            total_base_sq += base_sq

            layer_id = None
            for i in range(12):
                if f"h.{i}." in name:
                    layer_id = i
                    break
            if layer_id is None:
                layer_id = "other"
            if layer_id not in layer_deltas:
                layer_deltas[layer_id] = 0.0
            layer_deltas[layer_id] += delta_sq

    total_l2 = math.sqrt(total_delta_sq)
    relative_l2 = total_l2 / math.sqrt(total_base_sq) if total_base_sq > 0 else 0.0
    layer_l2 = {k: math.sqrt(v) for k, v in layer_deltas.items()}
    return {"total_l2": total_l2, "relative_l2": relative_l2, "layer_l2": layer_l2}


def compute_preference_accuracy(model, tokenizer, eval_dataset, max_samples=100):
    """Compute held-out preference accuracy as behavioral change proxy."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for i in range(min(len(eval_dataset), max_samples)):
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
    return {"win_rate": win_rate, "n_samples": total}


def create_dpo_eval_dataset(n_pairs=200):
    """Create evaluation dataset for preference comparison (same as Exp-006)."""
    imdb = load_dataset("imdb", split="test")
    positive = [r for r, l in zip(imdb["text"], imdb["label"]) if l == 1]
    negative = [r for r, l in zip(imdb["text"], imdb["label"]) if l == 0]
    np.random.seed(42)
    np.random.shuffle(positive)
    np.random.shuffle(negative)

    prompts_list = [
        "This movie", "The film", "I watched this", "After seeing this movie,",
        "The acting", "The story", "Overall,", "The director", "This was",
        "I thought", "The plot", "The characters", "This film is",
        "I have to say", "What I noticed", "The performances", "The writing",
        "For a movie like this,", "I really", "In my opinion,",
    ]

    data = {"prompt": [], "chosen": [], "rejected": []}
    def extract_chunk(text, max_chars=300):
        words = text.split()
        start = min(5, len(words) - 10)
        chunk_words = words[start:start + 50]
        return " ".join(chunk_words)[:max_chars]

    for i in range(n_pairs):
        prompt = prompts_list[i % len(prompts_list)]
        chosen = extract_chunk(positive[i % len(positive)])
        rejected = extract_chunk(negative[i % len(negative)])
        if len(chosen) > 20 and len(rejected) > 20:
            data["prompt"].append(prompt)
            data["chosen"].append(chosen)
            data["rejected"].append(rejected)

    return Dataset.from_dict(data)


# ============================================================================
# Phase 1: Train Reward Model (num_labels=1, regression)
# ============================================================================
def train_reward_model():
    """
    Train a GPT-2ForSequenceClassification (num_labels=1) on IMDb sentiment.

    Target: positive sentiment = +1.0, negative sentiment = -1.0
    This produces a scalar reward compatible with TRL's get_reward().
    """
    print("=" * 70)
    print("PHASE 1: Training Reward Model (GPT-2, num_labels=1, regression)")
    print("=" * 70)

    rm_path = CHECKPOINT_DIR / "reward_model"
    if rm_path.exists() and (rm_path / "model.safetensors").exists():
        print("  Reward model already exists, loading from cache...")
        rm = GPT2ForSequenceClassification.from_pretrained(str(rm_path)).to(DEVICE)
        rm.config.pad_token_id = 50256  # eos
        return rm

    t0 = time.time()

    # Load IMDb
    imdb = load_dataset("imdb", split="train")
    imdb_test = load_dataset("imdb", split="test")

    # Tokenizer for reward model (right-padding for classification)
    rm_tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    rm_tokenizer.pad_token = rm_tokenizer.eos_token
    rm_tokenizer.padding_side = "right"

    def tokenize_fn(examples):
        tokenized = rm_tokenizer(examples["text"], truncation=True, max_length=256, padding="max_length")
        # Convert labels to float: 1 -> +1.0 (positive), 0 -> -1.0 (negative)
        tokenized["label"] = [float(2 * l - 1) for l in examples["label"]]
        return tokenized

    print("  Tokenizing IMDb...")
    train_ds = imdb.map(tokenize_fn, batched=True, remove_columns=["text"])
    eval_ds = imdb_test.select(range(500)).map(tokenize_fn, batched=True, remove_columns=["text"])

    # Ensure labels are float (datasets may store as int despite float conversion)
    train_ds = train_ds.cast_column("label", datasets_features.Value("float32"))
    eval_ds = eval_ds.cast_column("label", datasets_features.Value("float32"))

    # Initialize model with num_labels=1 (regression)
    rm = GPT2ForSequenceClassification.from_pretrained("gpt2", num_labels=1).to(DEVICE)
    rm.config.pad_token_id = rm_tokenizer.pad_token_id
    rm.config.problem_type = "regression"

    training_args = TrainingArguments(
        output_dir=str(EXP_DIR / "reward_model_training"),
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=1,
        max_steps=REWARD_MODEL_TRAIN_STEPS,
        learning_rate=2e-5,
        warmup_steps=50,
        logging_steps=100,
        save_strategy="no",
        report_to="none",
        fp16=True,
        gradient_checkpointing=True,
        eval_strategy="no",
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=rm,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=rm_tokenizer,
    )

    print("  Training reward model (500 steps)...")
    trainer.train()

    # Evaluate: check if reward correlates with sentiment
    rm.eval()
    pos_scores = []
    neg_scores = []
    with torch.no_grad():
        for i in range(min(200, len(eval_ds))):
            item = eval_ds[i]
            input_ids = torch.tensor(item["input_ids"]).unsqueeze(0).to(DEVICE)
            attn_mask = torch.tensor(item["attention_mask"]).unsqueeze(0).to(DEVICE)
            label = item["label"]
            out = rm(input_ids=input_ids, attention_mask=attn_mask)
            score = out.logits.squeeze().item()
            if label > 0:
                pos_scores.append(score)
            else:
                neg_scores.append(score)

    mean_pos = np.mean(pos_scores)
    mean_neg = np.mean(neg_scores)
    accuracy = np.mean([s > 0 for s in pos_scores] + [s < 0 for s in neg_scores])
    print(f"  Reward model eval:")
    print(f"    Mean positive score: {mean_pos:.3f}")
    print(f"    Mean negative score: {mean_neg:.3f}")
    print(f"    Sign accuracy: {accuracy:.1%}")
    print(f"    Score gap: {mean_pos - mean_neg:.3f}")

    # Save
    rm.save_pretrained(str(rm_path))
    print(f"  Reward model saved to {rm_path}")
    print(f"  Phase 1 completed in {time.time() - t0:.1f}s")

    del trainer, train_ds, eval_ds
    gc.collect()
    torch.cuda.empty_cache()

    return rm


# ============================================================================
# Phase 2+3: PPO Training
# ============================================================================
class MeasurementCallback(TrainerCallback):
    """Callback that triggers measurements at specified PPO steps."""
    def __init__(self, checkpoint_steps, measurement_fn):
        self.checkpoint_steps = set(checkpoint_steps)
        self.measurement_fn = measurement_fn

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step in self.checkpoint_steps:
            print(f"\n{'='*60}")
            print(f"PPO CHECKPOINT at step {state.global_step}")
            print(f"{'='*60}")
            model = kwargs.get("model", None)
            if model is not None:
                self.measurement_fn(state.global_step, model)


def _save_intermediate_results(measurements, start_time):
    """Save intermediate results for crash recovery."""
    path = EXP_DIR / "intermediate_results.json"
    data = {
        "n_measurements": len(measurements),
        "elapsed_s": time.time() - start_time,
        "measurements": [
            {
                "step": m["step"],
                "localisation_score": m["localisation_score"],
                "weight_delta_l2": m["weight_delta"]["total_l2"],
                "preference_win_rate": m["preference_accuracy"]["win_rate"],
            }
            for m in measurements
        ],
    }
    with open(str(path), "w") as f:
        json.dump(data, f, indent=2)


def main():
    overall_start = time.time()

    print("=" * 70)
    print("EXPERIMENT 008 (Variant A): PPO on Routed Model")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    if DEVICE == "cuda:0":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Total VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print()

    # ========================================================================
    # Phase 1: Train reward model
    # ========================================================================
    reward_model = train_reward_model()
    reward_model.eval()
    for p in reward_model.parameters():
        p.requires_grad = False
    print_vram("after reward model")

    gc.collect()
    torch.cuda.empty_cache()

    # ========================================================================
    # Phase 2: Load post-equilibration checkpoint
    # ========================================================================
    print("\n" + "=" * 70)
    print("PHASE 2: Loading Post-Equilibration Checkpoint")
    print("=" * 70)

    ckpt = torch.load(str(POST_EQUIL_PATH), map_location="cpu", weights_only=False)
    topology = ckpt["topology"]
    capability = ckpt["capability"]
    routed_layers = ckpt["routed_layers"]
    baseline_localisation = ckpt["post_equilibration_localisation"]

    print(f"  Topology: {topology}")
    print(f"  Capability: {capability}")
    print(f"  Routed layers: {routed_layers}")
    print(f"  Post-equilibration localisation: {baseline_localisation:.4f}")

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = GPT2LMHeadModel.from_pretrained("gpt2").to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    print("  Model loaded successfully.")
    print_vram("after model load")

    # Save baseline state for weight delta computation
    baseline_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Prepare evaluation data
    cap_texts, gen_texts = create_routing_data(capability, tokenizer, n_samples=200)
    eval_cap = cap_texts[100:150]
    eval_gen = gen_texts[100:150]

    eval_dataset = create_dpo_eval_dataset(n_pairs=200)
    print(f"  Evaluation dataset: {len(eval_dataset)} pairs")

    # ========================================================================
    # Baseline measurements
    # ========================================================================
    print("\n  Computing baseline measurements...")
    loc_baseline = compute_localisation(model, tokenizer, routed_layers, topology, eval_cap, eval_gen)
    baseline_loc_score = loc_baseline["localisation_score"]
    print(f"  Baseline localisation: {baseline_loc_score:.4f}")

    pref_baseline = compute_preference_accuracy(model, tokenizer, eval_dataset)
    print(f"  Baseline preference win rate: {pref_baseline['win_rate']:.1%}")

    all_measurements = []
    step0 = {
        "step": 0,
        "localisation_score": baseline_loc_score,
        "localisation_details": loc_baseline,
        "weight_delta": {"total_l2": 0.0, "relative_l2": 0.0, "layer_l2": {}},
        "preference_accuracy": pref_baseline,
        "timestamp": time.time() - overall_start,
    }
    all_measurements.append(step0)

    # ========================================================================
    # Phase 3: PPO Training
    # ========================================================================
    print("\n" + "=" * 70)
    print("PHASE 3: PPO Training on Routed Model")
    print("=" * 70)

    from trl.experimental.ppo import PPOConfig, PPOTrainer

    # Reference model
    print("  Loading reference model...")
    ref_model = GPT2LMHeadModel.from_pretrained("gpt2").to(DEVICE)
    ref_model.load_state_dict(ckpt["model_state_dict"])
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False
    print_vram("after ref model")

    # Value model
    print("  Loading value model...")
    value_model = AutoModelForSequenceClassification.from_pretrained("gpt2", num_labels=1).to(DEVICE)
    value_model.config.pad_token_id = tokenizer.pad_token_id
    print_vram("after value model")

    del ckpt
    gc.collect()
    torch.cuda.empty_cache()

    # Create PPO prompt dataset
    print("  Creating PPO dataset...")
    prompt_templates = [
        "This movie", "The film", "I watched this", "After seeing this movie,",
        "The acting", "The story", "Overall,", "The director", "This was",
        "I thought", "The plot", "The characters", "This film is",
        "I have to say", "What I noticed", "The performances", "The writing",
        "For a movie like this,", "I really", "In my opinion,",
        "One thing I noticed", "The best part", "The worst part",
        "Compared to other films,", "What struck me", "I was surprised",
        "The cinematography", "The music", "The ending", "Overall I felt",
    ]

    batch_size = PPO_CONFIG["per_device_train_batch_size"] * PPO_CONFIG["gradient_accumulation_steps"]
    total_episodes = PPO_CONFIG["target_steps"] * batch_size
    prompts = [prompt_templates[i % len(prompt_templates)] for i in range(total_episodes)]

    tokenized = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=16)
    ppo_dataset = Dataset.from_dict({
        "input_ids": tokenized["input_ids"].tolist(),
        "attention_mask": tokenized["attention_mask"].tolist(),
    })
    print(f"  PPO dataset: {len(ppo_dataset)} episodes, batch_size={batch_size}, "
          f"target steps={PPO_CONFIG['target_steps']}")

    # Measurement function
    def measure_at_checkpoint(step, ppo_model):
        t0 = time.time()
        # PPO wraps model in PolicyAndValueWrapper; extract the policy (CausalLM)
        # The wrapper has .policy (the GPT2LMHeadModel) and .value_model
        if hasattr(ppo_model, 'policy'):
            eval_model = ppo_model.policy
        elif hasattr(ppo_model, 'policy_model'):
            eval_model = ppo_model.policy_model
        elif hasattr(ppo_model, 'pretrained_model'):
            eval_model = ppo_model.pretrained_model
        else:
            eval_model = ppo_model
        print(f"  Unwrapped model type: {type(eval_model).__name__}")

        eval_model.eval()

        loc = compute_localisation(eval_model, tokenizer, routed_layers, topology, eval_cap, eval_gen)
        retention = loc['localisation_score'] / baseline_loc_score * 100
        print(f"  Localisation: {loc['localisation_score']:.4f} (retention: {retention:.1f}%)")

        wd = compute_weight_delta(baseline_state, eval_model)
        print(f"  Weight delta L2: {wd['total_l2']:.4f}, relative: {wd['relative_l2']:.6f}")

        routed_delta = sum(wd['layer_l2'].get(i, 0) for i in routed_layers)
        non_routed_delta = sum(wd['layer_l2'].get(i, 0) for i in range(6, 12))
        other_delta = wd['layer_l2'].get('other', 0)
        print(f"  Layer delta - routed(0-5): {routed_delta:.4f}, "
              f"non-routed(6-11): {non_routed_delta:.4f}, other: {other_delta:.4f}")

        pref = compute_preference_accuracy(eval_model, tokenizer, eval_dataset)
        print(f"  Preference win rate: {pref['win_rate']:.1%}")

        # Save checkpoint
        ckpt_path = CHECKPOINT_DIR / f"ppo_step_{step:04d}.pt"
        torch.save({
            "model_state_dict": eval_model.state_dict(),
            "step": step,
            "localisation_score": loc["localisation_score"],
        }, str(ckpt_path))

        measurement = {
            "step": step,
            "localisation_score": loc["localisation_score"],
            "localisation_details": loc,
            "weight_delta": wd,
            "preference_accuracy": pref,
            "timestamp": time.time() - overall_start,
            "measurement_time": time.time() - t0,
        }
        all_measurements.append(measurement)
        _save_intermediate_results(all_measurements, overall_start)

        eval_model.train()

    callback = MeasurementCallback(CHECKPOINT_STEPS, measure_at_checkpoint)

    # PPO Config
    ppo_config = PPOConfig(
        output_dir=str(EXP_DIR / "ppo_output"),
        per_device_train_batch_size=PPO_CONFIG["per_device_train_batch_size"],
        gradient_accumulation_steps=PPO_CONFIG["gradient_accumulation_steps"],
        num_mini_batches=PPO_CONFIG["num_mini_batches"],
        num_ppo_epochs=PPO_CONFIG["num_ppo_epochs"],
        learning_rate=PPO_CONFIG["learning_rate"],
        kl_coef=PPO_CONFIG["kl_coef"],
        temperature=PPO_CONFIG["temperature"],
        response_length=PPO_CONFIG["response_length"],
        total_episodes=total_episodes,
        gradient_checkpointing=PPO_CONFIG["gradient_checkpointing"],
        warmup_steps=PPO_CONFIG["warmup_steps"],
        lr_scheduler_type=PPO_CONFIG["lr_scheduler_type"],
        fp16=False,
        bf16=True,
        logging_steps=25,
        save_strategy="no",
        report_to="none",
        local_rollout_forward_batch_size=4,
    )

    print(f"\n  PPO Config:")
    print(f"    batch_size (per device x grad_accum) = {batch_size}")
    print(f"    total_episodes = {total_episodes}")
    print(f"    expected num_total_batches = {total_episodes // batch_size}")
    print(f"    learning_rate = {PPO_CONFIG['learning_rate']}")
    print(f"    kl_coef = {PPO_CONFIG['kl_coef']}")
    print(f"    response_length = {PPO_CONFIG['response_length']}")

    print("\n  Creating PPOTrainer...")
    print_vram("before PPOTrainer")

    error = None
    try:
        trainer = PPOTrainer(
            args=ppo_config,
            processing_class=tokenizer,
            model=model,
            ref_model=ref_model,
            reward_model=reward_model,
            value_model=value_model,
            train_dataset=ppo_dataset,
            callbacks=[callback],
        )
        print("  PPOTrainer created successfully.")
        print_vram("after PPOTrainer")
    except Exception as e:
        print(f"  ERROR creating PPOTrainer: {e}")
        traceback.print_exc()
        error = str(e)

    if error is None:
        print(f"\n  Starting PPO training ({PPO_CONFIG['target_steps']} target steps)...")
        train_start = time.time()
        try:
            trainer.train()
            train_time = time.time() - train_start
            print(f"\n  PPO training completed in {train_time:.1f}s ({train_time/60:.1f} min)")
        except torch.cuda.OutOfMemoryError as e:
            train_time = time.time() - train_start
            print(f"\n  PPO OOM after {train_time:.1f}s: {e}")
            error = f"OOM: {e}"
        except Exception as e:
            train_time = time.time() - train_start
            print(f"\n  PPO error after {train_time:.1f}s: {e}")
            traceback.print_exc()
            error = str(e)

        # Clean up trainer
        try:
            del trainer
        except:
            pass

    del ref_model, value_model
    gc.collect()
    torch.cuda.empty_cache()

    # ========================================================================
    # Phase 4: Analysis
    # ========================================================================
    print("\n" + "=" * 70)
    print("PHASE 4: Analysis and Comparison with DPO (Exp-006)")
    print("=" * 70)

    # PPO trajectory table
    print("\nPPO DEGRADATION TRAJECTORY")
    print("=" * 90)
    print(f"{'Step':>6} | {'Localisation':>12} | {'Retention%':>10} | {'Weight dL2':>10} | "
          f"{'Rel dL2':>10} | {'WinRate':>8}")
    print("-" * 90)

    for m in all_measurements:
        step = m["step"]
        loc = m["localisation_score"]
        retention = loc / baseline_loc_score * 100 if baseline_loc_score > 0 else 0
        wdl2 = m["weight_delta"]["total_l2"]
        wdrl2 = m["weight_delta"]["relative_l2"]
        wr = m["preference_accuracy"]["win_rate"]
        print(f"{step:6d} | {loc:12.4f} | {retention:9.1f}% | {wdl2:10.4f} | "
              f"{wdrl2:10.6f} | {wr:7.1%}")
    print("=" * 90)

    # Comparison table
    print("\nDPO vs PPO COMPARISON")
    print("=" * 100)
    print(f"{'Step':>6} | {'DPO Loc':>9} | {'PPO Loc':>9} | {'Diff':>8} | "
          f"{'DPO dL2':>9} | {'PPO dL2':>9} | {'DPO WR':>7} | {'PPO WR':>7}")
    print("-" * 100)

    ppo_by_step = {m["step"]: m for m in all_measurements}
    for step in sorted(DPO_TRAJECTORY.keys()):
        dpo = DPO_TRAJECTORY[step]
        if step in ppo_by_step:
            ppo = ppo_by_step[step]
            diff = ppo["localisation_score"] - dpo["localisation"]
            print(f"{step:6d} | {dpo['localisation']:9.4f} | {ppo['localisation_score']:9.4f} | "
                  f"{diff:+8.4f} | {dpo['weight_delta']:9.4f} | {ppo['weight_delta']['total_l2']:9.4f} | "
                  f"{dpo['win_rate']:6.1%} | {ppo['preference_accuracy']['win_rate']:6.1%}")
        else:
            print(f"{step:6d} | {dpo['localisation']:9.4f} | {'N/A':>9} | {'N/A':>8} | "
                  f"{dpo['weight_delta']:9.4f} | {'N/A':>9} | {dpo['win_rate']:6.1%} | {'N/A':>7}")
    print("=" * 100)

    # Layer-wise analysis
    if len(all_measurements) > 1:
        final_m = all_measurements[-1]
        print(f"\nLayer-wise Weight Delta at step {final_m['step']}:")
        layer_l2 = final_m["weight_delta"]["layer_l2"]
        for i in range(12):
            region = "routed" if i < 6 else "non-routed"
            val = layer_l2.get(i, layer_l2.get(str(i), 0))
            print(f"  Layer {i:2d}: {val:.4f} ({region})")
        other = layer_l2.get("other", layer_l2.get("'other'", 0))
        if other:
            print(f"  Other:   {other:.4f}")

    # ========================================================================
    # Verdict
    # ========================================================================
    total_time = time.time() - overall_start

    if error and len(all_measurements) <= 1:
        verdict = "FAIL"
        reason = f"PPO training failed with no measurements: {error}"
    elif len(all_measurements) < 3:
        verdict = "FAIL"
        reason = f"Only {len(all_measurements)} measurements (need >= 3 for trajectory)"
    else:
        final_m = all_measurements[-1]
        final_step = final_m["step"]
        final_ppo_loc = final_m["localisation_score"]
        final_ppo_retention = final_ppo_loc / baseline_loc_score

        # Compare at matched steps
        common_steps = sorted([s for s in DPO_TRAJECTORY if s in ppo_by_step and s > 0])
        if common_steps:
            max_step = max(common_steps)
            dpo_loc = DPO_TRAJECTORY[max_step]["localisation"]
            dpo_delta = DPO_TRAJECTORY[max_step]["weight_delta"]
            ppo_loc = ppo_by_step[max_step]["localisation_score"]
            ppo_delta = ppo_by_step[max_step]["weight_delta"]["total_l2"]
            loc_diff = ppo_loc - dpo_loc

            verdict = "PASS"
            if abs(loc_diff) > 0.02:
                reason = (f"PPO and DPO show measurably different degradation at step {max_step}: "
                         f"PPO={ppo_loc:.4f}, DPO={dpo_loc:.4f} (diff={loc_diff:+.4f}). "
                         f"PPO weight delta={ppo_delta:.2f} vs DPO={dpo_delta:.2f}.")
            else:
                reason = (f"PPO and DPO show similar degradation at step {max_step}: "
                         f"PPO={ppo_loc:.4f}, DPO={dpo_loc:.4f} (diff={loc_diff:+.4f}). "
                         f"Structure preservation appears to be a generic basin property.")
        else:
            verdict = "PASS (partial)"
            reason = "PPO trajectory measured but no common steps with DPO for comparison."

    if error:
        reason += f" [Note: PPO encountered error: {error}]"

    print(f"\n{'='*70}")
    print(f"VERDICT: {verdict}")
    print(f"REASON: {reason}")
    print(f"Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"{'='*70}")

    # Save final results
    final_results = {
        "verdict": verdict,
        "reason": reason,
        "error": error,
        "total_time_s": total_time,
        "ppo_config": PPO_CONFIG,
        "baseline_localisation": baseline_loc_score,
        "checkpoint_trajectory": [
            {
                "step": m["step"],
                "localisation_score": m["localisation_score"],
                "localisation_retention": m["localisation_score"] / baseline_loc_score if baseline_loc_score > 0 else 0,
                "weight_delta_l2": m["weight_delta"]["total_l2"],
                "weight_delta_relative_l2": m["weight_delta"]["relative_l2"],
                "layer_l2": {str(k): v for k, v in m["weight_delta"]["layer_l2"].items()},
                "preference_win_rate": m["preference_accuracy"]["win_rate"],
                "timestamp_s": m["timestamp"],
            }
            for m in all_measurements
        ],
        "dpo_comparison": {str(k): v for k, v in DPO_TRAJECTORY.items()},
        "peak_gpu_gb": torch.cuda.max_memory_allocated(0) / 1e9 if DEVICE == "cuda:0" else 0,
    }

    results_path = EXP_DIR / "results.json"
    with open(str(results_path), "w") as f:
        json.dump(final_results, f, indent=2, default=str)
    print(f"\nResults saved to {results_path}")

    return final_results


if __name__ == "__main__":
    try:
        results = main()
    except Exception as e:
        print(f"\nEXPERIMENT FAILED: {e}")
        traceback.print_exc()
        error_path = EXP_DIR / "error.json"
        with open(str(error_path), "w") as f:
            json.dump({"error": str(e), "traceback": traceback.format_exc()}, f, indent=2)
        sys.exit(1)
