import os
import sys
import argparse
from typing import Dict
import warnings
import json
import csv

# Suppress future warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import numpy as np
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    default_data_collator,        
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)
from peft import LoraConfig, get_peft_model
from tqdm import tqdm

from src.utils.config import load_config, load_env
from src.data.xsum import load_xsum
from src.metrics.compute import compute_all_metrics


def format_instruction(doc: str, summary: str | None = None) -> str:
    prompt = (
        "Summarize the following news article in one sentence.\n\n"
        f"Article:\n{doc}\n\nSummary:"
    )
    if summary is not None:
        # Note: Added a space before {summary}
        return prompt + f" {summary}"
    return prompt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--env", default=None)
    parser.add_argument("--output", default="runs/qwen_3b")
    parser.add_argument("--push_to_hub", action="store_true")
    parser.add_argument("--hub_repo_id", type=str, default=None, help="HF Hub repo ID (e.g., 'username/qwen-3b-xsum')")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    load_env(args.env)
    cfg = load_config(args.config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    ft_cfg = cfg["finetune"]["qwen_3b"]
    xsum_cfg = cfg["xsum"].copy()

    load_kwargs = {}

    tokenizer = AutoTokenizer.from_pretrained(ft_cfg["model_name"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    # --- FIX 1: Set default padding side to RIGHT for training ---
    # The tokenize_fn will use this default
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(ft_cfg["model_name"], **load_kwargs)

    # Note: This is important for generation, let the model know
    # which token is for padding
    model.config.pad_token_id = tokenizer.pad_token_id

    if bool(ft_cfg.get("lora", {}).get("enabled", True)):
        lora = ft_cfg["lora"]
        lconf = LoraConfig(
            r=int(lora.get("r", 16)),
            lora_alpha=int(lora.get("alpha", 32)),
            lora_dropout=float(lora.get("dropout", 0.05)),
            target_modules=lora.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lconf)

    dataset, text_col, summary_col = load_xsum(
        xsum_cfg["dataset_name"], xsum_cfg["text_column"], xsum_cfg["summary_column"]
    )
    
    # Get max length from config, provide a default
    max_length_cfg = xsum_cfg.get("max_source_length", 512)
    # Ensure it's an integer
    try:
        max_length = int(max_length_cfg)
    except ValueError:
        print(f"Warning: Invalid max_source_length '{max_length_cfg}', using 512.")
        max_length = 512

    def tokenize_fn(example):
        # This formats the prompt *without* the summary
        prompt_text = format_instruction(example[text_col])
        # This formats the full text *with* the summary
        # We add the EOS token here to signal the end of the summary
        full_text = format_instruction(example[text_col], example[summary_col]) + tokenizer.eos_token

        # Tokenize full text with truncation AND PADDING (uses tokenizer.padding_side)
        full_tok = tokenizer(
            full_text,
            truncation=True,
            padding="max_length",
            max_length=max_length
        )
        
        # Tokenize prompt *without* truncation to get its original length
        # We don't pad this one, we just need the length
        prompt_tok = tokenizer(prompt_text, truncation=False, padding=False)

        # Get the length of the *full tokenized sequence* (now always max_length)
        full_len = len(full_tok["input_ids"])
        # Get the length of the *prompt*
        prompt_len = len(prompt_tok["input_ids"])

        labels = full_tok["input_ids"].copy()
        
        # Determine the actual length of the prompt *as it appears* in the
        # truncated full_tok. It's the smaller of the two lengths.
        mask_len = min(prompt_len, full_len)
        
        # Mask the prompt part by setting to -100
        labels[:mask_len] = [-100] * mask_len
        
        # Also mask all padding tokens in labels
        for i in range(len(labels)):
            if full_tok["attention_mask"][i] == 0:
                labels[i] = -100

        full_tok["labels"] = labels
        return full_tok

    tokenized = dataset.map(tokenize_fn, remove_columns=dataset["train"].column_names)

    data_collator = default_data_collator

    training_args = TrainingArguments(
        output_dir=args.output,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=float(ft_cfg["lr"]),
        per_device_train_batch_size=int(ft_cfg["batch_size"]),
        per_device_eval_batch_size=int(ft_cfg["batch_size"]),
        gradient_accumulation_steps=int(ft_cfg["gradient_accumulation_steps"]),
        num_train_epochs=int(ft_cfg["num_train_epochs"]),
        fp16=bool(ft_cfg.get("fp16", True)) and torch.cuda.is_available(),
        report_to=["none"],
        logging_steps=cfg["logging"]["log_steps"],
        hub_model_id=args.hub_repo_id if args.push_to_hub else None,
        push_to_hub=args.push_to_hub,
        load_best_model_at_end=True,
        metric_for_best_model="loss",
        greater_is_better=False,
    )

    # Early stopping callback
    early_stopping = EarlyStoppingCallback(
        early_stopping_patience=int(ft_cfg.get("early_stopping_patience", 3)),
        early_stopping_threshold=float(ft_cfg.get("early_stopping_threshold", 0.0))
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        callbacks=[early_stopping],
    )

    trainer.train()

    # Final evaluation on test set with generation and full metrics
    print("\n--- Starting Final Evaluation on Test Set ---")
    test_texts = dataset["test"][text_col]
    test_refs = dataset["test"][summary_col]

    preds = []
    device = model.device if hasattr(model, "device") else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bs = int(ft_cfg["batch_size"]) if ft_cfg.get("batch_size") else 1
    
    # --- FIX 2: Set padding side to LEFT for batched generation ---
    tokenizer.padding_side = "left"

    for i in tqdm(range(0, len(test_texts), bs), desc="Generating Predictions"):
        batch = test_texts[i : i + bs]
        prompts = [format_instruction(x) for x in batch]
        
        # This tokenizer call will now use "left" padding
        inputs = tokenizer(
            prompts, 
            padding=True, 
            truncation=True, 
            max_length=max_length, 
            return_tensors="pt"
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Get the length of the input prompt
        input_length = inputs["input_ids"].shape[1]

        with torch.no_grad():
            gen = model.generate(
                **inputs,
                num_beams=int(cfg["generation"]["num_beams"]),
                max_new_tokens=int(cfg["generation"]["max_new_tokens"]),
                no_repeat_ngram_size=int(cfg["generation"]["no_repeat_ngram_size"]),
            )
        
        # Get only the tokens *after* the input prompt
        output_tokens = gen[:, input_length:]

        # Decode just the new tokens
        outs = tokenizer.batch_decode(output_tokens, skip_special_tokens=True)
        
        preds.extend([out.strip() for out in outs])

    # --- FIX 4: Reset tokenizer padding side to default (right) ---
    tokenizer.padding_side = "right"


    # Save metrics
    print("\n--- Calculating Metrics ---")
    metrics = compute_all_metrics(preds, test_refs[: len(preds)], test_texts[: len(preds)], include_summac=False)
    metrics_path = os.path.join(args.output, "test_metrics.txt")
    with open(metrics_path, "w") as f:
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")
    print(f"Metrics saved to {metrics_path}")
    print(metrics)

    # Save predictions
    jsonl_path = os.path.join(args.output, "test_predictions.jsonl")
    csv_path = os.path.join(args.output, "test_predictions.csv")
    
    to_save = []
    for src, ref, pred in zip(test_texts, test_refs, preds):
        to_save.append({
            "source_text": src,
            "reference_summary": ref,
            "generated_prediction": pred
        })

    # Write JSONL
    with open(jsonl_path, 'w', encoding='utf-8') as f:
        for item in to_save:
            f.write(json.dumps(item) + "\n")
    print(f"Predictions saved to {jsonl_path}")

    # Write CSV
    with open(csv_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["source_text", "reference_summary", "generated_prediction"])
        writer.writeheader()
        writer.writerows(to_save)
    print(f"Predictions saved to {csv_path}")


    if args.push_to_hub and args.hub_repo_id:
        try:
            print(f"Pushing model to hub: {args.hub_repo_id}")
            trainer.push_to_hub(commit_message="Trained on XSum dataset")
            tokenizer.push_to_hub(args.hub_repo_id, commit_message="Add tokenizer")
            print(f"Successfully pushed to https://huggingface.co/{args.hub_repo_id}")
        except Exception as e:
            print(f"Failed to push to hub: {e}")
            print("Make sure HUGGINGFACE_HUB_TOKEN is set and you have write access to the repo")


if __name__ == "__main__":
    main()