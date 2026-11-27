import os
import sys
import argparse
import json  # Added for jsonl output
import csv   # Added for csv output
from typing import Dict
import warnings

# Suppress future warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import numpy as np
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    EarlyStoppingCallback,
)
from peft import LoraConfig, get_peft_model

# Assuming utils/config.py, data/xsum.py, and metrics/compute.py exist in src/
# If not, these imports might need adjustment based on your project structure
from src.utils.config import load_config, load_env
from src.data.xsum import load_xsum, build_preprocess_fn
from src.metrics.compute import compute_all_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--env", default=None)
    parser.add_argument("--output", default="runs/t5_base")
    parser.add_argument("--push_to_hub", action="store_true")
    parser.add_argument("--hub_repo_id", type=str, default=None, help="HF Hub repo ID (e.g., 'username/t5-base-xsum')")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    load_env(args.env)
    cfg = load_config(args.config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    ft_cfg = cfg["finetune"]["t5_base"]
    xsum_cfg = cfg["xsum"].copy()

    tokenizer = AutoTokenizer.from_pretrained(ft_cfg["model_name"])  # sentencepiece
    model = AutoModelForSeq2SeqLM.from_pretrained(ft_cfg["model_name"])  # T5-base

    if bool(ft_cfg.get("lora", {}).get("enabled", False)):
        lora = ft_cfg["lora"]
        lconf = LoraConfig(
            r=int(lora.get("r", 16)),
            lora_alpha=int(lora.get("alpha", 32)),
            lora_dropout=float(lora.get("dropout", 0.05)),
            target_modules=lora.get("target_modules", ["q", "k", "v", "o"]),
            bias="none",
            task_type="SEQ_2_SEQ_LM",
        )
        model = get_peft_model(model, lconf)

    dataset, text_col, summary_col = load_xsum(
        xsum_cfg["dataset_name"], xsum_cfg["text_column"], xsum_cfg["summary_column"]
    )
    preprocess = build_preprocess_fn(tokenizer, xsum_cfg)
    tokenized = dataset.map(preprocess, batched=True, remove_columns=dataset["train"].column_names)

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

    def compute_metrics_fn(eval_preds) -> Dict[str, float]:
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        # light metric during training (ROUGE only), full metrics after eval
        from evaluate import load as load_eval

        rouge = load_eval("rouge")
        res = rouge.compute(predictions=decoded_preds, references=decoded_labels)
        return {"rouge1": res.get("rouge1", 0.0), "rouge2": res.get("rouge2", 0.0), "rougeL": res.get("rougeL", 0.0)}

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=float(ft_cfg["lr"]),
        per_device_train_batch_size=int(ft_cfg["batch_size"]),
        per_device_eval_batch_size=int(ft_cfg["batch_size"]),
        gradient_accumulation_steps=int(ft_cfg["gradient_accumulation_steps"]),
        num_train_epochs=int(ft_cfg["num_train_epochs"]), 
        predict_with_generate=True,
        bf16=True if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else False, # Added
        max_grad_norm=1.0, 
        report_to=["none"],
        logging_steps=cfg["logging"]["log_steps"],
        hub_model_id=args.hub_repo_id if args.push_to_hub else None,
        push_to_hub=args.push_to_hub,
        load_best_model_at_end=True,
        metric_for_best_model="rougeL",
        greater_is_better=True,
    )

    # Early stopping callback
    early_stopping = EarlyStoppingCallback(
        early_stopping_patience=int(ft_cfg.get("early_stopping_patience", 3)),
        early_stopping_threshold=float(ft_cfg.get("early_stopping_threshold", 0.0))
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics_fn,
        callbacks=[early_stopping],
    )

    trainer.train()

    # Final evaluation on test with full metrics
    test_texts = dataset["test"][xsum_cfg["text_column"]]
    test_refs = dataset["test"][xsum_cfg["summary_column"]]

    preds = []
    device = model.device
    bs = int(ft_cfg["batch_size"]) if ft_cfg.get("batch_size") else 8
    print(f"Generating predictions on test set (batch size: {bs})...")
    for i in range(0, len(test_texts), bs):
        batch = test_texts[i : i + bs]
        inputs = tokenizer(
            batch,
            max_length=int(xsum_cfg["max_source_length"]),
            truncation=True,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            gen = model.generate(
                **inputs,
                num_beams=int(cfg["generation"]["num_beams"]),
                max_new_tokens=int(cfg["generation"]["max_new_tokens"]),
                length_penalty=float(cfg["generation"]["length_penalty"]),
                no_repeat_ngram_size=int(cfg["generation"]["no_repeat_ngram_size"]),
            )
        preds.extend(tokenizer.batch_decode(gen, skip_special_tokens=True))
    
    print("Generation complete. Saving predictions...")

    # --- NEW: Save predictions to JSONL and CSV ---
    num_preds = len(preds)
    # Slice texts and refs to match the number of predictions, just in case
    sliced_texts = test_texts[:num_preds]
    sliced_refs = test_refs[:num_preds]

    # Save to JSONL
    jsonl_path = os.path.join(args.output, "predictions.jsonl")
    try:
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for text, ref, pred in zip(sliced_texts, sliced_refs, preds):
                record = {
                    "source_text": text,
                    "reference_summary": ref,
                    "generated_summary": pred
                }
                f.write(json.dumps(record) + "\n")
        print(f"Successfully saved predictions to {jsonl_path}")
    except Exception as e:
        print(f"Error saving predictions to JSONL: {e}")

    # Save to CSV
    csv_path = os.path.join(args.output, "predictions.csv")
    try:
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            # Write header
            writer.writerow(["source_text", "reference_summary", "generated_summary"])
            # Write data
            for text, ref, pred in zip(sliced_texts, sliced_refs, preds):
                writer.writerow([text, ref, pred])
        print(f"Successfully saved predictions to {csv_path}")
    except Exception as e:
        print(f"Error saving predictions to CSV: {e}")
    # --- End of new code ---


    # Compute final metrics
    metrics = compute_all_metrics(preds, sliced_refs, sliced_texts, include_summac=False)
    
    # Save metrics to a text file
    with open(os.path.join(args.output, "metrics.txt"), "w") as f:
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")
    print("Final metrics:")
    print(metrics)

    # Push to hub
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