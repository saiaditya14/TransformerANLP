import os
import sys
import argparse

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.utils.config import load_config, load_env
from src.data.xsum import load_xsum
from src.models.transformer_moe import SimpleTransformerWithMoE
from src.moe.layer import SparseMoE
from src.metrics.compute import compute_all_metrics


def collate_batch(batch, tokenizer, max_source_len: int, max_target_len: int):
    docs = [b["document"] for b in batch]
    sums = [b["summary"] for b in batch]
    src = tokenizer(docs, truncation=True, padding=True, max_length=max_source_len, return_tensors="pt")
    tgt = tokenizer(sums, truncation=True, padding=True, max_length=max_target_len, return_tensors="pt")
    return src["input_ids"], tgt["input_ids"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--env", default=None)
    parser.add_argument("--output", default="runs/moe_topk")
    parser.add_argument("--router", choices=["topk", "hash"], default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--push_to_hub", action="store_true")
    parser.add_argument("--hub_repo_id", type=str, default=None, help="HF Hub repo ID (e.g., 'username/moe-topk-xsum')")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    load_env(args.env)
    cfg = load_config(args.config)
    moe_cfg = cfg["moe"].copy()
    if args.router is not None:
        moe_cfg["router"] = args.router

    xsum_cfg = cfg["xsum"].copy()
    tokenizer = AutoTokenizer.from_pretrained("google-t5/t5-base")

    dataset, text_col, summary_col = load_xsum(xsum_cfg["dataset_name"], xsum_cfg["text_column"], xsum_cfg["summary_column"])
    train_dl = DataLoader(
        dataset["train"],
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_batch(b, tokenizer, xsum_cfg["max_source_length"], xsum_cfg["max_target_length"]),
    )
    val_dl = DataLoader(
        dataset["validation"],
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_batch(b, tokenizer, xsum_cfg["max_source_length"], xsum_cfg["max_target_length"]),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleTransformerWithMoE(
        vocab_size=int(cfg["moe"]["vocab_size"]),
        d_model=int(moe_cfg["d_model"]),
        nhead=int(moe_cfg["nhead"]),
        num_encoder_layers=int(moe_cfg["num_encoder_layers"]),
        num_decoder_layers=int(moe_cfg["num_decoder_layers"]),
        dim_feedforward=int(moe_cfg["dim_feedforward"]),
        dropout=float(moe_cfg["dropout"]),
        moe_cfg=moe_cfg,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    loss_fn = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)

    epochs = args.epochs or 1
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for src_ids, tgt_ids in train_dl:
            src_ids = src_ids.to(device)
            tgt_ids = tgt_ids.to(device)
            # teacher forcing: input is shifted right, targets are shifted left
            tgt_in = tgt_ids[:, :-1]
            tgt_out = tgt_ids[:, 1:]
            logits, logs = model(src_ids, tgt_in)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
            # add load balancer loss
            if logs.get("assignments"):
                assign = torch.cat(logs["assignments"], dim=0)
                lb_loss = SparseMoE.aux_load_balancer_loss(assign, int(moe_cfg["num_experts"]))
                loss = loss + float(moe_cfg["load_balancer_weight"]) * lb_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"Epoch {epoch+1} train loss: {total/ max(1, len(train_dl)):.4f}")

        # quick val generation for a few samples
        model.eval()
        with torch.no_grad():
            samples = [dataset["validation"][i] for i in range(8)]
            texts = [s[text_col] for s in samples]
            refs = [s[summary_col] for s in samples]
            preds = []
            for t in texts:
                src = tokenizer(t, return_tensors="pt", truncation=True, padding=True, max_length=xsum_cfg["max_source_length"]).to(device)
                # greedy decode for simplicity
                dec = torch.full((1, 1), tokenizer.pad_token_id, dtype=torch.long, device=device)
                for _ in range(int(cfg["generation"]["max_new_tokens"])):
                    logits, _ = model(src["input_ids"], dec)
                    next_id = logits[:, -1, :].argmax(-1, keepdim=True)
                    dec = torch.cat([dec, next_id], dim=1)
                text = tokenizer.decode(dec[0], skip_special_tokens=True)
                preds.append(text)
            metrics = compute_all_metrics(preds, refs, texts, include_summac=False)
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()})

    # Save model
    model_path = os.path.join(args.output, "checkpoint")
    os.makedirs(model_path, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(model_path, "pytorch_model.bin"))
    torch.save(moe_cfg, os.path.join(model_path, "moe_config.pt"))
    print(f"Model saved to {model_path}")

    # Push to hub if requested
    if args.push_to_hub and args.hub_repo_id:
        try:
            from huggingface_hub import HfApi, create_repo
            import json

            api = HfApi()
            try:
                create_repo(args.hub_repo_id, repo_type="model", exist_ok=True)
            except Exception:
                pass  # Repo might already exist

            # Create model card
            model_card = f"""---
license: mit
tags:
- text-generation
- summarization
- xsum
- mixture-of-experts
---

# MoE Model for XSum Summarization

This model uses a Sparse Mixture-of-Experts (MoE) architecture trained from scratch on the XSum dataset.

## Architecture
- Router: {moe_cfg['router']}
- Number of Experts: {moe_cfg['num_experts']}
- Top-k: {moe_cfg['k']}
- LoRA Experts: {moe_cfg.get('use_lora_experts', False)}

## Usage
```python
# Load model (requires custom model code)
import torch
from src.models.transformer_moe import SimpleTransformerWithMoE

model = SimpleTransformerWithMoE(...)
model.load_state_dict(torch.load("pytorch_model.bin"))
```
"""
            with open(os.path.join(model_path, "README.md"), "w") as f:
                f.write(model_card)

            # Upload files
            api.upload_folder(
                folder_path=model_path,
                repo_id=args.hub_repo_id,
                repo_type="model",
                commit_message=f"Trained MoE model with {moe_cfg['router']} routing on XSum",
            )
            print(f"Successfully pushed to https://huggingface.co/{args.hub_repo_id}")
        except Exception as e:
            print(f"Failed to push to hub: {e}")
            print("Make sure HUGGINGFACE_HUB_TOKEN is set and you have write access to the repo")


if __name__ == "__main__":
    main()

