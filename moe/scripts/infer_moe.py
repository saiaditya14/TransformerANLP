import os
import sys
import argparse

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import torch
from transformers import AutoTokenizer

from src.utils.config import load_config, load_env
from src.data.xsum import load_xsum
from src.models.transformer_moe import SimpleTransformerWithMoE
from src.metrics.compute import compute_all_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--env", default=None)
    parser.add_argument("--output", default="runs/moe_eval")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    load_env(args.env)
    cfg = load_config(args.config)
    moe_cfg = cfg["moe"].copy()
    xsum_cfg = cfg["xsum"].copy()

    tokenizer = AutoTokenizer.from_pretrained("google-t5/t5-base")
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

    dataset, text_col, summary_col = load_xsum(xsum_cfg["dataset_name"], xsum_cfg["text_column"], xsum_cfg["summary_column"])
    test_texts = dataset["test"][text_col][:200]
    test_refs = dataset["test"][summary_col][:200]

    preds = []
    for t in test_texts:
        src = tokenizer(t, return_tensors="pt", truncation=True, padding=True, max_length=xsum_cfg["max_source_length"]).to(device)
        dec = torch.full((1, 1), tokenizer.pad_token_id, dtype=torch.long, device=device)
        for _ in range(int(cfg["generation"]["max_new_tokens"])):
            logits, _ = model(src["input_ids"], dec)
            next_id = logits[:, -1, :].argmax(-1, keepdim=True)
            dec = torch.cat([dec, next_id], dim=1)
        text = tokenizer.decode(dec[0], skip_special_tokens=True)
        preds.append(text)

    metrics = compute_all_metrics(preds, test_refs, test_texts, include_summac=False)
    with open(os.path.join(args.output, "metrics.txt"), "w") as f:
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")
    print(metrics)


if __name__ == "__main__":
    main()

