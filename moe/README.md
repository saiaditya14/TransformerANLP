# Sparse Mixture-of-Experts (MoE) from scratch, XSum summarization

Companion to the encoder-decoder Transformer in the repository root. This folder holds the MoE work:

- `src/moe/gating.py`: top-k router (linear gate, softmax over the selected top-k logits), a hash router baseline, and a load-balancing auxiliary loss.
- `src/moe/experts.py`: feed-forward experts, with an optional LoRA variant.
- `src/moe/layer.py`: `SparseMoE`, which routes tokens to experts and combines their weighted outputs.
- `src/models/transformer_moe.py`: encoder-decoder Transformer whose decoder blocks use the MoE layer.
- `scripts/train_moe.py`, `scripts/infer_moe.py`: train and evaluate on XSum.
- `scripts/baseline_bart.py`: `facebook/bart-large-xsum` baseline for comparison.
- `scripts/finetune_t5.py`, `scripts/finetune_qwen.py`: fine-tuning baselines.
- `config/config.yaml`: model and experiment settings (8 experts, top-k = 2).

## Run
```bash
cd moe
cp config/env.example .env   # add your own Hugging Face token if needed
python scripts/train_moe.py --router topk --epochs 1
python scripts/infer_moe.py
python scripts/baseline_bart.py
```
