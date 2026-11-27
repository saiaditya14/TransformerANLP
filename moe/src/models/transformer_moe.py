from typing import Tuple

import torch
import torch.nn as nn

from src.moe.layer import SparseMoE


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float, moe: SparseMoE | None):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.mlp = moe if moe is not None else nn.Sequential(
            nn.Linear(d_model, dim_feedforward), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim_feedforward, d_model)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, enc_out: torch.Tensor, attn_mask=None) -> Tuple[torch.Tensor, dict]:
        logs = {}
        h, _ = self.self_attn(x, x, x, attn_mask=attn_mask)
        x = self.norm1(x + self.drop(h))
        h, _ = self.cross_attn(x, enc_out, enc_out)
        x = self.norm2(x + self.drop(h))
        if isinstance(self.mlp, SparseMoE):
            h, assign, gates = self.mlp(x)
            logs["assignment"] = assign
            logs["gates"] = gates
        else:
            h = self.mlp(x)
        x = self.norm3(x + self.drop(h))
        return x, logs


class SimpleTransformerWithMoE(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        nhead: int,
        num_encoder_layers: int,
        num_decoder_layers: int,
        dim_feedforward: int,
        dropout: float,
        moe_cfg: dict,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(2048, d_model)
        self.enc_layers = nn.ModuleList(
            [
                TransformerBlock(d_model, nhead, dim_feedforward, dropout, moe=None)
                for _ in range(num_encoder_layers)
            ]
        )
        moe = SparseMoE(
            d_model=d_model,
            dim_feedforward=dim_feedforward,
            num_experts=int(moe_cfg["num_experts"]),
            k=int(moe_cfg["k"]),
            router=str(moe_cfg["router"]),
            dropout=dropout,
            use_lora_experts=bool(moe_cfg.get("use_lora_experts", False)),
            lora_r=int(moe_cfg.get("lora", {}).get("r", 16)),
            lora_alpha=int(moe_cfg.get("lora", {}).get("alpha", 32)),
            lora_dropout=float(moe_cfg.get("lora", {}).get("dropout", 0.05)),
        )
        self.dec_layers = nn.ModuleList(
            [TransformerBlock(d_model, nhead, dim_feedforward, dropout, moe=moe) for _ in range(num_decoder_layers)]
        )
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, src_ids: torch.Tensor, tgt_ids: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        device = src_ids.device
        # Embeddings
        src_pos = torch.arange(0, src_ids.size(1), device=device).unsqueeze(0)
        tgt_pos = torch.arange(0, tgt_ids.size(1), device=device).unsqueeze(0)
        src = self.embed(src_ids) + self.pos_embed(src_pos)
        tgt = self.embed(tgt_ids) + self.pos_embed(tgt_pos)

        # Encoder
        for layer in self.enc_layers:
            src, _ = layer(src, src)
        # Decoder
        logs_all = {"assignments": []}
        for layer in self.dec_layers:
            tgt, logs = layer(tgt, src)
            if "assignment" in logs:
                logs_all["assignments"].append(logs["assignment"])  # list of (tokens,k)

        logits = self.lm_head(tgt)
        return logits, logs_all

