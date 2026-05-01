"""Continuous DiT for SVG path diffusion.

Input: [B, L, 6] = [cmd_onehot(4), x_norm, y_norm]
Output: [B, L, 6] predicted noise (same space)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor

from svg_diffusion.tokenizer import MAX_SEQ_LEN, NUM_COMMANDS, COORD_DIM


def get_timestep_embedding(timesteps: Tensor, embedding_dim: int) -> Tensor:
    half_dim = embedding_dim // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=timesteps.device) * -emb)
    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if embedding_dim % 2 == 1:
        emb = torch.nn.functional.pad(emb, (0, 1, 0, 0))
    return emb


def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden, dim),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim, bias=True),
        )
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self.adaLN_modulation(c).chunk(6, dim=-1)
        x_norm = self.norm1(x)
        x_mod = modulate(x_norm, shift_msa, scale_msa)
        attn_out, _ = self.attn(x_mod, x_mod, x_mod, need_weights=False)
        x = x + gate_msa.unsqueeze(1) * attn_out
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class DiTContinuous(nn.Module):
    def __init__(
        self,
        seq_len: int = MAX_SEQ_LEN,
        dim: int = 256,
        n_layers: int = 8,
        n_heads: int = 8,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.dim = dim
        self.input_dim = NUM_COMMANDS + COORD_DIM  # 6

        # Project raw [cmd_onehot(4) + x + y] into model dim
        self.input_proj = nn.Linear(self.input_dim, dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, seq_len, dim))

        self.t_embedder = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

        self.blocks = nn.ModuleList([
            DiTBlock(dim, n_heads, mlp_ratio) for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.output_proj = nn.Linear(dim, self.input_dim)

        nn.init.normal_(self.pos_embed, std=0.02)
        nn.init.xavier_uniform_(self.input_proj.weight)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

        for block in self.blocks:
            nn.init.zeros_(block.adaLN_modulation[-1].bias)

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        """
        Args:
            x: [B, L, 6] noisy input (noised commands + coords)
            t: [B] timestep indices
        Returns:
            [B, L, 6] predicted noise
        """
        B, L, _ = x.shape
        t_emb = get_timestep_embedding(t, self.dim)
        c = self.t_embedder(t_emb)

        x = self.input_proj(x) + self.pos_embed[:, :L, :]

        for block in self.blocks:
            x = block(x, c)

        x = self.final_norm(x)
        return self.output_proj(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
