"""Continuous DiT for SVG path diffusion.

Input: [B, L, 6] = [cmd_onehot(4), x_norm, y_norm] in [-1, 1]
Output: [B, L, 6] predicted noise (same space)

- Learned absolute positional embeddings (no causal masking).
- AdaLN-Zero conditioning on diffusion timestep.
- Attention via torch.nn.functional.scaled_dot_product_attention with an
  optional key padding mask so padded positions are ignored.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from svg_diffusion.tokenizer import MAX_SEQ_LEN, TOKEN_DIM


def get_timestep_embedding(timesteps: Tensor, embedding_dim: int) -> Tensor:
    half_dim = embedding_dim // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=timesteps.device) * -emb)
    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if embedding_dim % 2 == 1:
        emb = F.pad(emb, (0, 1, 0, 0))
    return emb


def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class SelfAttention(nn.Module):
    """Multi-head self-attention with optional key padding mask."""

    def __init__(self, dim: int, n_heads: int) -> None:
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor, key_padding_mask: Tensor | None = None) -> Tensor:
        """x: [B, L, D]. key_padding_mask: [B, L] bool, True = valid (attend)."""
        B, L, D = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # each: [B, H, L, Dh]

        attn_mask = None
        if key_padding_mask is not None:
            # SDPA boolean mask: True = participate in attention.
            # Broadcast key mask to [B, 1, 1, L] (queries can all attend).
            attn_mask = key_padding_mask[:, None, None, :].expand(B, self.n_heads, L, L)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(B, L, D)
        return self.proj(out)


class DiTBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = SelfAttention(dim, n_heads)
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

    def forward(self, x: Tensor, c: Tensor, key_padding_mask: Tensor | None = None) -> Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )
        x_mod = modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out = self.attn(x_mod, key_padding_mask=key_padding_mask)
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
        self.input_dim = TOKEN_DIM  # 6

        self.input_proj = nn.Linear(self.input_dim, dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, seq_len, dim))

        self.t_embedder = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

        self.blocks = nn.ModuleList(
            [DiTBlock(dim, n_heads, mlp_ratio) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.output_proj = nn.Linear(dim, self.input_dim)

        nn.init.normal_(self.pos_embed, std=0.02)
        nn.init.xavier_uniform_(self.input_proj.weight)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

        for block in self.blocks:
            nn.init.zeros_(block.adaLN_modulation[-1].bias)

    def forward(self, x: Tensor, t: Tensor, key_padding_mask: Tensor | None = None) -> Tensor:
        """
        Args:
            x: [B, L, 6] noisy input.
            t: [B] timestep indices.
            key_padding_mask: [B, L] bool, True = valid token.
        Returns:
            [B, L, 6] predicted noise.
        """
        _, L, _ = x.shape
        c = self.t_embedder(get_timestep_embedding(t, self.dim))

        x = self.input_proj(x) + self.pos_embed[:, :L, :]
        for block in self.blocks:
            x = block(x, c, key_padding_mask=key_padding_mask)
        x = self.final_norm(x)
        return self.output_proj(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class EMA:
    """Exponential moving average of model weights for sampling.

    Standard diffusion practice — sampling from EMA weights gives noticeably
    cleaner results than from the live model.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow: dict[str, Tensor] = {
            k: v.detach().clone()
            for k, v in model.state_dict().items()
            if v.dtype.is_floating_point
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    def state_dict(self) -> dict[str, Tensor]:
        return self.shadow

    def load_state_dict(self, state: dict[str, Tensor]) -> None:
        for k, v in state.items():
            if k in self.shadow:
                self.shadow[k].copy_(v)
