# SPDX-License-Identifier: Apache-2.0
"""Torch inverse-RoPE fallback for DeepSeek-V4 BF16 ``wo_a`` inputs.

The FP8 o_proj path fuses inverse RoPE with block FP8 quantization in a native
MUSA kernel. When ``wo_a`` is an unquantized BF16 weight there is no FP8
contraction to feed, so the attention output only needs the inverse RoPE in its
original dtype. Keep that math in torch (no extra native op) until a native
BF16 kernel is justified.
"""

from __future__ import annotations

import torch


def inv_rope_bf16(
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    n_groups: int,
    heads_per_group: int,
    nope_dim: int = 448,
    rope_dim: int = 64,
) -> torch.Tensor:
    """Inverse-RoPE ``o`` and regroup it as ``[T, G, heads_per_group * head_dim]``.

    Args:
        o: Attention output ``[num_tokens, num_heads, head_dim]``.
        positions: Token positions ``[num_tokens]`` int32/int64.
        cos_sin_cache: Precomputed ``[max_pos, rope_dim]`` float32 with cos||sin.
        n_groups: Number of ``wo_a`` output groups.
        heads_per_group: Heads per group (``num_heads == n_groups * heads_per_group``).
        nope_dim: Non-RoPE dimensions per head (default 448).
        rope_dim: RoPE dimensions per head (default 64).

    Returns:
        ``[num_tokens, n_groups, heads_per_group * head_dim]`` in ``o.dtype``.
    """
    num_tokens, num_heads, head_dim = o.shape
    if num_heads != n_groups * heads_per_group:
        raise ValueError(
            f"num_heads={num_heads} does not match "
            f"n_groups={n_groups} * heads_per_group={heads_per_group}"
        )
    if head_dim != nope_dim + rope_dim:
        raise ValueError(
            f"head_dim={head_dim} != nope_dim={nope_dim} + rope_dim={rope_dim}"
        )
    if rope_dim % 2 != 0:
        raise ValueError(f"rope_dim must be even, got {rope_dim}")
    if cos_sin_cache.shape[-1] != rope_dim:
        raise ValueError(
            f"cos_sin_cache width {cos_sin_cache.shape[-1]} != rope_dim={rope_dim}"
        )
    if cos_sin_cache.dtype != torch.float32:
        raise ValueError(f"cos_sin_cache must be float32, got {cos_sin_cache.dtype}")

    half_rope = rope_dim // 2
    cos_sin = cos_sin_cache.index_select(0, positions.to(torch.long))
    cos = cos_sin[:, :half_rope].unsqueeze(1)
    sin = cos_sin[:, half_rope:].unsqueeze(1)

    o_float = o.float()
    nope = o_float[..., :nope_dim]
    rope = o_float[..., nope_dim:].reshape(num_tokens, num_heads, half_rope, 2)
    even = rope[..., 0]
    odd = rope[..., 1]
    # Matches the upstream Triton kernel and the MUSA native op:
    # even' = even * cos + odd * sin, odd' = odd * cos - even * sin.
    rot_even = even * cos + odd * sin
    rot_odd = odd * cos - even * sin
    rotated = torch.stack((rot_even, rot_odd), dim=-1).flatten(-2)
    out = torch.cat((nope, rotated), dim=-1).to(o.dtype)
    return out.reshape(num_tokens, n_groups, heads_per_group * head_dim)
