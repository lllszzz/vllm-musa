# SPDX-License-Identifier: Apache-2.0
"""Torch inverse-RoPE fallback for DeepSeek-V4 BF16 ``wo_a`` inputs.

A BF16 ``wo_a`` needs no FP8 quantization, so o_proj only applies inverse RoPE
and regroups the attention output for a grouped BF16 bmm.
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
    """Inverse-RoPE ``o`` [T, H, D] and return [T, G, heads_per_group * D].

    The result uses the FP8 kernels' [T, G, D] strides (D, T*D, 1), so
    ``transpose(0, 1)`` is a contiguous [G, T, D] bmm operand.
    """
    num_tokens, num_heads, head_dim = o.shape
    assert num_heads == n_groups * heads_per_group
    assert head_dim == nope_dim + rope_dim and rope_dim % 2 == 0
    assert cos_sin_cache.shape[-1] == rope_dim
    assert cos_sin_cache.dtype == torch.float32

    half = rope_dim // 2
    cos_sin = cos_sin_cache.index_select(0, positions.to(torch.long))
    cos = cos_sin[:, :half].unsqueeze(1)
    sin = cos_sin[:, half:].unsqueeze(1)

    o_float = o.float()
    rope = o_float[..., nope_dim:].reshape(num_tokens, num_heads, half, 2)
    even, odd = rope[..., 0], rope[..., 1]
    # Kernel convention: even' = even * cos + odd * sin; odd' = odd * cos - even * sin.
    rotated = torch.stack((even * cos + odd * sin, odd * cos - even * sin), dim=-1)
    out = torch.cat((o_float[..., :nope_dim], rotated.flatten(-2)), dim=-1).to(o.dtype)
    grouped = out.reshape(num_tokens, n_groups, heads_per_group * head_dim)
    return grouped.transpose(0, 1).contiguous().transpose(0, 1)
