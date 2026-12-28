"""DeepSeek-V4 BF16 wo_a: dtype-dispatched o_proj and torch inverse-RoPE fallback."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from vllm_musa.deepseek_v4_jit.inv_rope_bf16 import inv_rope_bf16

ROOT = Path(__file__).resolve().parents[1]
SERIES_PATCH = (
    ROOT
    / "vllm_musa/patches/series/"
    "0195-MUSA-support-BF16-DeepSeek-V4-wo_a-in-o_proj.patch"
)


def test_series_patch_dispatches_wo_a_on_dtype() -> None:
    patch = SERIES_PATCH.read_text(encoding="utf-8")
    assert "+    use_fp8 = wo_a.weight.dtype == torch.float8_e4m3fn" in patch
    assert "+        quantize=use_fp8," in patch
    # The FP8 weight scale lookup moved under the FP8 branch.
    assert "+    if use_fp8:\n+        weight_scale = (" in patch
    assert "+        grouped_weight = wo_a.weight.view(n_groups, o_lora_rank, -1)" in patch
    assert "+        torch.bmm(" in patch
    # The MUSA FP8 provider stays on the FP8 branch.
    assert "+                try_musa_deepseek_v4_fp8_einsum," in patch


def test_series_patch_adds_quantize_fallback_interface() -> None:
    patch = SERIES_PATCH.read_text(encoding="utf-8")
    assert "+    quantize: bool = True," in patch
    assert "+    if not quantize:" in patch
    assert "from vllm_musa.deepseek_v4_jit.inv_rope_bf16 import inv_rope_bf16" in patch
    assert "torch.empty(0, dtype=scale_dtype, device=o.device)" in patch


def test_inv_rope_bf16_matches_hand_computed_pair() -> None:
    # nope [1, 2], rope [3, 4] with cos = 0, sin = 1:
    # even' = 3*0 + 4*1 = 4, odd' = 4*0 - 3*1 = -3.
    o = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]], dtype=torch.bfloat16)
    positions = torch.tensor([0], dtype=torch.int64)
    cos_sin_cache = torch.tensor([[0.0, 1.0]], dtype=torch.float32)

    out = inv_rope_bf16(
        o,
        positions,
        cos_sin_cache,
        n_groups=1,
        heads_per_group=1,
        nope_dim=2,
        rope_dim=2,
    )

    expected = torch.tensor([[1.0, 2.0, 4.0, -3.0]]).reshape(1, 1, 4)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out.float(), expected)


def test_inv_rope_bf16_preserves_nope_and_group_layout() -> None:
    torch.manual_seed(0)
    num_tokens, n_groups, heads_per_group = 5, 2, 3
    nope_dim, rope_dim = 8, 4
    num_heads = n_groups * heads_per_group
    head_dim = nope_dim + rope_dim

    o = torch.randn(num_tokens, num_heads, head_dim, dtype=torch.bfloat16)
    positions = torch.randint(0, 16, (num_tokens,), dtype=torch.int32)
    cos_sin_cache = torch.randn(16, rope_dim, dtype=torch.float32)

    out = inv_rope_bf16(
        o,
        positions,
        cos_sin_cache,
        n_groups=n_groups,
        heads_per_group=heads_per_group,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
    )

    assert out.shape == (num_tokens, n_groups, heads_per_group * head_dim)
    assert out.dtype == torch.bfloat16
    out_heads = out.reshape(num_tokens, num_heads, head_dim)
    assert torch.equal(out_heads[..., :nope_dim], o[..., :nope_dim])


def test_inv_rope_bf16_round_trips_through_forward_rope() -> None:
    torch.manual_seed(1)
    num_tokens, num_heads = 4, 2
    nope_dim, rope_dim = 6, 4
    half = rope_dim // 2
    head_dim = nope_dim + rope_dim

    o = torch.randn(num_tokens, num_heads, head_dim, dtype=torch.bfloat16)
    positions = torch.arange(num_tokens, dtype=torch.int64)
    angles = torch.randn(num_tokens, half, dtype=torch.float32)
    cos_sin_cache = torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)

    inv = (
        inv_rope_bf16(
            o,
            positions,
            cos_sin_cache,
            n_groups=1,
            heads_per_group=num_heads,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
        )
        .reshape(num_tokens, num_heads, head_dim)
        .float()
    )

    cos = cos_sin_cache[:, :half].unsqueeze(1)
    sin = cos_sin_cache[:, half:].unsqueeze(1)
    rope = inv[..., nope_dim:].reshape(num_tokens, num_heads, half, 2)
    even, odd = rope[..., 0], rope[..., 1]
    fwd_even = even * cos - odd * sin
    fwd_odd = even * sin + odd * cos
    recovered = torch.cat(
        (
            inv[..., :nope_dim],
            torch.stack((fwd_even, fwd_odd), dim=-1).flatten(-2),
        ),
        dim=-1,
    )

    assert torch.allclose(recovered, o.float(), atol=0.05, rtol=0.0)


def test_inv_rope_bf16_rejects_mismatched_shapes() -> None:
    o = torch.zeros(1, 2, 6, dtype=torch.bfloat16)
    positions = torch.zeros(1, dtype=torch.int64)
    cos_sin_cache = torch.zeros(1, 2, dtype=torch.float32)

    with pytest.raises(ValueError, match="num_heads"):
        inv_rope_bf16(
            o,
            positions,
            cos_sin_cache,
            n_groups=2,
            heads_per_group=2,
            nope_dim=4,
            rope_dim=2,
        )
    with pytest.raises(ValueError, match="head_dim"):
        inv_rope_bf16(
            o,
            positions,
            cos_sin_cache,
            n_groups=1,
            heads_per_group=2,
            nope_dim=4,
            rope_dim=4,
        )


def test_bf16_grouped_bmm_matches_einsum_layout() -> None:
    torch.manual_seed(2)
    tokens, groups, in_dim, rank = 3, 2, 6, 4
    o = torch.randn(tokens, groups, in_dim, dtype=torch.bfloat16)
    weight = torch.randn(groups, rank, in_dim, dtype=torch.bfloat16)

    z_grouped = torch.empty((groups, tokens, rank), dtype=torch.bfloat16)
    torch.bmm(o.transpose(0, 1), weight.transpose(1, 2), out=z_grouped)

    expected = torch.einsum("tgd,grd->tgr", o.float(), weight.float())
    assert torch.allclose(
        z_grouped.transpose(0, 1).float(), expected, atol=0.1, rtol=0.0
    )
