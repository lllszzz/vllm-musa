"""DeepSeek-V4 BF16 wo_a: dtype dispatch and torch inverse-RoPE fallback."""

from __future__ import annotations

from pathlib import Path

import torch

from vllm_musa.deepseek_v4_jit.inv_rope_bf16 import inv_rope_bf16

ROOT = Path(__file__).resolve().parents[1]
SERIES_PATCH = (
    ROOT
    / "vllm_musa/patches/series/"
    "0195-MUSA-support-BF16-DeepSeek-V4-wo_a-in-o_proj.patch"
)


def test_patch_dispatches_wo_a_on_dtype() -> None:
    patch = SERIES_PATCH.read_text(encoding="utf-8")
    assert "+    use_fp8 = wo_a.weight.dtype == torch.float8_e4m3fn" in patch
    assert "+        quantize=use_fp8," in patch
    # FP8 scale lookup and output buffer live inside the FP8 branch only.
    assert patch.index("+    if use_fp8:") < patch.index("+        weight_scale = (")
    assert patch.index("+    if use_fp8:") < patch.index("+        z = torch.empty(")
    assert "+        grouped_weight = wo_a.weight.view(n_groups, o_lora_rank, -1)" in patch
    assert "+        torch.bmm(" in patch
    assert "+    quantize: bool = True," in patch
    assert "from vllm_musa.deepseek_v4_jit.inv_rope_bf16 import inv_rope_bf16" in patch


def test_inv_rope_bf16_known_pair() -> None:
    # nope [1, 2], rope [3, 4] with cos=0, sin=1 -> [1, 2, 4, -3].
    o = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]], dtype=torch.bfloat16)
    out = inv_rope_bf16(
        o,
        torch.tensor([0]),
        torch.tensor([[0.0, 1.0]]),
        n_groups=1,
        heads_per_group=1,
        nope_dim=2,
        rope_dim=2,
    )
    assert out.dtype == torch.bfloat16
    expected = torch.tensor([1.0, 2.0, 4.0, -3.0]).view(1, 1, 4)
    assert torch.equal(out.float(), expected)


def test_bf16_o_proj_matches_float32_reference() -> None:
    torch.manual_seed(0)
    tokens, n_groups, heads_per_group = 4, 2, 3
    nope_dim, rope_dim, o_lora_rank, hidden = 6, 4, 5, 7
    num_heads = n_groups * heads_per_group
    head_dim = nope_dim + rope_dim
    group_dim = heads_per_group * head_dim

    o = torch.randn(tokens, num_heads, head_dim, dtype=torch.bfloat16)
    positions = torch.randint(0, 8, (tokens,))
    angles = torch.randn(8, rope_dim // 2)
    cache = torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)
    w_a = torch.randn(n_groups * o_lora_rank, group_dim, dtype=torch.bfloat16)
    w_b = torch.randn(hidden, n_groups * o_lora_rank, dtype=torch.bfloat16)

    # Patched o_proj BF16 branch: inv_rope_bf16 -> grouped bmm -> wo_b.
    o_in = inv_rope_bf16(
        o, positions, cache, n_groups, heads_per_group, nope_dim, rope_dim
    )
    assert o_in.shape == (tokens, n_groups, group_dim)
    assert o_in.stride() == (group_dim, tokens * group_dim, 1)
    o_grouped = o_in.transpose(0, 1)
    assert o_grouped.is_contiguous()

    z = torch.empty((n_groups, tokens, o_lora_rank), dtype=torch.bfloat16)
    torch.bmm(
        o_grouped, w_a.view(n_groups, o_lora_rank, -1).transpose(1, 2), out=z
    )
    got = torch.nn.functional.linear(z.transpose(0, 1).flatten(1), w_b)

    # Float32 reference through the same head grouping.
    ref = o.float()
    half = rope_dim // 2
    cos_sin = cache.index_select(0, positions.to(torch.long))
    cos = cos_sin[:, :half].unsqueeze(1)
    sin = cos_sin[:, half:].unsqueeze(1)
    rope = ref[..., nope_dim:].reshape(tokens, num_heads, half, 2)
    even, odd = rope[..., 0], rope[..., 1]
    new_even = even * cos + odd * sin
    new_odd = odd * cos - even * sin
    rope[..., 0] = new_even
    rope[..., 1] = new_odd
    z_ref = torch.einsum(
        "tgd,grd->tgr",
        ref.reshape(tokens, n_groups, group_dim),
        w_a.float().view(n_groups, o_lora_rank, -1),
    )
    expected = torch.nn.functional.linear(z_ref.flatten(1), w_b.float())

    assert got.shape == (tokens, hidden)
    max_err = (got.float() - expected).abs().max().item()
    scale = expected.abs().max().item()
    assert max_err <= 0.02 * max(scale, 1.0), (max_err, scale)


def test_inv_rope_bf16_empty_tokens() -> None:
    out = inv_rope_bf16(
        torch.empty(0, 4, 8, dtype=torch.bfloat16),
        torch.empty(0, dtype=torch.int64),
        torch.zeros(4, 2),
        n_groups=2,
        heads_per_group=2,
        nope_dim=6,
        rope_dim=2,
    )
    assert out.shape == (0, 2, 16)
