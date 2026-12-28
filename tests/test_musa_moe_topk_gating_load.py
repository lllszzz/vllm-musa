"""MUSA: element-wise MoE top-k gating row loads for 320/384/448 experts."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERIES_PATCH = (
    ROOT
    / "vllm_musa/patches/series/"
    "0200-MUSA-load-the-MoE-top-k-gating-rows-element-by-eleme.patch"
)


def test_gating_row_load_is_elementwise_on_musa() -> None:
    patch = SERIES_PATCH.read_text(encoding="utf-8")
    assert "+#ifdef USE_MUSA" in patch
    assert "mcc miscompiles the vectorized row loads below for 320/384/448" in patch
    assert "toFloat(thread_read_ptr[" in patch
    assert "+#endif" in patch
    assert "topk_softmax_kernels.cu" in patch
    assert "topk_softplus_sqrt_kernels.cu" in patch
