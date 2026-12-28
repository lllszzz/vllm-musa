"""MUSA pynccl: find_nccl_library() selects MCCL."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERIES_PATCH = (
    ROOT
    / "vllm_musa/patches/series/"
    "0197-MUSA-load-MCCL-as-the-pynccl-library.patch"
)


def test_find_nccl_library_selects_mccl_on_musa() -> None:
    patch = SERIES_PATCH.read_text(encoding="utf-8")
    assert 'elif getattr(torch.version, "musa", None) is not None:' in patch
    assert '+            so_file = "libmccl.so.2"' in patch
