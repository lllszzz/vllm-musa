"""DP-EP hash MoE: input_ids must be gathered with the router logits."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERIES_PATCH = (
    ROOT
    / "vllm_musa/patches/series/"
    "0196-MUSA-gather-input_ids-for-hash-MoE-in-DP-EP-dispatch.patch"
)


def test_dp_ep_dispatch_gathers_input_ids_with_router_logits() -> None:
    patch = SERIES_PATCH.read_text(encoding="utf-8")
    assert "extra_tensors = [input_ids] if input_ids is not None else None" in patch
    assert "extra_tensors=extra_tensors," in patch
    assert "hidden_states, router_logits, extra = result" in patch
    assert "input_ids = extra[0]" in patch
    assert "hidden_states, router_logits, input_ids = self._maybe_dispatch(" in patch


def test_all2all_dispatch_router_logits_supports_extra_tensors() -> None:
    # The fix relies on AgRs dispatch_router_logits returning gathered extras.
    all2all = (ROOT / "third_party/vllm/vllm/distributed/device_communicators/all2all.py")
    if not all2all.exists():
        return
    text = all2all.read_text(encoding="utf-8")
    assert "extra_tensors" in text
