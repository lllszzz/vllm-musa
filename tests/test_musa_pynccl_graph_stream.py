"""MUSA pynccl: stream tracking and MCCL group avoidance for DP-EP graphs."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERIES = ROOT / "vllm_musa/patches/series"


def test_current_stream_tracks_torch_musa_set_stream() -> None:
    patch = (SERIES / "0198-MUSA-track-torch_musa-streams-in-current_stream.patch").read_text(
        encoding="utf-8"
    )
    assert "def _track_musa_set_stream()" in patch
    assert 'if current_platform.device_type == "musa":' in patch
    assert "_track_musa_set_stream()" in patch


def test_dp_ep_all2all_avoids_mccl_groups() -> None:
    patch = (
        SERIES / "0199-MUSA-avoid-MCCL-groups-in-DP-EP-all2all-collectives.patch"
    ).read_text(encoding="utf-8")
    assert 'grouped = current_platform.device_type != "musa"' in patch
    assert "self._all_gatherv_padded(output_tensor, input_tensor, sizes, stream)" in patch
    assert "self._reduce_scatterv_padded(" in patch
