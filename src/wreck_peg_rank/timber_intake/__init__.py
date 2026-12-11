"""Shipwreck waterlogged timber intake, window clipping, and micro-batch slicing."""

from .contracts import BatchPartition, DesaltWindow, IntakeSummary, MaskedTimberRecord, TimberPlanRecord
from .service import (
    build_canonical_key,
    clip_and_mask_batch,
    default_desalt_window,
    parse_timber_records,
    slice_micro_batches,
)

__all__ = [
    "BatchPartition", "DesaltWindow", "IntakeSummary", "MaskedTimberRecord", "TimberPlanRecord",
    "build_canonical_key", "clip_and_mask_batch", "default_desalt_window", "parse_timber_records", "slice_micro_batches",
]
