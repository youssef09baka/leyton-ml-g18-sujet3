"""Détection et persistance des différences entre versions documentaires."""

from src.diff.diff_engine import (
    compute_diff,
    detect_and_store_diffs,
    is_cosmetic_change,
    normalize_text,
)

__all__ = [
    "compute_diff",
    "detect_and_store_diffs",
    "is_cosmetic_change",
    "normalize_text",
]
