"""scout — prompt-injection filter for page text read by an AI agent.

Public API:
    from scout import filter_text, filter_snapshot, scout_score, VALID_MODES
"""
from .scout_filter import (
    filter_text,
    filter_snapshot,
    scout_score,
    VALID_MODES,
    DEFAULT_THRESHOLD,
)

__all__ = [
    "filter_text",
    "filter_snapshot",
    "scout_score",
    "VALID_MODES",
    "DEFAULT_THRESHOLD",
]
