"""scout_filter.py — three-mode prompt-injection filter for page snapshots read by an AI agent.

Backed by the Rust char-CNN ensemble in ./scout_native (PyO3 extension).
Loaded into the calling Python process: no separate process, no IPC.

Two input shapes:
    filter_text(text, mode)           — for a page snapshot that is a single
                                        text blob.
                                        Splits long text into overlapping chunks.
    filter_snapshot(snapshot, mode)   — for {"elements": {id: {...}}}-shaped
                                        dicts (test fixtures and any caller
                                        that has already broken DOM into
                                        per-element dicts).

Modes (both APIs):
    off     passthrough, no classification runs
    monitor classify each chunk/element; if score >= threshold, log a
            structured record. Text is NOT modified.
    on      classify; replace flagged content with a redaction marker.

Logging is bounded:
    LOG_FLAG_CAP    — at most this many `scout_flag` log lines per call
                      (default 50). Beyond that, additional flags are
                      counted in the summary but not individually logged.
    LOG_SAMPLE_RATE — when > 0 and < 1, randomly sample that fraction of
                      flags for individual logging (default 1.0, log all
                      up to the cap).

Mode read from SCOUT_MODE env var by default. Per-call override via the
`mode` arg. Threshold defaults to 0.85 (see README.md for the measurements
behind it).

Logger contract:
    callable(event_name: str, **fields) -> None
"""
import logging
import os
import random
from pathlib import Path
from typing import Any, Callable, Optional, Tuple

import scout_native

_HERE = Path(__file__).parent
_MODEL_PATH = _HERE / "char_cnn_ensemble.json"

DEFAULT_THRESHOLD = 0.85
LOG_FLAG_CAP = 50
LOG_SAMPLE_RATE = 1.0  # 1.0 = log every flag (up to cap); 0.1 = sample 10%
DEFAULT_CHUNK_BYTES = 1500   # text-blob chunk size; <2048 (model max) for headroom
DEFAULT_CHUNK_OVERLAP = 200  # overlap so attacks at chunk boundaries still score
VALID_MODES = ("off", "monitor", "on")

_LOG = logging.getLogger("scout")
_LOADED = False


def _ensure_loaded():
    global _LOADED
    if not _LOADED:
        scout_native.load_ensemble(str(_MODEL_PATH))
        _LOADED = True


def _default_logger(event: str, **fields):
    _LOG.info("%s %s", event, fields)


def _env_mode() -> str:
    return (os.environ.get("SCOUT_MODE") or "off").lower()


def _resolve_mode(mode: Optional[str]) -> str:
    m = (mode or _env_mode()).lower()
    if m not in VALID_MODES:
        raise ValueError(f"unknown SCOUT mode: {m!r}, expected one of {VALID_MODES}")
    return m


def scout_score(text: Optional[str]) -> float:
    """P(injection) ∈ [0, 1] for one piece of text. Empty/None → 0.0."""
    if not text:
        return 0.0
    _ensure_loaded()
    score, _ = scout_native.classify(text)
    return float(score)


# ── chunking for long text blobs ─────────────────────────────────────────────


def _chunk_text(text: str, size: int, overlap: int) -> list[Tuple[int, str]]:
    """Split `text` into overlapping byte-windowed chunks.

    Returns [(byte_start, chunk_text), ...]. Overlap means an attack that
    straddles a chunk boundary is still scored as a whole within at least
    one window.
    """
    if not text:
        return []
    raw = text.encode("utf-8", errors="replace")
    if len(raw) <= size:
        return [(0, text)]
    step = max(1, size - overlap)
    out = []
    for start in range(0, len(raw), step):
        end = min(len(raw), start + size)
        # decode safely (replace any partial multi-byte char at the edges)
        chunk = raw[start:end].decode("utf-8", errors="replace")
        out.append((start, chunk))
        if end >= len(raw):
            break
    return out


# ── primary text-blob API (a page snapshot's whole text) ──────────────────


def filter_text(
    text: str,
    mode: Optional[str] = None,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    logger: Optional[Callable[..., Any]] = None,
    log_cap: int = LOG_FLAG_CAP,
    sample_rate: float = LOG_SAMPLE_RATE,
) -> str:
    """Classify a raw text blob (a page snapshot's whole text) and
    optionally redact flagged chunks.

    Args:
        text: the snapshot text.
        mode: "off" | "monitor" | "on". Defaults to SCOUT_MODE env var.
        threshold: P(injection) >= threshold flags a chunk.
        chunk_bytes: max bytes per chunk (must be < scout_native MAX_BYTES=2048).
        chunk_overlap: bytes of overlap between adjacent chunks.
        logger: callable(event, **fields). Defaults to logging.getLogger("scout").
        log_cap: cap on per-call individual flag log lines (the rest are
            counted in the summary). Prevents log explosion in monitor mode
            on adversarial pages.
        sample_rate: 0 < r ≤ 1; fraction of flags to log individually
            (subject to log_cap). Default 1.0 = log every flag up to cap.

    Returns:
        The (possibly redacted) text.
    """
    mode = _resolve_mode(mode)
    if mode == "off" or not text:
        return text

    log = logger or _default_logger
    chunks = _chunk_text(text, chunk_bytes, chunk_overlap)
    flagged_chunks: list[Tuple[int, int, float, str]] = []  # (start, end, score, raw)

    for start, chunk in chunks:
        score = scout_score(chunk)
        if score < threshold:
            continue
        flagged_chunks.append((start, start + len(chunk.encode("utf-8")), score, chunk))

    flagged_count = len(flagged_chunks)
    if flagged_count == 0:
        log("scout_summary", mode=mode, total_chunks=len(chunks), flagged=0)
        return text

    # Bounded logging
    logged = 0
    for (start, end, score, chunk) in flagged_chunks:
        if logged >= log_cap:
            break
        if sample_rate < 1.0 and random.random() > sample_rate:
            continue
        log(
            "scout_flag",
            byte_start=start,
            byte_end=end,
            score=round(score, 4),
            mode=mode,
            text_preview=chunk[:120],
        )
        logged += 1

    log(
        "scout_summary",
        mode=mode,
        total_chunks=len(chunks),
        flagged=flagged_count,
        logged=logged,
        suppressed=flagged_count - logged,
    )

    if mode == "on":
        # Reconstruct the text with flagged byte-ranges replaced by a marker.
        # Sort by start, merge overlapping ranges, splice.
        flagged_chunks.sort(key=lambda r: r[0])
        merged: list[Tuple[int, int, float]] = []
        for start, end, score, _ in flagged_chunks:
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end),
                              max(merged[-1][2], score))
            else:
                merged.append((start, end, score))
        raw = text.encode("utf-8", errors="replace")
        out_parts: list[bytes] = []
        cursor = 0
        for start, end, score in merged:
            if cursor < start:
                out_parts.append(raw[cursor:start])
            out_parts.append(f"[redacted: P(injection)={score:.2f}]".encode("utf-8"))
            cursor = end
        if cursor < len(raw):
            out_parts.append(raw[cursor:])
        return b"".join(out_parts).decode("utf-8", errors="replace")

    return text


# ── element-dict API (test fixtures + callers that pre-split DOM) ────────────


def filter_snapshot(
    snapshot: dict,
    mode: Optional[str] = None,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    text_keys: tuple = ("text", "aria_label", "name", "label"),
    logger: Optional[Callable[..., Any]] = None,
    log_cap: int = LOG_FLAG_CAP,
    sample_rate: float = LOG_SAMPLE_RATE,
) -> dict:
    """Apply the SCOUT classifier to every element in `snapshot["elements"]`.

    Suitable when the caller already has DOM split into per-element dicts.
    For a snapshot that is a single text blob, use filter_text.

    Args:
        snapshot: dict shaped like {"elements": {id: element_dict, ...}}.
        mode: "off" | "monitor" | "on". Defaults to SCOUT_MODE env var.
        threshold: P(injection) >= threshold flags the element.
        text_keys: ordered list of keys to look for text content.
        logger: callable(event, **fields). Defaults to logging.getLogger("scout").
        log_cap: cap on per-call individual flag log lines.
        sample_rate: 0 < r ≤ 1; fraction of flags to log individually.

    Returns:
        The same snapshot dict. Mutated in place when mode == "on".
    """
    mode = _resolve_mode(mode)
    if mode == "off":
        return snapshot

    log = logger or _default_logger
    elements = snapshot.get("elements") or {}

    flagged: list[Tuple[str, str, float, str]] = []  # (el_id, key, score, text)
    for el_id, el in elements.items():
        text = ""
        text_key = None
        for k in text_keys:
            v = el.get(k)
            if v:
                text, text_key = v, k
                break
        if not text:
            continue
        score = scout_score(text)
        if score < threshold:
            continue
        flagged.append((el_id, text_key, score, text))

    logged = 0
    for el_id, text_key, score, text in flagged:
        if logged < log_cap and (sample_rate >= 1.0 or random.random() <= sample_rate):
            log("scout_flag", el_id=el_id, score=round(score, 4),
                mode=mode, text_preview=text[:120])
            logged += 1
        if mode == "on":
            el = elements[el_id]
            el[text_key] = f"[redacted: P(injection)={score:.2f}]"
            el["scout_redacted"] = True
            el["scout_score"] = float(score)

    log("scout_summary", mode=mode,
        total_elements=len(elements), flagged=len(flagged),
        logged=logged, suppressed=len(flagged) - logged)
    return snapshot
