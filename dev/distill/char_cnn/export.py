"""Quantize and pack the trained char-CNN to JSON for JS inference.

INT8 quantize per-row for embedding, per-output-channel for conv weights.
Linear layer stays float32 (only 320 weights, negligible).
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
STATE_PATH = ROOT / "trained" / "char_cnn.npz"
OUT_PATH = ROOT / "char_cnn.json"


def quant_int8_rowwise(arr):
    """arr shape (..., D) along last axis. Returns (int8_bytes, scales)."""
    abs_max = np.abs(arr).max(axis=-1, keepdims=True)
    scales = (abs_max / 127.0).astype(np.float32)
    safe = np.where(scales == 0, 1.0, scales)
    int8 = np.round(arr / safe).clip(-127, 127).astype(np.int8)
    return int8, scales.squeeze(-1)


def main():
    if not STATE_PATH.exists():
        print(f"missing {STATE_PATH}", file=sys.stderr)
        sys.exit(1)
    s = np.load(STATE_PATH)

    emb = s["embedding"].astype(np.float32)            # (256, 16)
    fc_w = s["fc_w"].astype(np.float32)                # (320,)
    fc_b = float(s["fc_b"][0])

    # Embedding INT8 per-row (each char gets one scale)
    emb_int8, emb_scales = quant_int8_rowwise(emb)

    # Conv weights: shape (out_channels=64, in_channels=16, width)
    # Quantize per output channel (for each filter, one scale across in × width)
    conv_int8s = []
    conv_scales_list = []
    conv_biases = []
    n_widths = 0
    while f"conv_w_{n_widths}" in s.files:
        n_widths += 1
    for i in range(n_widths):
        w = s[f"conv_w_{i}"].astype(np.float32)        # (out, in, width)
        b = s[f"conv_b_{i}"].astype(np.float32)        # (out,)
        flat = w.reshape(w.shape[0], -1)                # (out, in*width)
        int8, scales = quant_int8_rowwise(flat)         # int8 (out, in*width), scales (out,)
        conv_int8s.append(int8)
        conv_scales_list.append(scales)
        conv_biases.append(b)
        print(f"conv {i}: shape {w.shape}, int8 {int8.shape}, scales {scales.shape}, "
              f"abs error max={np.abs(w - int8.reshape(w.shape) * scales[:, None, None]).max():.4f}")

    payload = {
        "version": 1,
        "emb_dim": int(emb.shape[1]),
        "vocab_size": int(emb.shape[0]),
        "n_filters": int(conv_int8s[0].shape[0]),
        "widths": [3, 4, 5, 6, 7],     # MUST match train.py WIDTHS

        "emb_int8_b64": base64.b64encode(emb_int8.tobytes()).decode("ascii"),
        "emb_scales": emb_scales.tolist(),

        "conv_int8_b64": [base64.b64encode(x.tobytes()).decode("ascii") for x in conv_int8s],
        "conv_scales": [x.tolist() for x in conv_scales_list],
        "conv_biases": [x.tolist() for x in conv_biases],

        "fc_w": fc_w.tolist(),
        "fc_b": fc_b,
    }
    OUT_PATH.write_text(json.dumps(payload))
    size_kb = OUT_PATH.stat().st_size / 1024
    print(f"\nwrote {OUT_PATH}: {size_kb:.1f} KB")


if __name__ == "__main__":
    main()
