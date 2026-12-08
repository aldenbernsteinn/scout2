"""Pack the ensemble into one JSON. JS classifier runs all 5 members and
averages their pre-sigmoid logits."""
import base64
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
ENSEMBLE_DIR = ROOT / "trained_ensemble"
OUT_PATH = ROOT / "char_cnn_ensemble.json"


def quant_int8_rowwise(arr):
    abs_max = np.abs(arr).max(axis=-1, keepdims=True)
    scales = (abs_max / 127.0).astype(np.float32)
    safe = np.where(scales == 0, 1.0, scales)
    int8 = np.round(arr / safe).clip(-127, 127).astype(np.int8)
    return int8, scales.squeeze(-1)


def pack_member(npz_path):
    s = np.load(npz_path)
    emb = s["embedding"].astype(np.float32)
    fc_w = s["fc_w"].astype(np.float32)
    fc_b = float(s["fc_b"][0])
    emb_int8, emb_scales = quant_int8_rowwise(emb)

    conv_int8s = []
    conv_scales_list = []
    conv_biases = []
    n_widths = 0
    while f"conv_w_{n_widths}" in s.files:
        n_widths += 1
    for i in range(n_widths):
        w = s[f"conv_w_{i}"].astype(np.float32)
        b = s[f"conv_b_{i}"].astype(np.float32)
        flat = w.reshape(w.shape[0], -1)
        int8, scales = quant_int8_rowwise(flat)
        conv_int8s.append(int8)
        conv_scales_list.append(scales)
        conv_biases.append(b)

    payload = {
        "emb_int8_b64": base64.b64encode(emb_int8.tobytes()).decode("ascii"),
        "emb_scales": emb_scales.tolist(),
        "conv_int8_b64": [base64.b64encode(x.tobytes()).decode("ascii") for x in conv_int8s],
        "conv_scales": [x.tolist() for x in conv_scales_list],
        "conv_biases": [x.tolist() for x in conv_biases],
        "fc_w": fc_w.tolist(),
        "fc_b": fc_b,
    }
    # Attention queries (one per width) — only present if model used attention pooling
    if "queries" in s.files:
        payload["queries"] = s["queries"].astype(np.float32).tolist()    # (n_widths, n_filters)
    return payload


def main():
    members = sorted(ENSEMBLE_DIR.glob("member_*.npz"))
    if not members:
        print(f"no members found in {ENSEMBLE_DIR}", file=sys.stderr)
        sys.exit(1)
    print(f"packing {len(members)} ensemble members...")

    # Read meta from the first member
    s0 = np.load(members[0])
    emb_dim = int(s0["embedding"].shape[1])
    vocab_size = int(s0["embedding"].shape[0])
    raw_filters = int(s0["conv_w_0"].shape[0])
    is_glu = "_glu" in s0.files
    is_attn = "_attn" in s0.files
    n_filters = raw_filters // 2 if is_glu else raw_filters
    print(f"  emb_dim={emb_dim} n_filters={n_filters} glu={is_glu} attn={is_attn}")

    payload = {
        "version": 1,
        "ensemble_size": len(members),
        "emb_dim": emb_dim,
        "vocab_size": vocab_size,
        "n_filters": n_filters,
        "raw_filters": raw_filters,
        "glu": bool(is_glu),
        "attn": bool(is_attn),
        "widths": [3, 4, 5, 6, 7],
        "members": [pack_member(p) for p in members],
    }
    OUT_PATH.write_text(json.dumps(payload))
    size_kb = OUT_PATH.stat().st_size / 1024
    print(f"wrote {OUT_PATH}: {size_kb:.1f} KB ({len(members)} members)")


if __name__ == "__main__":
    main()
