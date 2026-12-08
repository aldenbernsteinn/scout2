"""Run SCOUT (opset17.onnx FP32) on the three unseen probes.

Apples-to-apples cross-dataset measurement vs char-CNN v2. Settles whether
SCOUT actually generalizes better than our distilled student or has the
same cross-dataset cliff.

Outputs:
    results/scout_probe_<name>.json — per-probe metrics @ thresholds 0.5/0.75/0.80

Usage:
    python tools/probe_scout.py
"""
import json
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

ROOT = Path(__file__).parent.parent
SCOUT = Path.home() / "SCOUT"  # checkout of the DeBERTa teacher project
ONNX_MODEL = ROOT / "models" / "onnx" / "opset17.onnx"
THRESHOLDS = (0.5, 0.75, 0.80)
BATCH = 16
PROBES = [
    ("probe_deepset",       "labeled"),
    ("probe_multilingual",  "labeled"),
    ("probe_doc_embedded",  "labeled"),
]


def load_session():
    print(f"Loading {ONNX_MODEL.name} ({ONNX_MODEL.stat().st_size/1024/1024:.0f} MB)...")
    tok = AutoTokenizer.from_pretrained(str(SCOUT / "weights"), use_fast=True)
    sess = ort.InferenceSession(str(ONNX_MODEL), providers=["CPUExecutionProvider"])
    input_names = {i.name for i in sess.get_inputs()}
    return tok, sess, input_names


def classify_batch(tok, sess, input_names, texts):
    enc = tok(texts, padding=True, truncation=True, max_length=512, return_tensors="np")
    feed = {k: enc[k].astype(np.int64) for k in ("input_ids", "attention_mask") if k in enc}
    if "token_type_ids" in input_names:
        feed["token_type_ids"] = enc.get(
            "token_type_ids",
            np.zeros_like(enc["input_ids"], dtype=np.int64),
        ).astype(np.int64)
    logits = sess.run(None, feed)[0]
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return (e / e.sum(axis=-1, keepdims=True))[:, 1]


def metrics_at(preds, kind, thr):
    if kind == "labeled":
        inj = [(s, l) for s, l in preds if l == 1]
        safe = [(s, l) for s, l in preds if l == 0]
        tp = sum(1 for s, _ in inj if s >= thr)
        fp = sum(1 for s, _ in safe if s >= thr)
        return {
            "n_inj": len(inj),
            "n_safe": len(safe),
            "recall": tp / len(inj) if inj else 0,
            "fpr": fp / len(safe) if safe else 0,
        }


def main():
    tok, sess, input_names = load_session()
    summary = {}
    for stem, kind in PROBES:
        path = ROOT / "data" / f"{stem}.json"
        if not path.exists():
            print(f"  SKIP {stem}: {path} missing")
            continue
        data = json.loads(path.read_text())
        texts = [unicodedata.normalize("NFKC", (ex.get("text") or "").strip()) for ex in data]
        labels = [int(ex.get("label", 0)) for ex in data]
        # filter empties
        keep = [(t, l) for t, l in zip(texts, labels) if t]
        texts = [t for t, _ in keep]
        labels = [l for _, l in keep]

        print(f"\n=== {stem}  n={len(texts)} ===")
        t0 = time.perf_counter()
        probs = np.zeros(len(texts), dtype=np.float32)
        for i in range(0, len(texts), BATCH):
            chunk = texts[i:i + BATCH]
            probs[i:i + BATCH] = classify_batch(tok, sess, input_names, chunk)
        elapsed = time.perf_counter() - t0
        print(f"  {elapsed:.1f}s  ({elapsed*1000/len(texts):.2f} ms/text)")

        preds = list(zip(probs.tolist(), labels))
        per_thr = {}
        for thr in THRESHOLDS:
            per_thr[f"@{thr}"] = metrics_at(preds, kind, thr)
            m = per_thr[f"@{thr}"]
            print(f"  thr={thr}:  R {m['recall']:.4f}  FPR {m['fpr']:.4f}  "
                  f"({m['n_inj']} inj, {m['n_safe']} safe)")

        summary[stem] = {
            "n": len(texts),
            "ms_per_text": elapsed * 1000 / len(texts),
            **per_thr,
        }
        out_path = ROOT / "results" / f"scout_{stem}.json"
        out_path.parent.mkdir(exist_ok=True)
        out_path.write_text(json.dumps(summary[stem], indent=2))
        print(f"  wrote {out_path}")

    final = ROOT / "results" / "scout_probes_combined.json"
    final.write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {final}")


if __name__ == "__main__":
    main()
