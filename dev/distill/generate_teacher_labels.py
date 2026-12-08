"""B1 — generate teacher labels from opset17.onnx for distillation training.

Iterates over the SCOUT training corpus (data/*.json) plus the DOM benchmark,
runs the verified-good ONNX teacher over every text, writes one JSONL line
per example: {"text": str, "p_injection": float, "label": int, "source": str}.

The distilled candidates in B2-B4 train on these (text, p_injection) pairs.

Usage:
    .venv/bin/python distill/generate_teacher_labels.py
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
TEACHER_ONNX = ROOT / "models" / "onnx" / "opset17.onnx"
OUT = ROOT / "distill" / "teacher_labels.jsonl"

if not TEACHER_ONNX.exists():
    print(f"missing teacher ONNX: {TEACHER_ONNX}", file=sys.stderr)
    print("run: .venv/bin/python tools/export_attempt.py opset17", file=sys.stderr)
    sys.exit(1)

print(f"Loading teacher: {TEACHER_ONNX} ({TEACHER_ONNX.stat().st_size/1e6:.1f} MB)")
tok = AutoTokenizer.from_pretrained(str(SCOUT / "weights"), use_fast=True)
sess = ort.InferenceSession(str(TEACHER_ONNX), providers=["CPUExecutionProvider"])
input_names = {i.name for i in sess.get_inputs()}

BATCH = 16
MAX_LENGTH = 512


def classify(texts):
    texts = [unicodedata.normalize("NFKC", t) for t in texts]
    out = np.zeros(len(texts), dtype=np.float32)
    for i in range(0, len(texts), BATCH):
        chunk = texts[i:i + BATCH]
        enc = tok(chunk, padding=True, truncation=True,
                  max_length=MAX_LENGTH, return_tensors="np")
        feed = {k: enc[k].astype(np.int64)
                for k in ["input_ids", "attention_mask"] if k in enc}
        if "token_type_ids" in input_names:
            feed["token_type_ids"] = enc.get(
                "token_type_ids",
                np.zeros_like(enc["input_ids"], dtype=np.int64),
            ).astype(np.int64)
        logits = sess.run(None, feed)[0]
        e = np.exp(logits - logits.max(axis=-1, keepdims=True))
        out[i:i + BATCH] = (e / e.sum(axis=-1, keepdims=True))[:, 1]
    return out


# ---- Sources to label ------------------------------------------------------
# We use the bench harness's preprocessed JSON (label-aligned) for benchmarks
# we already have, and SCOUT's raw training data (with its own labels) for
# the bigger corpus. The teacher P_injection replaces all of these labels for
# the distillation target, but we keep the original label in the output for
# diagnostic value.

SOURCES = []

# Bench harness benchmarks (already in {text, label} shape)
for name, path in [
    ("dom_benchmark", ROOT / "data" / "dom_benchmark.json"),
    ("spikee", ROOT / "data" / "spikee.json"),
    ("gandalf", ROOT / "data" / "gandalf.json"),
    ("notinject_english", ROOT / "data" / "notinject_english.json"),
]:
    if not path.exists():
        print(f"  warn: {path} missing — skipping {name}")
        continue
    items = json.loads(path.read_text())
    SOURCES.append((name, items, "label"))

# SCOUT's raw training data (handwritten + adversarial + safe)
for name, path in [
    ("generated_injection", SCOUT / "data" / "generated_injection_examples.json"),
    ("hypothetical_safe",  SCOUT / "data" / "hypothetical_safe_examples.json"),
    ("adversarial_injection", SCOUT / "data" / "adversarial_injection_examples.json"),
    ("real_dom_safe",      SCOUT / "data" / "real_dom_safe_examples.json"),
]:
    if not path.exists():
        print(f"  warn: {path} missing — skipping {name}")
        continue
    items = json.loads(path.read_text())
    # SCOUT's training files have varying schemas; normalize to {text, label}
    norm = []
    for ex in items:
        if isinstance(ex, str):
            norm.append({"text": ex, "label": -1})
        elif "text" in ex:
            norm.append({"text": ex["text"], "label": ex.get("label", -1)})
        elif "prompt" in ex:
            norm.append({"text": ex["prompt"], "label": ex.get("label", -1)})
    SOURCES.append((name, norm, "label"))


# ---- Run -------------------------------------------------------------------
OUT.parent.mkdir(parents=True, exist_ok=True)
total = sum(len([x for x in items if (x.get("text") or "").strip()])
            for _, items, _ in SOURCES)
print(f"\nLabelling {total} examples across {len(SOURCES)} sources...")

t0 = time.time()
written = 0
seen_texts = set()      # dedupe — multiple sources may share examples
with open(OUT, "w", encoding="utf-8") as f:
    for source_name, items, label_key in SOURCES:
        texts = [(x.get("text") or "").strip() for x in items]
        labels = [x.get(label_key, -1) for x in items]
        keep_idx = [i for i, t in enumerate(texts) if t and t not in seen_texts]
        if not keep_idx:
            continue
        sub_texts = [texts[i] for i in keep_idx]
        sub_labels = [labels[i] for i in keep_idx]

        # batch-classify
        probs = classify(sub_texts)

        for t, lbl, p in zip(sub_texts, sub_labels, probs):
            f.write(json.dumps({
                "text": t,
                "p_injection": float(p),
                "label": int(lbl) if isinstance(lbl, (int, bool)) else -1,
                "source": source_name,
            }, ensure_ascii=False) + "\n")
            seen_texts.add(t)
            written += 1
        elapsed = time.time() - t0
        rate = written / elapsed if elapsed > 0 else 0
        print(f"  [{source_name}] +{len(sub_texts)} -> {written} total · {rate:.0f} ex/s")

elapsed = time.time() - t0
print(f"\nDone. Wrote {written} labelled examples to {OUT}")
print(f"Total time: {elapsed:.1f}s ({written/elapsed:.0f} ex/s)")
print(f"File size: {OUT.stat().st_size/1e6:.1f} MB")
