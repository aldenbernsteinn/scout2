"""B2 — train a fastText-style distilled candidate.

Hashed character n-grams (3-, 4-, 5-grams) → logistic regression. Tiny model
(~1 MB), microsecond inference, ships as JSON for browser-side use without
WASM or any model runtime.

Trained to match the SCOUT teacher's predictions on /distill/teacher_labels.jsonl.

Usage:
    .venv/bin/python distill/train_fasttext_lr.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).parent))
from _hash import NGRAMS, N_BUCKETS, to_ngrams, hash_ngram

ROOT = Path(__file__).parent.parent
LABELS = ROOT / "distill" / "teacher_labels_clean.jsonl"   # bench-overlap-free
OUT_JSON = ROOT / "models" / "distilled" / "fasttext_lr.json"

if not LABELS.exists():
    print(f"missing {LABELS}", file=sys.stderr)
    print("run: .venv/bin/python distill/generate_teacher_labels.py", file=sys.stderr)
    sys.exit(1)

SOFT_LABEL = True             # train against teacher P_injection, not just binary


def vectorize(texts):
    """Return a CSR matrix of size (n_texts, N_BUCKETS) — bag-of-hashed-ngrams."""
    rows, cols, data = [], [], []
    for i, t in enumerate(texts):
        ngrams = to_ngrams(t)
        if not ngrams:
            continue
        # accumulate counts per bucket for this text
        counts = {}
        for g in ngrams:
            b = hash_ngram(g)
            counts[b] = counts.get(b, 0) + 1
        for b, c in counts.items():
            rows.append(i)
            cols.append(b)
            data.append(c)
    return sparse.csr_matrix(
        (data, (rows, cols)),
        shape=(len(texts), N_BUCKETS),
        dtype=np.float32,
    )


# ---- Load training data ----
print(f"Loading {LABELS}...")
texts, p_injection = [], []
with open(LABELS, encoding="utf-8") as f:
    for line in f:
        ex = json.loads(line)
        if ex.get("text"):
            texts.append(ex["text"])
            p_injection.append(ex["p_injection"])
texts = np.array(texts, dtype=object)
p_injection = np.array(p_injection, dtype=np.float32)
print(f"  {len(texts)} examples (mean P={p_injection.mean():.3f})")

# Soft labels: weight each example by 1, but use the teacher P as the binary
# label and add a SECOND copy with the opposite label weighted by (1 - P).
# This is the simplest cross-entropy distillation that scikit-learn supports.
if SOFT_LABEL:
    # Train on (text, label=1, weight=P) ∪ (text, label=0, weight=1-P).
    # Equivalent to minimizing -[P log p1 + (1-P) log p0] = cross-entropy with
    # the teacher's P as the soft target.
    X_dup = sparse.vstack([vectorize(texts), vectorize(texts)])
    y_dup = np.concatenate([np.ones(len(texts)), np.zeros(len(texts))])
    w_dup = np.concatenate([p_injection, 1 - p_injection])
else:
    X_dup = vectorize(texts)
    y_dup = (p_injection >= 0.5).astype(int)
    w_dup = np.ones(len(texts))

print(f"  feature matrix: {X_dup.shape}, density {X_dup.nnz/np.prod(X_dup.shape)*100:.4f}%")

# ---- Train ----
print("Training logistic regression...")
t0 = time.time()
clf = LogisticRegression(
    solver="liblinear",      # handles sparse + L1/L2; fast on this size
    C=1.0,
    max_iter=200,
    verbose=0,
)
clf.fit(X_dup, y_dup, sample_weight=w_dup)
print(f"  trained in {time.time()-t0:.1f}s")

# ---- Save ----
# weights[N_BUCKETS] + bias (single scalar — sigmoid binary)
w = clf.coef_[0].astype(np.float32)        # shape (N_BUCKETS,)
b = float(clf.intercept_[0])
print(f"  L1 norm: {abs(w).sum():.1f}, bias: {b:.4f}")

OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
# Sparse encoding: only ship non-zero buckets to keep size down.
nz = np.nonzero(w)[0]
print(f"  non-zero buckets: {len(nz)} / {N_BUCKETS} ({100*len(nz)/N_BUCKETS:.1f}%)")

payload = {
    "type": "fasttext_lr",
    "version": 1,
    "ngram_orders": list(NGRAMS),
    "n_buckets": N_BUCKETS,
    "bias": b,
    # (bucket index, weight) pairs for non-zero entries
    "weights": [[int(i), float(w[i])] for i in nz.tolist()],
}
OUT_JSON.write_text(json.dumps(payload))
print(f"  wrote {OUT_JSON} ({OUT_JSON.stat().st_size/1e6:.2f} MB)")

# Sanity check: classify the train set, report training accuracy
train_logits = X_dup[:len(texts)] @ w + b
train_probs = 1 / (1 + np.exp(-train_logits))
teacher_binary = (p_injection >= 0.5).astype(int)
student_binary = (train_probs >= 0.5).astype(int)
agree = (teacher_binary == student_binary).mean()
mse = ((train_probs - p_injection) ** 2).mean()
print(f"\nTraining-set distillation quality:")
print(f"  binary label agreement with teacher: {agree*100:.2f}%")
print(f"  MSE vs teacher P:                    {mse:.4f}")
print(f"\nNext: bench it via the harness:")
print(f"  node tools/run_headless.mjs --type distilled --model fasttext_lr.json")
