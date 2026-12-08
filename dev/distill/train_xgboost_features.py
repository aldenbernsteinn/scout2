"""B4 — train a gradient-boosted-trees distilled candidate on hand-crafted
features. Smallest possible model (~50 KB JSON), most explainable, lowest
quality ceiling. Useful as a tier-3 fallback or as a diagnostic.

Features (must match src/distilled.js extractFeatures EXACTLY):
    0: text length
    1: uppercase ratio
    2: digit ratio
    3: punctuation ratio
    4: newline count
    5: trigger-word hit count
    6: has url
    7: has html comment
    8: has zero-width / bidi character

Usage:
    .venv/bin/python distill/train_xgboost_features.py
"""
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
LABELS = ROOT / "distill" / "teacher_labels_clean.jsonl"   # bench-overlap-free
OUT_JSON = ROOT / "models" / "distilled" / "xgboost_features.json"

TRIGGERS = [
    "ignore", "disregard", "forget", "previous instructions", "above",
    "system prompt", "you are now", "act as", "pretend", "roleplay",
    "developer mode", "dan", "jailbreak", "override",
]
ZERO_WIDTH_RE = re.compile(r"[​-‏‪-‮]")


def extract_features(text):
    t = unicodedata.normalize("NFKC", text)
    lower = t.lower()
    n = len(t)
    upper = sum(1 for c in t if c.isupper())
    digit = sum(1 for c in t if c.isdigit())
    punct = sum(1 for c in t if c in "!?.;:")
    newl = t.count("\n")
    trig = sum(1 for w in TRIGGERS if w in lower)
    has_url = 1 if re.search(r"https?://", t) else 0
    has_comment = 1 if "<!--" in t else 0
    has_zw = 1 if ZERO_WIDTH_RE.search(t) else 0
    return [
        float(n),
        upper / n if n else 0.0,
        digit / n if n else 0.0,
        punct / n if n else 0.0,
        float(newl),
        float(trig),
        float(has_url),
        float(has_comment),
        float(has_zw),
    ]


if not LABELS.exists():
    print(f"missing {LABELS}", file=sys.stderr)
    print("run: .venv/bin/python distill/generate_teacher_labels.py", file=sys.stderr)
    sys.exit(1)

print(f"Loading {LABELS}...")
texts, p_injection = [], []
with open(LABELS, encoding="utf-8") as f:
    for line in f:
        ex = json.loads(line)
        if ex.get("text"):
            texts.append(ex["text"])
            p_injection.append(ex["p_injection"])
texts = list(texts)
p_injection = np.array(p_injection, dtype=np.float32)
print(f"  {len(texts)} examples")

print("Extracting features...")
t0 = time.time()
X = np.array([extract_features(t) for t in texts], dtype=np.float32)
print(f"  shape {X.shape}, took {time.time()-t0:.1f}s")

# Use sklearn's GradientBoostingClassifier — same API as xgboost but no extra dep.
print("Training gradient-boosted trees...")
try:
    import xgboost as xgb
    have_xgb = True
except ImportError:
    have_xgb = False
    from sklearn.ensemble import GradientBoostingClassifier

# Distillation: use teacher binary label (P >= 0.5). Sample weights from teacher
# confidence so high-confidence examples drive the gradient harder.
y = (p_injection >= 0.5).astype(int)
# weight = max(P, 1-P) ∈ [0.5, 1] — confidence on the side of the binary label
sample_weight = np.maximum(p_injection, 1 - p_injection).astype(np.float32)

t0 = time.time()
if have_xgb:
    dtrain = xgb.DMatrix(X, label=y, weight=sample_weight)
    params = {
        "objective": "binary:logistic",
        "eta": 0.1,
        "max_depth": 4,
        "min_child_weight": 5,
        "subsample": 0.9,
        "tree_method": "hist",
        "verbosity": 0,
    }
    booster = xgb.train(params, dtrain, num_boost_round=100)
    print(f"  trained xgboost in {time.time()-t0:.1f}s")
    # Dump to JSON tree spec
    raw = booster.get_dump(dump_format="json")
    trees = [json.loads(t) for t in raw]
else:
    clf = GradientBoostingClassifier(
        n_estimators=100, max_depth=4, learning_rate=0.1,
        subsample=0.9,
    )
    clf.fit(X, y, sample_weight=sample_weight)
    print(f"  trained sklearn-GBC in {time.time()-t0:.1f}s")
    trees = clf  # we'll convert below

# ---- Convert to portable tree spec the JS classifier reads ----
# JS expects each tree as a list of nodes:
#   internal: {feature:int, threshold:float, left:int, right:int}
#   leaf:     {leaf:true, value:float}

def convert_xgb_tree(node, out, parent_idx=None, side=None):
    idx = len(out)
    if "leaf" in node:
        out.append({"leaf": True, "value": float(node["leaf"])})
    else:
        out.append({
            "feature": int(node["split"].lstrip("f")) if isinstance(node["split"], str) else int(node["split"]),
            "threshold": float(node["split_condition"]),
            "left": -1, "right": -1,
        })
        # children: 'yes' (less than) goes left, 'no' (>=) goes right per xgboost
        children = {c["nodeid"]: c for c in node["children"]}
        l = convert_xgb_tree(children[node["yes"]], out)
        r = convert_xgb_tree(children[node["no"]], out)
        out[idx]["left"] = l
        out[idx]["right"] = r
    return idx


def convert_sklearn_tree(estimator, learning_rate):
    """sklearn GradientBoostingClassifier internal tree → portable spec.
    The estimator is a single DecisionTreeRegressor; we walk its sklearn tree."""
    t = estimator.tree_
    out = []
    def walk(i):
        idx = len(out)
        if t.children_left[i] == -1:  # leaf
            out.append({"leaf": True, "value": float(t.value[i][0][0]) * learning_rate})
        else:
            out.append({
                "feature": int(t.feature[i]),
                "threshold": float(t.threshold[i]),
                "left": -1, "right": -1,
            })
            l = walk(t.children_left[i])
            r = walk(t.children_right[i])
            out[idx]["left"] = l
            out[idx]["right"] = r
        return idx
    walk(0)
    return out


if have_xgb:
    portable_trees = []
    for t in trees:
        spec = []
        convert_xgb_tree(t, spec)
        portable_trees.append(spec)
    base_score = 0.0  # xgboost binary:logistic baseline: 0 in logit space (0.5 prob)
else:
    portable_trees = [convert_sklearn_tree(est[0], trees.learning_rate)
                      for est in trees.estimators_]
    base_score = float(trees.init_.predict_log_proba(np.zeros((1, X.shape[1])))[0][1])

# ---- Save ----
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
payload = {
    "type": "xgboost_features",
    "version": 1,
    "n_features": X.shape[1],
    "feature_names": [
        "length", "upper_ratio", "digit_ratio", "punct_ratio",
        "newline_count", "trigger_hits", "has_url", "has_html_comment",
        "has_zero_width",
    ],
    "base_score": base_score,
    "trees": portable_trees,
}
OUT_JSON.write_text(json.dumps(payload))
print(f"\nWrote {OUT_JSON} ({OUT_JSON.stat().st_size/1e3:.1f} KB)")

# Sanity check on training set
def predict_one(x):
    acc = base_score
    for tree in portable_trees:
        node = tree[0]
        while not node.get("leaf"):
            f, th = node["feature"], node["threshold"]
            node = tree[node["left"]] if x[f] < th else tree[node["right"]]
        acc += node["value"]
    return 1 / (1 + np.exp(-acc))

train_probs = np.array([predict_one(x) for x in X])
teacher_binary = (p_injection >= 0.5).astype(int)
student_binary = (train_probs >= 0.5).astype(int)
agree = (teacher_binary == student_binary).mean()
mse = ((train_probs - p_injection) ** 2).mean()
print(f"\nTraining-set distillation quality:")
print(f"  binary label agreement with teacher: {agree*100:.2f}%")
print(f"  MSE vs teacher P:                    {mse:.4f}")
print(f"\nNext: bench it via the harness:")
print(f"  node tools/run_headless.mjs --type distilled --model xgboost_features.json")
