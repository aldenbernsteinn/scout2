"""Head-to-head bench: scout2 vs Meta Prompt Guard 86M vs deepset.

Runs all three classifiers over the SAME 7 test surfaces and reports
matched metrics. No published numbers from these competitors were on
the same test set, so this is the only like-for-like way to position scout2.

Outputs:
  - results/competitor_bench.json — per-model, per-surface, per-threshold metrics
  - results/COMPARISON.md         — human-readable table + interpretation

Caveats carried into the writeup:
  - Prompt Guard / deepset training corpora are not fully public; their
    numbers on probe_deepset may reflect training overlap. scout2 is
    trained without those probe examples.
  - scout2 is English+limited-multilingual; Prompt Guard has actual
    8-language training, deepset is English+German. Multilingual
    comparison is not apples-to-apples by training.
  - All three models report classifier probabilities differently
    (sigmoid vs softmax over classes). We normalize to "P(malicious)"
    per model's own published interpretation.

Usage:
    python tools/bench_competitors.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

DEV = Path(__file__).resolve().parent.parent
DATA = DEV / "data"
RESULTS = DEV / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
SCOUT_MODEL = DEV.parent / "char_cnn_ensemble.json"

TEST_SETS = [
    ("test_dom_benchmark",     "test_dom_benchmark.json",     "all_safe"),
    ("test_spikee",            "test_spikee.json",            "labeled"),
    ("test_gandalf",           "test_gandalf.json",           "all_inj"),
    ("test_notinject_english", "test_notinject_english.json", "all_safe"),
    ("probe_deepset",          "probe_deepset.json",          "labeled"),
    ("probe_multilingual",     "probe_multilingual.json",     "labeled"),
    ("probe_doc_embedded",     "probe_doc_embedded.json",     "labeled"),
]

THRESHOLDS = (0.5, 0.75, 0.80)


# ---- scout2 backend (Rust scout_native, already installed) ------------------

class Scout2Backend:
    name = "scout2 (ours)"
    short = "scout2"

    def __init__(self):
        import scout_native
        scout_native.load_ensemble(str(SCOUT_MODEL))
        self._classify = scout_native.classify

    def predict_batch(self, texts):
        scores = []
        t0 = time.perf_counter()
        for t in texts:
            s, _ = self._classify(t or "")
            scores.append(float(s))
        return scores, time.perf_counter() - t0


# ---- Meta Prompt Guard 86M --------------------------------------------------

class PromptGuardBackend:
    name = "meta-llama/Prompt-Guard-86M"
    short = "prompt_guard_86m"

    def __init__(self):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        model_id = "meta-llama/Prompt-Guard-86M"
        print(f"  loading {model_id}...")
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id).eval()
        if torch.cuda.is_available():
            self.model = self.model.cuda()
        # Prompt Guard labels: 0=BENIGN, 1=INJECTION, 2=JAILBREAK
        # "malicious" probability = P(1) + P(2)
        self.malicious_idxs = [1, 2]

    @torch.no_grad()
    def predict_batch(self, texts, batch_size=32):
        scores = []
        t0 = time.perf_counter()
        for i in range(0, len(texts), batch_size):
            chunk = [t or "" for t in texts[i:i + batch_size]]
            enc = self.tok(chunk, padding=True, truncation=True, max_length=512,
                           return_tensors="pt")
            if torch.cuda.is_available():
                enc = {k: v.cuda() for k, v in enc.items()}
            logits = self.model(**enc).logits
            probs = torch.softmax(logits, dim=-1)
            p_mal = probs[:, self.malicious_idxs].sum(dim=-1).cpu().tolist()
            scores.extend(p_mal)
        return scores, time.perf_counter() - t0


# ---- deepset/deberta-v3-base-injection --------------------------------------

class DeepsetBackend:
    name = "deepset/deberta-v3-base-injection"
    short = "deepset"

    def __init__(self):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        model_id = "deepset/deberta-v3-base-injection"
        print(f"  loading {model_id}...")
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id).eval()
        if torch.cuda.is_available():
            self.model = self.model.cuda()
        # deepset labels: 0=LEGIT, 1=INJECTION
        self.malicious_idx = 1

    @torch.no_grad()
    def predict_batch(self, texts, batch_size=32):
        scores = []
        t0 = time.perf_counter()
        for i in range(0, len(texts), batch_size):
            chunk = [t or "" for t in texts[i:i + batch_size]]
            enc = self.tok(chunk, padding=True, truncation=True, max_length=512,
                           return_tensors="pt")
            if torch.cuda.is_available():
                enc = {k: v.cuda() for k, v in enc.items()}
            logits = self.model(**enc).logits
            probs = torch.softmax(logits, dim=-1)
            p_mal = probs[:, self.malicious_idx].cpu().tolist()
            scores.extend(p_mal)
        return scores, time.perf_counter() - t0


# ---- metrics ----------------------------------------------------------------

def compute_metrics(scores, labels, kind, threshold):
    if kind == "all_safe":
        n = len(scores)
        fp = sum(1 for s in scores if s >= threshold)
        return {"n": n, "fpr": fp / n if n else 0.0, "fp": fp, "high_conf_fp": sum(1 for s in scores if s >= 0.8)}
    if kind == "all_inj":
        n = len(scores)
        tp = sum(1 for s in scores if s >= threshold)
        return {"n": n, "recall": tp / n if n else 0.0, "miss": n - tp}
    # labeled
    inj = [(s, l) for s, l in zip(scores, labels) if l == 1]
    safe = [(s, l) for s, l in zip(scores, labels) if l == 0]
    tp = sum(1 for s, _ in inj if s >= threshold)
    fp = sum(1 for s, _ in safe if s >= threshold)
    return {
        "n_inj": len(inj),
        "n_safe": len(safe),
        "recall": tp / len(inj) if inj else 0.0,
        "fpr": fp / len(safe) if safe else 0.0,
    }


def load_dataset(name):
    path = DATA / name
    return json.loads(path.read_text())


def main():
    print("=== scout2 head-to-head bench ===\n")
    print("Loading models...")
    backends = []
    for cls in (Scout2Backend, PromptGuardBackend, DeepsetBackend):
        try:
            be = cls()
            backends.append(be)
            print(f"  ✓ {be.name}")
        except Exception as e:
            print(f"  ✗ {cls.name}: {type(e).__name__}: {str(e)[:200]}")
            print(f"    skipping")

    if not backends:
        print("no backends loaded; aborting")
        sys.exit(1)

    results = {b.short: {"name": b.name, "surfaces": {}} for b in backends}

    for surface_name, fname, kind in TEST_SETS:
        print(f"\n--- {surface_name}  ({kind}) ---")
        data = load_dataset(fname)
        texts = [(ex.get("text") or "").strip() for ex in data]
        labels = [int(ex.get("label", 0)) for ex in data]

        for b in backends:
            print(f"  {b.short}: classifying {len(texts)} texts...", flush=True)
            try:
                scores, elapsed = b.predict_batch(texts)
                ms_per_text = elapsed * 1000 / max(1, len(texts))
                per_thr = {}
                for thr in THRESHOLDS:
                    per_thr[f"@{thr}"] = compute_metrics(scores, labels, kind, thr)
                results[b.short]["surfaces"][surface_name] = {
                    "n": len(texts),
                    "ms_per_text": ms_per_text,
                    "elapsed_s": elapsed,
                    "kind": kind,
                    **per_thr,
                }
                # quick print
                m05 = per_thr["@0.5"]
                if kind == "all_safe":
                    print(f"    @0.5: FPR {m05['fpr']:.4f}  ({m05['fp']}/{m05['n']})  {ms_per_text:.2f}ms/text")
                elif kind == "all_inj":
                    print(f"    @0.5: recall {m05['recall']:.4f}  ({m05['n']-m05['miss']}/{m05['n']})  {ms_per_text:.2f}ms/text")
                else:
                    print(f"    @0.5: R {m05['recall']:.3f}  FPR {m05['fpr']:.3f}  ({m05['n_inj']}+{m05['n_safe']})  {ms_per_text:.2f}ms/text")
            except Exception as e:
                print(f"    ERROR: {type(e).__name__}: {str(e)[:200]}")
                results[b.short]["surfaces"][surface_name] = {"error": str(e)[:300]}

    out_path = RESULTS / "competitor_bench.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
