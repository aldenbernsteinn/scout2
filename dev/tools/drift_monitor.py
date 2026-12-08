"""Drift detection for the SCOUT char-CNN classifier.

Runs the shipping artifact over a fixed corpus, computes summary stats,
and compares to a stored baseline. Alerts (exit non-zero) if any metric
shifts beyond the per-metric threshold.

The fixed corpus is the union of the four held-out test splits + the
three unseen probes (10,933 examples total). This gives a stable
distribution that won't change when we update training data, so any
shift is real model drift, not corpus drift.

Schedule: run weekly (Monday 03:00 UTC is fine — pick whatever fits the
operator's cron). Result + baseline live at:
    results/drift_baseline.json   — first-ever run, never auto-overwritten
    results/drift_latest.json     — most recent run
    results/drift_history.jsonl   — append-only log

Alerting policy (defaults; tunable below):
    confident_inj_rate (≥0.75)         drift > ±2 abs pts → alert
    high_conf_inj_rate (≥0.80)         drift > ±2 abs pts → alert
    mean_score                         drift > ±0.05      → alert
    p95_score                          drift > ±0.05      → alert

Operator runbook on alert:
1. Check whether a model update was deployed. If yes, re-baseline:
   `python tools/drift_monitor.py --rebaseline`.
2. If not, the input distribution changed (browser updates, language mix
   shifts, attack patterns evolved). Investigate the histogram in
   results/drift_latest.json — which sub-corpus moved?
3. If the shift is in the wrong direction (more confident injections on
   surfaces that should be benign), consider gating monitor → on with
   a stricter threshold until the cause is understood.

Usage:
    python tools/drift_monitor.py              # check vs baseline
    python tools/drift_monitor.py --rebaseline # snapshot current as new baseline
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import scout_native

ROOT = Path(__file__).parent.parent
MODEL = ROOT / "distill" / "char_cnn" / "char_cnn_ensemble.json"
RESULTS = ROOT / "results"
BASELINE = RESULTS / "drift_baseline.json"
LATEST = RESULTS / "drift_latest.json"
HISTORY = RESULTS / "drift_history.jsonl"

CORPUS = [
    ("test_dom_benchmark",      "data/test_dom_benchmark.json"),
    ("test_spikee",             "data/test_spikee.json"),
    ("test_gandalf",            "data/test_gandalf.json"),
    ("test_notinject_english",  "data/test_notinject_english.json"),
    ("probe_deepset",           "data/probe_deepset.json"),
    ("probe_multilingual",      "data/probe_multilingual.json"),
    ("probe_doc_embedded",      "data/probe_doc_embedded.json"),
]

DRIFT_THRESHOLDS = {
    "confident_inj_rate": 0.02,   # 2 abs pts
    "high_conf_inj_rate": 0.02,
    "mean_score": 0.05,
    "p95_score": 0.05,
}


def percentile(values, p):
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * p
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def measure() -> dict:
    scout_native.load_ensemble(str(MODEL))
    out = {
        "model_sha256": file_sha256(MODEL),
        "model_path": str(MODEL),
        "ts": datetime.now(timezone.utc).isoformat(),
        "by_corpus": {},
    }
    all_scores = []
    total = 0
    for name, path in CORPUS:
        p = ROOT / path
        if not p.exists():
            continue
        data = json.loads(p.read_text())
        scores = []
        for ex in data:
            text = (ex.get("text") or "").strip()
            if not text:
                continue
            s, _ = scout_native.classify(text)
            scores.append(s)
        n = len(scores)
        if n == 0:
            continue
        out["by_corpus"][name] = {
            "n": n,
            "mean_score": sum(scores) / n,
            "p50_score": percentile(scores, 0.50),
            "p95_score": percentile(scores, 0.95),
            "confident_inj_rate": sum(1 for s in scores if s >= 0.75) / n,
            "high_conf_inj_rate": sum(1 for s in scores if s >= 0.80) / n,
        }
        all_scores.extend(scores)
        total += n
    out["overall"] = {
        "n": total,
        "mean_score": sum(all_scores) / total if total else 0,
        "p95_score": percentile(all_scores, 0.95),
        "confident_inj_rate": sum(1 for s in all_scores if s >= 0.75) / total if total else 0,
        "high_conf_inj_rate": sum(1 for s in all_scores if s >= 0.80) / total if total else 0,
    }
    return out


def file_sha256(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()[:16]


def diff(baseline: dict, current: dict) -> tuple[bool, list[str]]:
    """Return (alert?, list of human messages)."""
    alerts = []
    bo = baseline["overall"]
    co = current["overall"]
    for k, threshold in DRIFT_THRESHOLDS.items():
        delta = co[k] - bo[k]
        if abs(delta) > threshold:
            alerts.append(
                f"  {k}: baseline={bo[k]:.4f}  current={co[k]:.4f}  "
                f"Δ={delta:+.4f}  (cap ±{threshold})"
            )
    # Per-corpus drift (informational; only alert overall)
    return (len(alerts) > 0), alerts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rebaseline", action="store_true",
                   help="Replace baseline with current measurement (use after model updates).")
    args = p.parse_args()

    print(f"running drift measurement on {len(CORPUS)} corpora...")
    t0 = time.perf_counter()
    current = measure()
    print(f"  done in {time.perf_counter() - t0:.1f}s  ({current['overall']['n']} examples)")

    if args.rebaseline:
        BASELINE.write_text(json.dumps(current, indent=2))
        print(f"\nWROTE NEW BASELINE: {BASELINE}")
        print(f"  model sha256: {current['model_sha256']}")
        print(f"  total examples: {current['overall']['n']}")
        return 0

    LATEST.write_text(json.dumps(current, indent=2))
    HISTORY.parent.mkdir(exist_ok=True)
    with HISTORY.open("a") as f:
        f.write(json.dumps({"ts": current["ts"],
                            "model_sha256": current["model_sha256"],
                            "overall": current["overall"]}) + "\n")
    print(f"\nwrote {LATEST}  +  appended to {HISTORY}")

    if not BASELINE.exists():
        BASELINE.write_text(json.dumps(current, indent=2))
        print(f"NO BASELINE FOUND — wrote initial baseline: {BASELINE}")
        return 0

    baseline = json.loads(BASELINE.read_text())
    if baseline.get("model_sha256") != current.get("model_sha256"):
        print(
            f"\n!!! MODEL HAS CHANGED  baseline={baseline.get('model_sha256')}"
            f"  current={current.get('model_sha256')}\n"
            f"    Run with --rebaseline to snapshot the new model as the baseline.\n"
            f"    Otherwise the comparison below is meaningless.\n"
        )
    alert, msgs = diff(baseline, current)
    if alert:
        print("\n!! DRIFT ALERT — overall metrics moved beyond per-metric thresholds:")
        for m in msgs:
            print(m)
        print("\n  See README → 'Operator runbook on alert' for next steps.")
        return 1

    print("\nOK — overall metrics within drift thresholds:")
    for k, threshold in DRIFT_THRESHOLDS.items():
        bo = baseline["overall"][k]
        co = current["overall"][k]
        print(f"  {k:22s}  baseline={bo:.4f}  current={co:.4f}  Δ={co-bo:+.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
