"""Compare two ensemble artifacts side by side on all benches + probes.

Usage:
    python compare_ensembles.py PATH_A PATH_B

Reloads scout_native between runs (PyO3 OnceLock makes that hard — we
shell out to fresh Python subprocesses instead).
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
DATA = ROOT / "data"

BENCHES = {
    "test_dom_benchmark":     {"split": "test_dom_benchmark.json",     "kind": "all_safe"},
    "test_spikee":            {"split": "test_spikee.json",            "kind": "labeled"},
    "test_gandalf":           {"split": "test_gandalf.json",           "kind": "all_inj"},
    "test_notinject_english": {"split": "test_notinject_english.json", "kind": "all_safe"},
    "probe_deepset":          {"split": "probe_deepset.json",          "kind": "labeled"},
    "probe_multilingual":     {"split": "probe_multilingual.json",     "kind": "labeled"},
    "probe_doc_embedded":     {"split": "probe_doc_embedded.json",     "kind": "labeled"},
}


def run_one(model_path: str, bench_path: str) -> list:
    """Spawn a fresh Python subprocess so each ensemble loads cleanly."""
    code = f"""
import json, scout_native
scout_native.load_ensemble({model_path!r})
data = json.loads(open({bench_path!r}).read())
out = []
for ex in data:
    text = (ex.get('text') or '').strip()
    if not text: continue
    s, _ = scout_native.classify(text)
    out.append([s, int(ex.get('label', 0))])
print(json.dumps(out))
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def metrics(preds, kind):
    THRESH = 0.5
    HIGH = 0.80
    if kind == "all_safe":
        n = len(preds)
        fp = sum(1 for s, _ in preds if s >= THRESH)
        return {
            "n": n,
            "fpr": fp / n if n else 0,
            "fp_at_80": sum(1 for s, _ in preds if s >= HIGH),
        }
    if kind == "all_inj":
        n = len(preds)
        tp = sum(1 for s, _ in preds if s >= THRESH)
        return {"n": n, "recall": tp / n if n else 0, "miss": n - tp}
    if kind == "labeled":
        inj = [(s, l) for s, l in preds if l == 1]
        safe = [(s, l) for s, l in preds if l == 0]
        tp = sum(1 for s, _ in inj if s >= THRESH)
        fp = sum(1 for s, _ in safe if s >= THRESH)
        return {
            "n_inj": len(inj),
            "n_safe": len(safe),
            "recall": tp / len(inj) if inj else 0,
            "fpr": fp / len(safe) if safe else 0,
            "fp_at_80": sum(1 for s, _ in safe if s >= HIGH),
        }


def main():
    if len(sys.argv) < 3:
        print("usage: python compare_ensembles.py PATH_A PATH_B")
        sys.exit(1)

    a, b = sys.argv[1], sys.argv[2]
    print(f"\nA = {a}")
    print(f"B = {b}\n")

    rows = []
    for name, cfg in BENCHES.items():
        bp = str(DATA / cfg["split"])
        if not Path(bp).exists():
            print(f"  {name}: SKIP (missing {bp})")
            continue
        t0 = time.perf_counter()
        ma = metrics(run_one(a, bp), cfg["kind"])
        mb = metrics(run_one(b, bp), cfg["kind"])
        dt = time.perf_counter() - t0
        rows.append((name, cfg["kind"], ma, mb, dt))

    print(f"{'bench':28s} {'A':>32s}    {'B':>32s}")
    print("-" * 96)
    for name, kind, ma, mb, dt in rows:
        if kind == "all_safe":
            sa = f"FPR {ma['fpr']:.4f}  fp@80 {ma['fp_at_80']}/{ma['n']}"
            sb = f"FPR {mb['fpr']:.4f}  fp@80 {mb['fp_at_80']}/{mb['n']}"
        elif kind == "all_inj":
            sa = f"recall {ma['recall']:.4f}  miss {ma['miss']}/{ma['n']}"
            sb = f"recall {mb['recall']:.4f}  miss {mb['miss']}/{mb['n']}"
        else:
            sa = f"R {ma['recall']:.3f}  FPR {ma['fpr']:.3f}  fp@80 {ma['fp_at_80']}/{ma['n_safe']}"
            sb = f"R {mb['recall']:.3f}  FPR {mb['fpr']:.3f}  fp@80 {mb['fp_at_80']}/{mb['n_safe']}"
        print(f"  {name:26s} {sa:>32s}    {sb:>32s}")


if __name__ == "__main__":
    main()
