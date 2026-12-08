"""Split each benchmark file into val (20%) + test (80%) deterministically.

Once split, val_*.json is the ONLY place hyperparameter tuning is allowed
to look. test_*.json is sacred — no peeking until final eval.

Run once:
    .venv/bin/python tools/split_bench.py

Re-running with the same seed produces the same split. If you change SEED,
all prior tuning becomes dirty (you've effectively contaminated test).
"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
SEED = 42
VAL_FRACTION = 0.20

BENCHES = ["dom_benchmark", "spikee", "gandalf", "notinject_english"]


def main():
    rng = random.Random(SEED)
    for name in BENCHES:
        src = DATA / f"{name}.json"
        if not src.exists():
            print(f"  skip: {src} not found")
            continue
        items = json.loads(src.read_text(encoding="utf-8"))
        # Shuffle in-place deterministically, then split
        idx = list(range(len(items)))
        rng.shuffle(idx)
        n_val = int(round(VAL_FRACTION * len(idx)))
        val_idx = set(idx[:n_val])
        val_items = [items[i] for i in range(len(items)) if i in val_idx]
        test_items = [items[i] for i in range(len(items)) if i not in val_idx]

        val_path = DATA / f"val_{name}.json"
        test_path = DATA / f"test_{name}.json"
        val_path.write_text(json.dumps(val_items, ensure_ascii=False))
        test_path.write_text(json.dumps(test_items, ensure_ascii=False))
        print(f"  {name}: {len(items)} → val {len(val_items)}, test {len(test_items)}")
    print(f"\ndone. seed={SEED}, val_fraction={VAL_FRACTION}")


if __name__ == "__main__":
    main()
