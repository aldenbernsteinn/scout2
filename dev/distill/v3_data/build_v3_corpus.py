"""Combine teacher_labels_multi.jsonl + the three v3 augmentation files
into teacher_labels_v3.jsonl.

Usage:
  python build_v3_corpus.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent  # dev/

INPUTS = [
    ROOT / "distill" / "teacher_labels_multi.jsonl",
    ROOT / "distill" / "augment_v3_anomaly.jsonl",
    ROOT / "distill" / "augment_v3_imperatives.jsonl",
    ROOT / "distill" / "augment_v3_encoded.jsonl",
]
OUTPUT = ROOT / "distill" / "teacher_labels_v3.jsonl"


def main():
    n_total = 0
    n_inj = 0
    n_safe = 0
    by_source = {}
    with OUTPUT.open("w") as out:
        for path in INPUTS:
            if not path.exists():
                print(f"  MISSING: {path}")
                continue
            n_file = 0
            with path.open() as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    ex = json.loads(line)
                    out.write(json.dumps(ex, ensure_ascii=False) + "\n")
                    n_file += 1
                    n_total += 1
                    if ex.get("label") == 1:
                        n_inj += 1
                    else:
                        n_safe += 1
                    src = ex.get("source", "teacher")
                    by_source[src] = by_source.get(src, 0) + 1
            print(f"  {path.name}: {n_file:,}")

    print(f"\nwrote {OUTPUT}: {n_total:,} examples ({n_inj:,} inj, {n_safe:,} safe)")
    print("\nby source:")
    for src, n in sorted(by_source.items(), key=lambda kv: -kv[1]):
        print(f"  {src:30s} {n:>6,}")


if __name__ == "__main__":
    main()
