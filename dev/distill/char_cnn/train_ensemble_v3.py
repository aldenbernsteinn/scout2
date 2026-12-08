"""Train 10-member ensemble on teacher_labels_v3.jsonl
(teacher_labels_multi + v3 augmentation: context-anomaly + hard-negative
imperatives + encoded payloads).

Re-uses train_aug.py's training loop; only LABELS path is overridden.
Outputs go to trained_ensemble_v3/.
"""
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parent
SEEDS = [11, 23, 37, 49, 61, 73, 79, 83, 89, 97]
V3_LABELS = ROOT.parent.parent / "distill" / "teacher_labels_v3.jsonl"


def main():
    out_dir = ROOT / "trained_ensemble_v3"
    out_dir.mkdir(exist_ok=True)
    sys.path.insert(0, str(ROOT))

    for i, seed in enumerate(SEEDS):
        print(f"\n{'='*60}\nMember {i+1}/{len(SEEDS)} seed={seed}\n{'='*60}")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if "train_aug" in sys.modules:
            del sys.modules["train_aug"]
        import train_aug

        train_aug.LABELS = V3_LABELS
        train_aug.main()

        src = ROOT / "trained" / "char_cnn.npz"
        dst = out_dir / f"member_{i}.npz"
        if dst.exists():
            dst.unlink()
        src.rename(dst)
        print(f"  saved -> {dst}")


if __name__ == "__main__":
    main()
