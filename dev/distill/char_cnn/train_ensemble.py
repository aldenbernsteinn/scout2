"""Train an ensemble of 5 char-CNN models with different seeds.
Average their final logits → variance reduction → better gandalf.

Each individual model is the v1 architecture (65 KB JSON).
Ensemble ships as 5 × 65 KB = ~325 KB total.
"""
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parent
TRAIN_SCRIPT = ROOT / "train.py"

N_ENSEMBLE = 5
SEEDS = [11, 23, 37, 49, 61]


def main():
    out_dir = ROOT / "trained_ensemble"
    out_dir.mkdir(exist_ok=True)

    # Re-use train.py's logic by importing its symbols and overriding seed.
    # Simpler: just import its main and run it 5 times with different seeds.
    sys.path.insert(0, str(ROOT))

    for i, seed in enumerate(SEEDS):
        print(f"\n{'='*60}")
        print(f"Training member {i+1}/{N_ENSEMBLE} with seed {seed}")
        print(f"{'='*60}")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        # Run train.py's main
        import train
        # nasty: train.py's main writes char_cnn.npz unconditionally — we'll
        # rename after each run so it doesn't get overwritten.
        train.main()
        src = ROOT / "trained" / "char_cnn.npz"
        dst = out_dir / f"member_{i}.npz"
        if dst.exists(): dst.unlink()
        src.rename(dst)
        print(f"  saved -> {dst}")

        # reset module so the next iteration sees a fresh import (different seed)
        del sys.modules["train"]


if __name__ == "__main__":
    main()
