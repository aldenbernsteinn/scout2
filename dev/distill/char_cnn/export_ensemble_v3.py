"""Export the v3 ensemble to char_cnn_ensemble_v3.json.

Wrapper around export_ensemble.py with paths overridden — keeps the
working artifact (char_cnn_ensemble.json = v2) untouched until we
decide to swap.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import export_ensemble  # noqa: E402

export_ensemble.ENSEMBLE_DIR = ROOT / "trained_ensemble_v3"
export_ensemble.OUT_PATH = ROOT / "char_cnn_ensemble_v3.json"

if __name__ == "__main__":
    export_ensemble.main()
