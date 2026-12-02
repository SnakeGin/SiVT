#!/usr/bin/env python3
"""Cache contiguous RGB frames and adjacent optical flow, optionally across GPUs."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from sivt.preprocess import main

if __name__ == "__main__":
    main()
