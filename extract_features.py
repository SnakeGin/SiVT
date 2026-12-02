#!/usr/bin/env python3
"""Extract frozen VideoLLaMA3 features with model sharding and/or replicas."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from sivt.features import main

if __name__ == "__main__":
    main()
