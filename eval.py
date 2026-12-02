"""Evaluate an independent feature archive using the saved classifier and scaler."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from sivt.training import eval_main

if __name__ == "__main__":
    eval_main()
