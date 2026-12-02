import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets"
MODEL = ROOT / "models/VideoLLaMA3-7B"
RAFT_WEIGHTS = ROOT / "models/raft/raft-things.pth"
OUTPUTS = ROOT / "outputs"
SVO = OUTPUTS / "svo-contiguous512"
FEATURES = OUTPUTS / "features/aligned-contiguous512.npz"
TRAINING = OUTPUTS / "training-contiguous512-mlp2p1m"
os.environ.setdefault("HF_HOME", str(ROOT / ".runtime/huggingface"))
os.environ.setdefault("HF_MODULES_CACHE", str(ROOT / ".runtime/huggingface/modules"))


def project_path(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()
