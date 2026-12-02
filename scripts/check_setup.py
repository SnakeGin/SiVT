#!/usr/bin/env python3
"""Check dependencies, local assets, sample counts and CUDA without loading 7B weights."""
import argparse
import importlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="datasets", help="Video root containing 0_real/ and 1_fake/")
    args = parser.parse_args()
    results = {"python": sys.version, "executable": sys.executable, "project": str(ROOT)}
    failures = []
    for module in ("torch", "torchvision", "transformers", "accelerate", "numpy", "cv2", "PIL",
                   "decord", "ffmpeg", "imageio", "einops", "sklearn", "scipy", "safetensors"):
        try:
            imported = importlib.import_module(module)
            results[module] = getattr(imported, "__version__", "available")
        except Exception as error:
            failures.append(f"{module}: {error}")
    if "torch" in results:
        import torch
        results["cuda_available"] = torch.cuda.is_available()
        results["torch_cuda"] = torch.version.cuda
        results["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if not results["cuda_available"]:
            failures.append("CUDA unavailable; run nvidia-smi on the allocated GPU host")
    from sivt.paths import MODEL, RAFT_WEIGHTS, project_path
    results["raft_weights"] = str(RAFT_WEIGHTS)
    if not RAFT_WEIGHTS.is_file():
        failures.append("Missing RAFT checkpoint")
    manifest = MODEL / "download-manifest.json"
    if manifest.is_file():
        files = json.loads(manifest.read_text())["files"]
        missing = [f["path"] for f in files if not (MODEL / f["path"]).is_file()
                   or (MODEL / f["path"]).stat().st_size != f["size"]]
        results["model_missing_or_wrong_size"] = missing
        if missing:
            failures.append("Model download incomplete; run scripts/download_model.py")
    else:
        failures.append("Missing model download manifest")
    data_root = project_path(args.data_dir)
    video_extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv"}
    results["data_dir"] = str(data_root)
    results["videos"] = {
        name: sum(path.is_file() and path.suffix.lower() in video_extensions
                  for path in (data_root / name).rglob("*"))
        for name in ("0_real", "1_fake")
    }
    try:
        subprocess.run(["ffprobe", "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    except (OSError, subprocess.CalledProcessError):
        failures.append("ffprobe is not on PATH; activate the Conda environment")
    results["failures"] = failures
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
