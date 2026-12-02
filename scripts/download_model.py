#!/usr/bin/env python3
"""Download pinned VideoLLaMA3 and/or RAFT weights with resumable curl transfers."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from urllib.parse import quote
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "assets/videollama3-manifest.json"
RAFT_URL = "https://dl.dropboxusercontent.com/s/4j4z58wuv8o0mfz/models.zip"
RAFT_SHA256 = "fcfa4125d6418f4de95d84aec20a3c5f4e205101715a79f193243c186ac9a7e1"


def curl(url, destination):
    subprocess.run([
        "curl", "--http1.1", "--fail", "--location", "--silent", "--show-error",
        "--retry", "8", "--retry-delay", "3", "--retry-all-errors",
        "--connect-timeout", "30", "--speed-limit", "1024", "--speed-time", "120",
        "--continue-at", "-", "--output", str(destination), url,
    ], check=True)


def digest(path, entry):
    """Compare a Hugging Face LFS SHA256 or ordinary Git blob SHA1."""
    if entry.get("lfs"):
        hasher, expected = hashlib.sha256(), entry["lfs"]["oid"]
    else:
        hasher, expected = hashlib.sha1(), entry["oid"]
        hasher.update(f"blob {entry['size']}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest() == expected


def valid_file(path, entry):
    return path.is_file() and path.stat().st_size == entry["size"] and digest(path, entry)


def download(entry, target, snapshot):
    relative = Path(entry["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe repository path: {relative}")
    path = target / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not valid_file(path, entry):
            raise RuntimeError(f"Existing file failed verification: {path}")
        print(f"Verified {relative}", flush=True)
        return
    partial = path.with_name(path.name + ".partial")
    if not valid_file(partial, entry):
        print(f"Downloading {relative} ({entry['size'] / 1e9:.3f} GB)", flush=True)
        repo, revision = snapshot["repo_id"], snapshot["revision"]
        curl(f"https://huggingface.co/{repo}/resolve/{revision}/{quote(entry['path'])}", partial)
    if not valid_file(partial, entry):
        raise RuntimeError(f"Size/hash mismatch: {partial}; remove this partial file and retry")
    partial.replace(path)
    print(f"Verified {relative}", flush=True)


def download_videollama(target, manifest, workers, verify_only):
    snapshot = json.loads(manifest.read_text())
    entries = snapshot["files"]
    if verify_only:
        failures = [e["path"] for e in entries if not valid_file(target / e["path"], e)]
        if failures:
            raise RuntimeError("Missing/invalid model files: " + ", ".join(failures))
        local = target / "download-manifest.json"
        if not local.is_file() or json.loads(local.read_text()) != snapshot:
            raise RuntimeError("Model manifest differs from the pinned snapshot; rerun without --verify-only")
    else:
        target.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(download, entry, target, snapshot) for entry in entries]
            for future in as_completed(futures):
                future.result()
        (target / "download-manifest.json").write_text(json.dumps(snapshot, indent=2) + "\n")
    print(f"VideoLLaMA3: {len(entries)} files verified in {target}", flush=True)


def raft_valid(path):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        hasher = hashlib.sha256()
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest() == RAFT_SHA256


def download_raft(target, verify_only):
    if raft_valid(target):
        print(f"RAFT: verified {target}", flush=True)
        return
    if verify_only or target.exists():
        raise RuntimeError(f"Missing/invalid RAFT checkpoint: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    archive = target.parent / "official-models.zip.partial"
    curl(RAFT_URL, archive)
    partial = target.with_suffix(".pth.partial")
    # Extract only the required checkpoint, never arbitrary archive paths.
    with ZipFile(archive) as bundle, bundle.open("models/raft-things.pth") as source:
        with partial.open("wb") as output:
            shutil.copyfileobj(source, output)
    if not raft_valid(partial):
        raise RuntimeError(f"RAFT checksum mismatch: {partial}")
    partial.replace(target)
    archive.unlink()
    print(f"RAFT: verified {target}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component", choices=("all", "videollama3", "raft"), default="all")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/VideoLLaMA3-7B")
    parser.add_argument("--raft-weights", type=Path, default=ROOT / "models/raft/raft-things.pth")
    parser.add_argument("--manifest", type=Path, default=MANIFEST,
                        help="Snapshot manifest containing repository, revision, sizes and hashes")
    parser.add_argument("--workers", type=int, default=4, help="Parallel model-file downloads")
    parser.add_argument("--verify-only", action="store_true", help="Verify full hashes without network access")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.component in ("all", "videollama3"):
        download_videollama(args.model_dir.resolve(), args.manifest.resolve(), args.workers, args.verify_only)
    if args.component in ("all", "raft"):
        download_raft(args.raft_weights.resolve(), args.verify_only)


if __name__ == "__main__":
    main()
