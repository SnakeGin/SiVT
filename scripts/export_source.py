#!/usr/bin/env python3
"""Export a source-only ZIP and optional directory from an explicit allowlist."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    ".gitignore", "README.md", "REPRODUCTION_GUIDE.md", "THIRD_PARTY_NOTICES.md", "LICENSE",
    "pyproject.toml", "requirements.txt", "preprocess_svo.py", "extract_features.py",
    "train.py", "eval.py", "Raft/LICENSE", "assets/videollama3-manifest.json",
    "scripts/install_env.sh", "scripts/download_model.py", "scripts/check_setup.py",
    "scripts/export_source.py", "pic/framework.png",
)


def source_files(root):
    files = [root / relative for relative in FILES]
    for folder in ("src/sivt", "tests", "Raft"):
        files.extend(path for path in (root / folder).rglob("*.py")
                     if "__pycache__" not in path.parts)
    for path in files:
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing source file or unsupported symlink: {path}")
    return sorted(set(files), key=lambda path: path.relative_to(root).as_posix())


def export(root, output, directory=None):
    root, output = Path(root).resolve(), Path(output).resolve()
    if directory is not None:
        directory = Path(directory).resolve()
        if directory.exists():
            raise FileExistsError(f"Release directory already exists: {directory}; select a new path")
        if directory == root or root.is_relative_to(directory):
            raise ValueError("The release directory cannot contain the source project")
        if output.is_relative_to(directory):
            raise ValueError("Keep the ZIP outside the release directory")
    files = source_files(root)
    contents = {path.relative_to(root).as_posix(): path.read_bytes() for path in files}
    manifest = {name: hashlib.sha256(content).hexdigest() for name, content in contents.items()}
    contents["SOURCE_MANIFEST.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for name, content in contents.items():
            # Fixed ZIP timestamps and modes keep repeated exports byte-identical.
            entry = ZipInfo("sivt/" + name, date_time=(2020, 1, 1, 0, 0, 0))
            entry.compress_type = ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, content)
    checksum = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(output.suffix + ".sha256").write_text(f"{checksum}  {output.name}\n")
    if directory is not None:
        directory.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{directory.name}-", dir=directory.parent))
        try:
            for name, content in contents.items():
                destination = staging / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(content)
            staging.rename(directory)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    return len(files), checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist/sivt-source.zip")
    parser.add_argument("--directory", type=Path, help="Also create an unpacked release in a new directory")
    args = parser.parse_args()
    count, checksum = export(ROOT, args.output.resolve(), args.directory)
    print(f"Exported {count} source files: {args.output.resolve()}\nSHA256: {checksum}")
    if args.directory is not None:
        print(f"Release directory: {args.directory.resolve()}")


if __name__ == "__main__":
    main()
