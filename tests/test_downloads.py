"""Offline checks for model download integrity."""
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DownloadTests(unittest.TestCase):
    def test_download_verification_detects_same_size_corruption(self):
        downloader = script("download_model")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights"
            content = b"model fixture"
            path.write_bytes(content)
            entry = {"size": len(content), "lfs": {"oid": hashlib.sha256(content).hexdigest()}}
            self.assertTrue(downloader.valid_file(path, entry))
            path.write_bytes(b"x" * len(content))
            self.assertFalse(downloader.valid_file(path, entry))
