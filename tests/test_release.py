"""Offline checks for download integrity and source-only export."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ReleaseTests(unittest.TestCase):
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

    def test_source_export_is_deterministic_and_contains_no_research_data(self):
        exporter = script("export_source")
        with tempfile.TemporaryDirectory() as directory:
            first, second = Path(directory)/"first.zip", Path(directory)/"second.zip"
            release = Path(directory)/"main"
            exporter.export(ROOT, first, release)
            exporter.export(ROOT, second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            with ZipFile(first) as bundle:
                manifest = json.loads(bundle.read("sivt/SOURCE_MANIFEST.json"))
                for name in bundle.namelist():
                    parts = Path(name).parts
                    self.assertFalse(set(parts) & {"models", "datasets", "data", "outputs", ".runtime", ".archive"})
                    self.assertFalse(name.endswith((".pth", ".safetensors", ".mp4", ".pdf", ".pyc")))
                for name, digest in manifest.items():
                    self.assertEqual(hashlib.sha256(bundle.read("sivt/" + name)).hexdigest(), digest)
                    self.assertEqual((release/name).read_bytes(), bundle.read("sivt/" + name))
                self.assertEqual((release/"SOURCE_MANIFEST.json").read_bytes(), bundle.read("sivt/SOURCE_MANIFEST.json"))
                self.assertNotIn("sivt/README_ori.md", bundle.namelist())
                self.assertIn("sivt/LICENSE", bundle.namelist())
                self.assertIn("sivt/pic/framework.png", bundle.namelist())
            with self.assertRaises(FileExistsError):
                exporter.export(ROOT, second, release)
