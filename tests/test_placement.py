import json
import unittest

from sivt.paths import MODEL
from sivt.placement import split_device_map


class PlacementTests(unittest.TestCase):
    @unittest.skipUnless((MODEL / "model.safetensors.index.json").exists(), "Download model assets first")
    def test_two_and_three_gpu_maps_cover_every_real_7b_weight(self):
        config = json.loads((MODEL / "config.json").read_text())
        weights = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
        for devices in (2, 3):
            with self.subTest(devices=devices):
                placement = split_device_map(config["num_hidden_layers"], devices)
                for name in weights:
                    matches = [module for module in placement if name == module or name.startswith(module + ".")]
                    self.assertEqual(len(matches), 1, name)
                self.assertEqual({placement[f"model.layers.{i}"] for i in range(config["num_hidden_layers"])}, set(range(devices)))
                self.assertEqual(placement["model.vision_encoder"], placement["model.embed_tokens"])
                self.assertEqual(placement["model.norm"], placement["lm_head"])

    def test_rejects_invalid_device_counts(self):
        for devices in (0, 1, 29):
            with self.assertRaises(ValueError):
                split_device_map(28, devices)
