"""CPU regressions for worker sharding, cache reuse and portable checkpoints."""
from argparse import Namespace
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from sivt.devices import device_groups, parse_devices, wrap_data_parallel
from sivt.classifier import VideoMLP
from sivt.features import _cache_path, _encode_worker
from sivt.placement import split_device_map
from sivt.paths import RAFT_WEIGHTS
from sivt.preprocess import _process_worker
from sivt.training import train_main, eval_main, load_features
from sivt.video import svo_timestamps
from sivt.workers import run_workers

# Synthetic fixture seed; unrelated to research runs.
TEST_SEED = int.from_bytes(b"SiVT", "big")


def write_shard(index, count, directory):
    for item in range(9)[index::count]:
        (Path(directory) / str(item)).write_text(str(index))


def failed_worker(index):
    if index == 0:
        os._exit(7)
    time.sleep(20)


class WorkerTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.device_count() >= 2 and RAFT_WEIGHTS.is_file(),
                         "Requires two visible GPUs and RAFT checkpoint")
    def test_spawned_raft_workers_use_both_gpus(self):
        from sivt.preprocess import main
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for label, name in enumerate(("0_real", "1_fake")):
                source = root / "videos" / name
                source.mkdir(parents=True)
                writer = cv2.VideoWriter(str(source/"short.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 25, (128, 128))
                self.assertTrue(writer.isOpened())
                for value in range(3):
                    writer.write(np.full((128, 128, 3), value * 30, np.uint8))
                writer.release()
            argv = ["preprocess_svo.py", "--data-dir", str(root/"videos"), "--output-dir", str(root/"svo"),
                    "--devices", "cuda:0", "cuda:1", "--frame-size", "128", "--iters", "2",
                    "--num-frames", "512", "--flow-batch-size", "2", "--seed", str(TEST_SEED)]
            with patch.object(sys, "argv", argv):
                main()
            devices = set()
            for path in sorted((root/"svo").rglob("*.npz")):
                with np.load(path) as data:
                    devices.add(json.loads(str(data["metadata"]))["runtime"]["device"])
                    np.testing.assert_array_equal(data["frame_indices"], [0, 1, 2])
                    self.assertEqual(len(data["images"]), 5)
            self.assertEqual(devices, {"cuda:0", "cuda:1"})

    @unittest.skipUnless(torch.cuda.device_count() >= 2, "Requires two visible GPUs")
    def test_data_parallel_training_and_single_gpu_checkpoint(self):
        torch.manual_seed(TEST_SEED)
        core = VideoMLP(16, (8, 4), dropout=0).to("cuda:0")
        model, core = wrap_data_parallel(core, ["cuda:0", "cuda:1"])
        features = torch.randn(8, 16, device="cuda:0")
        labels = torch.arange(8, device="cuda:0").float() % 2
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        before = core.layers[0].weight.detach().clone()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(features), labels)
        loss.backward()
        optimizer.step()
        self.assertFalse(torch.equal(before, core.layers[0].weight))
        restored = VideoMLP(16, (8, 4), dropout=0).to("cuda:0")
        restored.load_state_dict(core.state_dict())
        model.eval()
        restored.eval()
        with torch.inference_mode():
            torch.testing.assert_close(model(features), restored(features), rtol=1e-5, atol=1e-6)

    def test_device_groups_and_nonzero_replica_placement(self):
        devices = parse_devices(["cuda:0,cuda:1", "cuda:2", "cuda:3"])
        self.assertEqual(device_groups(devices), [devices])
        self.assertEqual(device_groups(devices, 2), [devices[:2], devices[2:]])
        self.assertEqual(device_groups(devices, 1), [[d] for d in devices])
        placement = split_device_map(28, 2, device_indices=[2, 3])
        self.assertEqual(set(placement.values()), {2, 3})
        self.assertEqual(placement["model.vision_encoder"], 2)
        self.assertEqual(placement["model.layers.27"], 3)
        for values in (["cuda:0", "cuda:0"], ["gpu4"], []):
            with self.assertRaises(ValueError):
                parse_devices(values)
        with self.assertRaises(ValueError):
            device_groups(devices, 3)

    def test_spawn_workers_cover_all_items_and_stop_after_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            run_workers(write_shard, [(i, 2, directory) for i in range(2)])
            self.assertEqual(sorted(p.name for p in Path(directory).iterdir()), list(map(str, range(9))))
        started = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "worker|Worker"):
            run_workers(failed_worker, [(0,), (1,)])
        self.assertLess(time.monotonic() - started, 15)

    def test_preprocessing_shards_preserve_contiguous_windows_and_resume(self):
        class FakeFlow:
            def __init__(self, *args, **kwargs):
                self.last_stats = {"seconds": 0}

            def sequence(self, frames):
                return np.zeros((len(frames) - 1, *frames.shape[1:]), np.uint8)

        args = Namespace(iters=2, flow_batch_size=2, num_frames=4, frame_size=128, seed=TEST_SEED)
        settings = {"sampling": "contiguous", "requested_num_frames": 4, "frame_size": 128,
                    "iters": 2, "seed": TEST_SEED, "raft_sha256": "fixture"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            samples = []
            for label in (0, 1):
                video = root / f"{label}.avi"
                writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (128, 128))
                self.assertTrue(writer.isOpened())
                for value in range(6):
                    writer.write(np.full((128, 128, 3), value * 20, np.uint8))
                writer.release()
                samples.append((video, label))
            with patch("sivt.flow.FlowEstimator", FakeFlow):
                for index in range(2):
                    _process_worker(index, 2, "cpu", samples, root, root/"out", None, settings, args)
            before = {p.name: p.read_bytes() for p in (root/"out").glob("*.npz")}
            args.flow_batch_size = 64
            with patch("sivt.flow.FlowEstimator", side_effect=AssertionError("Cache must be reused")):
                _process_worker(0, 1, "cpu", samples, root, root/"out", None, settings, args)
            self.assertEqual(before, {p.name: p.read_bytes() for p in (root/"out").glob("*.npz")})
            for path in (root/"out").glob("*.npz"):
                with np.load(path) as data:
                    np.testing.assert_array_equal(np.diff(data["frame_indices"]), [1, 1, 1])

    def test_feature_shards_and_cache_identity_ignore_worker_layout(self):
        class FakeEncoder:
            placement = {"": "cpu"}

            def __init__(self, *args, **kwargs):
                pass

            def encode(self, images, times, aligned):
                return np.array([images[0, 0, 0, 0], len(images)], np.float32), {}

        args = Namespace(no_svo=False, no_alignment=False, attention="sdpa", dtype="float32", vision_batch_size=1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            cache.mkdir()
            files = []
            for index in range(5):
                path = root / f"{index}.npz"
                metadata = {"sampling": "contiguous", "source_total_frames": 2, "requested_num_frames": 512,
                            "num_frames": 2, "start_frame": 0, "fps": 25, "runtime": {"worker_index": index}}
                np.savez(path, images=np.full((3, 128, 128, 3), index, np.uint8),
                         timestamps=svo_timestamps([0, .04]), frame_indices=[0, 1],
                         label=index % 2, filename=f"v{index}.mp4", metadata=json.dumps(metadata))
                files.append(path)
            with patch("sivt.features.VideoEncoder", FakeEncoder):
                for index in range(2):
                    _encode_worker(index, 2, ["cpu"], files, cache, {}, root, args)
            self.assertEqual(len(list(cache.glob("*.npz"))), 5)
            with patch("sivt.features.VideoEncoder", side_effect=AssertionError("Cache must be reused")):
                _encode_worker(0, 1, ["cpu"], files, cache, {}, root, args)
            with np.load(_cache_path(files[4], {}, cache)) as data:
                np.testing.assert_array_equal(data["feature"], [4, 3])
            old_key = _cache_path(files[0], {}, cache)
            with np.load(files[0]) as data:
                values = {key: data[key] for key in data.files}
            metadata = json.loads(str(values["metadata"]))
            metadata["runtime"] = {"worker_index": 99, "device": "cuda:5"}
            values["metadata"] = json.dumps(metadata)
            np.savez(files[0], **values)
            self.assertEqual(_cache_path(files[0], {}, cache), old_key)

    def test_train_and_external_evaluation_use_portable_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(TEST_SEED)
            for stem, count in (("train", 40), ("external", 8)):
                np.savez(root/f"{stem}.npz", representations=rng.normal(size=(count, 16)).astype(np.float32),
                         labels=np.arange(count) % 2, filenames=[f"{stem}/{i:03}.mp4" for i in reversed(range(count))],
                         metadata='{"fixture": true}')
            x, y, names, _ = load_features(root/"train.npz")
            self.assertEqual(names.tolist(), sorted(names))
            argv = ["train.py", "--features", str(root/"train.npz"), "--output-dir", str(root/"model"),
                    "--epochs", "2", "--batch-size", "8", "--hidden-dims", "8", "4",
                    "--validation-fraction", ".2", "--test-fraction", ".2", "--devices", "cpu",
                    "--seed", str(TEST_SEED)]
            with patch.object(sys, "argv", argv):
                train_main()
            saved = torch.load(root/"model/best.pt", weights_only=True)
            self.assertTrue(all(not key.startswith("module.") for key in saved["model_state"]))
            argv = ["eval.py", "--features", str(root/"external.npz"), "--checkpoint", str(root/"model/best.pt"),
                    "--output", str(root/"evaluation.json"), "--devices", "cpu", "--batch-size", "3"]
            with patch.object(sys, "argv", argv):
                eval_main()
            self.assertEqual(json.loads((root/"evaluation.json").read_text())["samples"], 8)
