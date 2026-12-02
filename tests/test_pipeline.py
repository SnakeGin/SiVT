"""CPU regressions for temporal ordering, RGB handling, and classifier training."""
from contextlib import redirect_stderr
from io import StringIO
import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from sivt.alignment import aligned_prompt
from sivt.classifier import VideoMLP
from sivt.paths import RAFT_WEIGHTS
from sivt.training import batches
from sivt.video import (build_svo_sequence, sample_frames, svo_timestamps,
                        sample_contiguous_frames, validate_contiguous_svo)

# Synthetic fixture seed; unrelated to research runs.
TEST_SEED = int.from_bytes(b"SiVT", "big")


class PipelineTests(unittest.TestCase):
    def test_cli_requires_a_user_seed_and_rejects_invalid_ranges(self):
        from sivt.preprocess import main as preprocess_main
        from sivt.training import train_main

        for entrypoint in (preprocess_main, train_main):
            for arguments, expected in (([], "required"),
                                        (["--seed", "-1"], "[0, 2**32)"),
                                        (["--seed", str(2**32)], "[0, 2**32)")):
                with self.subTest(entrypoint=entrypoint.__name__, arguments=arguments):
                    stderr = StringIO()
                    with patch.object(sys, "argv", ["sivt", *arguments]), redirect_stderr(stderr):
                        with self.assertRaises(SystemExit) as error:
                            entrypoint()
                    self.assertEqual(error.exception.code, 2)
                    self.assertIn(expected, stderr.getvalue())

    def test_alignment_at_original_second_boundary(self):
        frames = np.stack([np.full((128, 128, 3), v, np.uint8) for v in (10, 20, 30)])
        flows = np.stack([np.full((128, 128, 3), v, np.uint8) for v in (11, 21)])
        svo = build_svo_sequence(frames, flows)
        self.assertEqual(svo[:, 0, 0, 0].tolist(), [10, 11, 20, 21, 30])
        timestamps = svo_timestamps([0.96, 1.0, 1.04])
        text, clips = aligned_prompt(timestamps.tolist())
        self.assertEqual([c["indices"] for c in clips], [[0, 1], [2, 3, 4]])
        self.assertTrue(text.startswith("[T:0s]<image><image>,[T:1s]<image><image><image>,\n"))
        self.assertEqual(text.count("<image>"), len(svo))

    def test_decoder_preserves_rgb_and_consecutive_frame_timestamps(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "red.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (128, 128))
            self.assertTrue(writer.isOpened())
            for _ in range(10):
                writer.write(np.full((128, 128, 3), (0, 0, 250), np.uint8))
            writer.release()
            rgb, times, start, fps = sample_frames(path, 3, 128, start_frame=2)
        self.assertEqual(start, 2)
        np.testing.assert_allclose(times, [2/25, 3/25, 4/25])
        self.assertEqual(fps, 25)
        self.assertGreater(int(rgb[0, 0, 0, 0]), 240)
        self.assertLess(int(rgb[0, 0, 0, 2]), 10)

    def test_batches_keep_every_sample_with_no_singleton(self):
        for length in (2, 4, 5, 8, 9, 13):
            result = batches(torch.arange(length), 4)
            self.assertTrue(all(len(batch) > 1 for batch in result))
            torch.testing.assert_close(torch.cat(result), torch.arange(length))

    def test_contiguous_sampling_and_short_video_kept_whole(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "indexed.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (128, 128))
            self.assertTrue(writer.isOpened())
            for index in range(10):
                writer.write(np.full((128, 128, 3), (0, 0, index * 20), np.uint8))
            writer.release()
            with self.assertRaisesRegex(ValueError, "seed or start_frame"):
                sample_contiguous_frames(path, 4, 128)
            rgb, times, indices, total, fps = sample_contiguous_frames(path, 4, 128, seed=TEST_SEED)
            self.assertEqual(total, 10)
            self.assertEqual(len(rgb), 4)
            np.testing.assert_array_equal(np.diff(indices), np.ones(3, dtype=np.int64))
            np.testing.assert_allclose(times, indices / fps)
            np.testing.assert_allclose(rgb[:, :, :, 0].mean(axis=(1, 2)), indices * 20, atol=3)
            _, _, repeated, _, _ = sample_contiguous_frames(path, 4, 128, seed=TEST_SEED)
            np.testing.assert_array_equal(indices, repeated)
            whole, whole_times, whole_indices, _, _ = sample_contiguous_frames(path, 512, 128)
            self.assertEqual(len(whole), 10)
            np.testing.assert_array_equal(whole_indices, np.arange(10))
            np.testing.assert_allclose(whole_times, np.arange(10) / 25)

    def test_rejects_skipped_original_frames_and_missing_flow(self):
        metadata = {"sampling": "contiguous", "source_total_frames": 20,
                    "requested_num_frames": 4, "num_frames": 4, "start_frame": 5, "fps": 25}
        indices = np.arange(5, 9)
        images = np.zeros((7, 128, 128, 3), np.uint8)
        times = svo_timestamps(indices / 25)
        validate_contiguous_svo(images, times, indices, metadata)
        with self.assertRaises(ValueError):
            validate_contiguous_svo(images, times, np.array([5, 6, 8, 9]), metadata)
        with self.assertRaises(ValueError):
            validate_contiguous_svo(images[:-1], times, indices, metadata)
        with self.assertRaises(ValueError):
            validate_contiguous_svo(images, times, indices, {**metadata, "sampling": "uniform"})

    def test_classifier_updates_and_single_example_evaluation(self):
        torch.manual_seed(TEST_SEED)
        model = VideoMLP(16, (8, 4), dropout=0)
        features = torch.randn(6, 16)
        target = torch.tensor([0., 1., 0., 1., 0., 1.])
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        before = model.layers[0].weight.detach().clone()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(features), target)
        loss.backward()
        optimizer.step()
        self.assertFalse(torch.equal(before, model.layers[0].weight))
        model.eval()
        self.assertEqual(model(features[:1]).shape, (1,))

    def test_default_classifier_matches_2p1m_and_saved_structure(self):
        from io import BytesIO
        model = VideoMLP(3584)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 2100737)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        features = torch.randn(3, 3584)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(features), torch.tensor([0., 1., 0.]))
        loss.backward()
        optimizer.step()
        model.eval()
        payload = BytesIO()
        torch.save({"config": {"input_dim": 3584, "hidden_dims": [512, 512]}, "state": model.state_dict()}, payload)
        payload.seek(0)
        restored = torch.load(payload, weights_only=True)
        loaded = VideoMLP(**restored["config"]).eval()
        loaded.load_state_dict(restored["state"])
        torch.testing.assert_close(loaded(features), model(features))

    @unittest.skipUnless(RAFT_WEIGHTS.is_file(), "Download RAFT checkpoint first")
    def test_actual_raft_checkpoint_on_identical_frames(self):
        from sivt.flow import FlowEstimator
        estimator = FlowEstimator(device="cpu", iters=2)
        image = np.zeros((128, 128, 3), dtype=np.uint8)
        flow_rgb = estimator(image, image)
        self.assertEqual(flow_rgb.shape, image.shape)
        self.assertEqual(flow_rgb.dtype, np.uint8)
        self.assertTrue(np.isfinite(flow_rgb).all())


if __name__ == "__main__":
    unittest.main()
