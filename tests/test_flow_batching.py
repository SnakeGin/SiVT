"""Check batched flow against the unoptimized recurrent reference and OOM retry."""
from unittest.mock import patch
import unittest

import numpy as np
import torch

from sivt.flow import FlowEstimator
from sivt.paths import RAFT_WEIGHTS

# Synthetic fixture seed; unrelated to research runs.
TEST_SEED = int.from_bytes(b"SiVT", "big")


class FlowBatchTests(unittest.TestCase):
    @unittest.skipUnless(RAFT_WEIGHTS.is_file(), "Download RAFT checkpoint first")
    def test_batch_matches_single_pairs_and_final_full_prediction(self):
        from Raft.core.utils.utils import InputPadder
        from Raft.core.utils.flow_viz import flow_to_image
        estimator = FlowEstimator(device="cpu", iters=3, batch_size=2)
        rng = np.random.default_rng(TEST_SEED)
        frame = rng.integers(0, 256, (130, 134, 3), dtype=np.uint8)
        frames = np.stack([np.roll(frame, shift=i, axis=1) for i in range(4)])
        tensors = estimator._to_tensor(frames)
        with torch.inference_mode():
            batched = estimator._predict(tensors[:-1], tensors[1:])
            single = torch.cat([estimator._predict(tensors[i:i+1], tensors[i+1:i+2]) for i in range(3)])
            padder = InputPadder(tensors[:-1].shape)
            first, second = padder.pad(tensors[:-1], tensors[1:])
            reference = estimator.model(first, second, iters=3, test_mode=False)[-1]
            reference = padder.unpad(reference)
        torch.testing.assert_close(batched, reference, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(batched, single, rtol=1e-3, atol=1e-3)
        result = estimator.sequence(frames)
        expected = np.stack([flow_to_image(field) for field in single.permute(0, 2, 3, 1).numpy()])
        np.testing.assert_allclose(result.astype(float), expected.astype(float), rtol=0, atol=2)
        self.assertEqual(result.shape, (3, 130, 134, 3))
        self.assertEqual(estimator.last_stats["pairs"], 3)
        self.assertEqual(estimator.last_stats["largest_batch"], 2)

    def test_oom_retries_same_pairs_without_dropping_or_reordering(self):
        from Raft.core.utils.flow_viz import flow_to_image
        estimator = object.__new__(FlowEstimator)
        estimator.device = torch.device("cpu")
        estimator.batch_size = estimator.effective_batch_size = 4
        estimator.last_stats = {}
        frames = np.stack([np.full((8, 8, 3), i + 1, dtype=np.uint8) for i in range(6)])
        seen = []

        def limited_batch(first, second):
            if len(first) > 2:
                raise torch.cuda.OutOfMemoryError("Simulated allocation limit")
            seen.extend(zip(first[:, 0, 0, 0].tolist(), second[:, 0, 0, 0].tolist()))
            return torch.stack((first[:, 0], second[:, 0]), dim=1)

        estimator._predict = limited_batch
        with patch("torch.cuda.empty_cache"):
            result = estimator.sequence(frames)
        self.assertEqual(seen, [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6)])
        expected = np.stack([flow_to_image(np.stack((a[:, :, 0], b[:, :, 0]), axis=-1).astype(np.float32))
                             for a, b in zip(frames[:-1], frames[1:])])
        np.testing.assert_array_equal(result, expected)
        self.assertEqual(estimator.effective_batch_size, 2)
