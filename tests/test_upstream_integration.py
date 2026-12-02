"""Check the actual HF processor and a tiny randomly initialized upstream model.

Requires the downloaded code/tokenizer, but never loads the 7B weight shards.
"""
import os
import json
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from sivt.paths import MODEL

# Synthetic fixture seed; unrelated to research runs.
TEST_SEED = int.from_bytes(b"SiVT", "big")

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


@contextmanager
def strict_fp32_reference():
    """Use matching IEEE FP32/math kernels only within numerical GPU tests."""
    from torch.nn.attention import sdpa_kernel, SDPBackend
    previous_precision = torch.get_float32_matmul_precision()
    previous_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        with sdpa_kernel(SDPBackend.MATH):
            yield
    finally:
        torch.set_float32_matmul_precision(previous_precision)
        torch.backends.cudnn.allow_tf32 = previous_cudnn_tf32


@unittest.skipUnless((MODEL / "processing_videollama3.py").exists(), "Download model assets first")
class UpstreamTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.device_count() >= 2, "Requires two visible GPUs")
    def test_spawned_replicas_build_one_complete_feature_archive(self):
        from sivt import features
        from sivt.video import svo_timestamps
        model, _ = self.tiny_model()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_dir = root / "tiny-model"
            model_dir.mkdir()
            for path in MODEL.iterdir():
                if path.suffix in {".py", ".json", ".txt", ".model"} and path.name != "model.safetensors.index.json":
                    shutil.copy2(path, model_dir / path.name)
            model.save_pretrained(model_dir)
            files = []
            for index in range(4):
                path = root / "svo" / f"{index}.npz"
                path.parent.mkdir(exist_ok=True)
                metadata = {"sampling": "contiguous", "source_total_frames": 2,
                            "requested_num_frames": 512, "num_frames": 2, "start_frame": 0,
                            "fps": 25, "frame_size": 128, "iters": 2, "seed": TEST_SEED, "raft_sha256": "fixture"}
                np.savez(path, images=np.full((3, 128, 128, 3), index * 50, np.uint8),
                         timestamps=svo_timestamps([0, .04]), frame_indices=[0, 1],
                         label=index % 2, filename=f"video-{index}.mp4", metadata=json.dumps(metadata))
                files.append(path)
            output = root / "features.npz"
            argv = ["extract_features.py", "--model-dir", str(model_dir), "--svo-dir", str(root/"svo"),
                    "--output", str(output), "--devices", "cuda:0", "cuda:1", "--gpus-per-model", "1",
                    "--dtype", "float32", "--vision-batch-size", "1"]
            with patch.object(sys, "argv", argv):
                features.main()
            with np.load(output) as data:
                self.assertEqual(data["representations"].shape, (4, 32))
                self.assertTrue(np.isfinite(data["representations"]).all())
                self.assertEqual(data["filenames"].tolist(), [f"video-{i}.mp4" for i in range(4)])
                self.assertEqual(data["labels"].tolist(), [0, 1, 0, 1])
            placements = json.loads(output.with_suffix(".device-map.json").read_text())["replicas"]
            self.assertEqual([row["devices"] for row in placements], [["cuda:0"], ["cuda:1"]])

    def test_reference_precision_settings_are_restored(self):
        def backend_state():
            return (torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32,
                    torch.backends.cuda.flash_sdp_enabled(), torch.backends.cuda.mem_efficient_sdp_enabled(),
                    torch.backends.cuda.math_sdp_enabled(), torch.backends.cuda.cudnn_sdp_enabled())
        before = backend_state()
        with self.assertRaisesRegex(RuntimeError, "reference cleanup"):
            with strict_fp32_reference():
                tensor = torch.ones(1, 1, 2, 4)
                result = torch.nn.functional.scaled_dot_product_attention(tensor, tensor, tensor)
                self.assertTrue(torch.isfinite(result).all())
                raise RuntimeError("reference cleanup")
        self.assertEqual(backend_state(), before)

    @staticmethod
    def tiny_model(num_layers=2):
        from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor
        processor = AutoProcessor.from_pretrained(str(MODEL), trust_remote_code=True, local_files_only=True)
        config = AutoConfig.from_pretrained(str(MODEL), trust_remote_code=True, local_files_only=True)
        config.hidden_size = 32
        config.intermediate_size = 64
        config.num_attention_heads = 4
        config.num_key_value_heads = 2
        config.num_hidden_layers = num_layers
        vision = config.vision_encoder_config
        vision.hidden_size = 32
        vision.intermediate_size = 64
        vision.num_attention_heads = 4
        vision.num_hidden_layers = 1
        config.use_token_compression = False
        torch.manual_seed(TEST_SEED)
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True, attn_implementation="sdpa")
        model.eval().requires_grad_(False)
        return model, processor

    def test_visual_placeholder_count_and_last_token_against_reference(self):
        from sivt.alignment import build_inputs
        from sivt.features import VideoEncoder
        from accelerate import dispatch_model
        from sivt.placement import split_device_map
        model, processor = self.tiny_model()
        # Exercise Accelerate's module hooks even on a CPU-only development host.
        placement = {key: "cpu" for key in split_device_map(2, 2)}
        model = dispatch_model(model, device_map=placement, force_hooks=True)
        images = np.zeros((3, 128, 128, 3), dtype=np.uint8)
        times = [0.96, 0.96, 1.0]
        inputs, _ = build_inputs(processor, images, times)
        num_visual = int((inputs["grid_sizes"].prod(dim=1) / inputs["merge_sizes"] ** 2).sum())
        self.assertEqual(int((inputs["input_ids"] == processor.image_token_id).sum()), num_visual)
        encoder = object.__new__(VideoEncoder)
        encoder.model, encoder.processor = model, processor
        encoder.device, encoder.dtype = "cpu", torch.float32
        encoder.vision_batch_size = 1
        feature, trace = encoder.encode(images, times)
        self.assertEqual(trace["vision_batches"], 3)
        with torch.inference_mode():
            output = model(**inputs, output_hidden_states=True, use_cache=False, num_logits_to_keep=1)
        np.testing.assert_allclose(feature, output.hidden_states[-1][0, -1].numpy(), rtol=1e-5, atol=1e-6)

    def test_512_frame_svo_fits_one_context_without_truncation(self):
        from transformers import AutoProcessor
        from sivt.alignment import build_inputs
        from sivt.video import svo_timestamps
        processor = AutoProcessor.from_pretrained(str(MODEL), trust_remote_code=True, local_files_only=True)
        images = np.zeros((1023, 224, 224, 3), dtype=np.uint8)
        times = svo_timestamps(np.arange(512) / 30)
        inputs, trace = build_inputs(processor, images, times)
        self.assertEqual(trace["visual_elements"], 1023)
        self.assertEqual(len(inputs["grid_sizes"]), 1023)
        visual_tokens = int((inputs["input_ids"] == processor.image_token_id).sum())
        self.assertEqual(visual_tokens, 1023 * 16)
        self.assertLess(inputs["input_ids"].shape[1], 32768)
        self.assertEqual(inputs["attention_mask"].sum(), inputs["input_ids"].numel())

    def test_feature_cli_accepts_different_short_video_lengths(self):
        from sivt import features
        from sivt.video import svo_timestamps
        model, processor = self.tiny_model()
        encoder = object.__new__(features.VideoEncoder)
        encoder.model, encoder.processor = model, processor
        encoder.device, encoder.dtype = "cpu", torch.float32
        encoder.vision_batch_size, encoder.placement = 1, {"": "cpu"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for label, count in enumerate((2, 3)):
                source = root / "svo" / ("0_real" if label == 0 else "1_fake")
                source.mkdir(parents=True)
                metadata = {"sampling": "contiguous", "source_total_frames": count,
                            "requested_num_frames": 512, "num_frames": count, "start_frame": 0,
                            "fps": 25, "frame_size": 128, "iters": 2, "seed": TEST_SEED, "raft_sha256": "fixture"}
                np.savez(source / "video.npz", images=np.zeros((2*count-1,128,128,3),np.uint8),
                         timestamps=svo_timestamps(np.arange(count)/25), frame_indices=np.arange(count),
                         label=label, filename=f"{source.name}/video.mp4", metadata=json.dumps(metadata))
            output = root / "features.npz"
            argv = ["extract_features.py", "--svo-dir", str(root/"svo"), "--output", str(output),
                    "--device", "cpu", "--dtype", "float32", "--vision-batch-size", "1"]
            with patch.object(sys, "argv", argv), patch.object(features, "VideoEncoder", return_value=encoder):
                features.main()
            with np.load(output) as data:
                self.assertEqual(data["representations"].shape, (2, 32))
                settings = json.loads(str(data["metadata"]))
                self.assertEqual(settings["preprocessing"]["requested_num_frames"], 512)
            traces = json.loads(output.with_suffix(".trace.json").read_text())
            self.assertEqual([row["frame_indices"] for row in traces], [[0,1], [0,1,2]])
            self.assertEqual([row["vision_batches"] for row in traces], [3,5])

    def assert_split_feature_matches_single_gpu_reference(self, devices):
        from accelerate import dispatch_model
        from sivt.alignment import build_inputs
        from sivt.features import VideoEncoder
        from sivt.placement import split_device_map
        # CPU and CUDA SDPA/convolution implementations need not produce identical
        # FP32 results. Isolate placement correctness using a single-CUDA baseline
        # with the same precision policy and attention backend as the split run.
        with strict_fp32_reference():
            model, processor = self.tiny_model(num_layers=devices)
            model = model.to("cuda:0")
            images = np.random.default_rng(TEST_SEED).integers(0, 256, (3, 128, 128, 3), dtype=np.uint8)
            times = [0.96, 0.96, 1.0]
            inputs, _ = build_inputs(processor, images, times)
            gpu_inputs = {k: v.to("cuda:0") if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
            with torch.inference_mode():
                reference = model(**gpu_inputs, output_hidden_states=True, use_cache=False,
                                  num_logits_to_keep=1).hidden_states[-1][0, -1].float().cpu().numpy()
            model = dispatch_model(model, device_map=split_device_map(devices, devices))
            self.assertEqual({p.device.index for p in model.parameters()}, set(range(devices)))
            encoder = object.__new__(VideoEncoder)
            encoder.model, encoder.processor = model, processor
            encoder.device = model.get_input_embeddings().weight.device
            encoder.dtype = torch.float32
            encoder.vision_batch_size = len(images)
            feature, _ = encoder.encode(images, times)
            print(f"  Single/{devices}-GPU max difference: {np.max(np.abs(feature-reference)):.3g}", flush=True)
            np.testing.assert_allclose(feature, reference, rtol=1e-4, atol=1e-5)
            encoder.vision_batch_size = 1
            microbatched, _ = encoder.encode(images, times)
            print(f"  Vision microbatch max difference: {np.max(np.abs(microbatched-feature)):.3g}", flush=True)
            np.testing.assert_allclose(microbatched, feature, rtol=1e-4, atol=1e-5)

    @unittest.skipUnless(torch.cuda.device_count() >= 2, "Requires two visible GPUs")
    def test_two_gpu_feature_matches_single_gpu_reference(self):
        self.assert_split_feature_matches_single_gpu_reference(2)

    @unittest.skipUnless(torch.cuda.device_count() >= 3, "Requires three visible GPUs")
    def test_three_gpu_feature_matches_single_gpu_reference(self):
        self.assert_split_feature_matches_single_gpu_reference(3)
