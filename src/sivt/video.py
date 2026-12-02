"""Decode consecutive RGB frames and construct Eq. (3) without video re-encoding."""
import hashlib
from pathlib import Path
import random

import cv2
import numpy as np

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv"}


def discover_videos(root):
    root = Path(root)
    samples = []
    for label, name in enumerate(("0_real", "1_fake")):
        directory = root / name
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing class directory: {directory}")
        samples.extend((p, label) for p in sorted(directory.rglob("*"))
                       if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
    if not samples:
        raise ValueError(f"No videos found in {root}")
    return samples


def sample_frames(video_path, num_frames=512, frame_size=224, seed=None, start_frame=None):
    """Compatibility API for the contiguous sampler."""
    frames, times, indices, _, fps = sample_contiguous_frames(
        video_path, num_frames, frame_size, seed, start_frame)
    return frames, times, int(indices[0]), fps


def sample_seed(relative_path, seed):
    # Stable under file ordering changes and Python hash randomization.
    return seed + int(hashlib.sha256(str(relative_path).encode()).hexdigest()[:8], 16)


def sample_contiguous_frames(video_path, num_frames=512, frame_size=224, seed=None, start_frame=None):
    """Read a contiguous window using an explicit seed or start; keep short videos whole."""
    if num_frames < 2 or frame_size < 128:
        raise ValueError("Require num_frames>=2 and frame_size>=128")
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if total < 2 or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid video: frames={total}, fps={fps}: {video_path}")
        count = min(num_frames, total)
        if seed is None and start_frame is None and total > count:
            raise ValueError("Provide a seed or start_frame to select a contiguous window")
        start = random.Random(seed).randint(0, total - count) if start_frame is None else start_frame
        if not 0 <= start <= total - count:
            raise ValueError(f"Invalid contiguous-window start: {start}")
        indices = np.arange(start, start + count, dtype=np.int64)
        if start:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            if int(round(cap.get(cv2.CAP_PROP_POS_FRAMES))) != start:
                raise ValueError(f"Cannot seek accurately to frame {start}: {video_path}")
        frames = []
        for _ in range(count):
            ok, bgr = cap.read()
            if not ok:
                raise ValueError(f"Decode failed inside contiguous window: {video_path}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(cv2.resize(rgb, (frame_size, frame_size), interpolation=cv2.INTER_AREA))
        return np.stack(frames), indices / fps, indices, total, fps
    finally:
        cap.release()


def build_svo_sequence(frames, flows):
    frames, flows = np.asarray(frames), np.asarray(flows)
    if frames.ndim != 4 or flows.shape != (len(frames) - 1, *frames.shape[1:]):
        raise ValueError("Expected T RGB frames and T-1 RGB flow maps of matching shape")
    if frames.dtype != np.uint8 or flows.dtype != np.uint8:
        raise ValueError("RGB frames and flow maps must be uint8")
    result = np.empty((2 * len(frames) - 1, *frames.shape[1:]), dtype=np.uint8)
    result[::2], result[1::2] = frames, flows
    return result


def svo_timestamps(frame_timestamps):
    times = np.asarray(frame_timestamps, dtype=np.float64)
    if times.ndim != 1 or len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("Frame timestamps must increase strictly")
    result = np.empty(2 * len(times) - 1)
    result[::2], result[1::2] = times, times[:-1]
    return result


def validate_contiguous_svo(images, timestamps, frame_indices, metadata):
    """Reject old caches, skipped frames, or incomplete frame/flow sequences."""
    if metadata.get("sampling") != "contiguous":
        raise ValueError("Incompatible cache. Rebuild with preprocess_svo.py --num-frames 512 in a new directory")
    total, budget = metadata["source_total_frames"], metadata["requested_num_frames"]
    start = metadata["start_frame"]
    expected = np.arange(start, start + min(total, budget), dtype=np.int64)
    if start < 0 or start + len(expected) > total or (total <= budget and start != 0):
        raise ValueError("Contiguous frame window lies outside the source video")
    if len(expected) < 2 or not np.array_equal(frame_indices, expected):
        raise ValueError("Original frame numbers must increase by exactly one")
    if metadata["num_frames"] != len(expected):
        raise ValueError("Incorrect sampled frame count")
    if images.ndim != 4 or images.shape[0] != 2 * len(expected) - 1 or images.shape[-1] != 3:
        raise ValueError("Incomplete SVO: every sampled frame and inter-frame flow must be present")
    if images.dtype != np.uint8:
        raise ValueError("SVO images must be RGB uint8")
    expected_times = svo_timestamps(expected / metadata["fps"])
    if np.asarray(timestamps).shape != expected_times.shape or not np.allclose(timestamps, expected_times):
        raise ValueError("SVO timestamps do not match original frame positions")
