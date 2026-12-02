import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .paths import DATASETS, SVO, RAFT_WEIGHTS, project_path
from .devices import parse_devices, require_devices
from .workers import run_workers
from .video import discover_videos, sample_contiguous_frames, sample_seed, build_svo_sequence, svo_timestamps


def _process_worker(worker_index, worker_count, device, samples, root, output, weights,
                    settings, args):
    """Process one deterministic video shard in one OS process/GPU."""
    from .flow import FlowEstimator

    estimator = None
    local_samples = samples[worker_index::worker_count]
    for local_index, (video, label) in enumerate(local_samples, 1):
        relative = video.relative_to(root)
        destination = output / relative.with_name(relative.name + ".npz")
        metadata = {**settings, "source": str(relative), "source_size": video.stat().st_size,
                    "source_mtime_ns": video.stat().st_mtime_ns}
        if destination.exists():
            with np.load(destination, allow_pickle=False) as cached:
                old = json.loads(str(cached["metadata"]))
            if all(old.get(k) == v for k, v in metadata.items()):
                print(f"[{worker_index}] Cached: {relative}", flush=True)
                continue
            raise RuntimeError(f"Stale cache: {destination}; choose a new output directory")
        if estimator is None:
            estimator = FlowEstimator(weights, device=device, iters=args.iters,
                                      batch_size=args.flow_batch_size)
        started = perf_counter()
        frames, times, indices, total, fps = sample_contiguous_frames(
            video, args.num_frames, args.frame_size, sample_seed(relative, args.seed))
        decode_seconds = perf_counter() - started
        print(f"[{worker_index}:{local_index}/{len(local_samples)}] {relative}: "
              f"{len(frames)}/{total} consecutive frames, {indices[0]}..{indices[-1]}", flush=True)
        flows = estimator.sequence(frames)
        metadata.update(start_frame=int(indices[0]), fps=fps, num_frames=len(frames),
                        source_total_frames=total)
        metadata["runtime"] = {"decode_seconds": decode_seconds, "raft": estimator.last_stats,
                               "device": device, "worker_index": worker_index}
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".partial.npz")
        save_started = perf_counter()
        np.savez_compressed(
            temporary, images=build_svo_sequence(frames, flows),
            timestamps=svo_timestamps(times), label=label, frame_indices=indices,
            filename=str(relative), metadata=json.dumps(metadata, sort_keys=True),
        )
        temporary.replace(destination)
        print(f"[{worker_index}] Saved {destination}; decode={decode_seconds:.2f}s, "
              f"RAFT={estimator.last_stats['seconds']:.2f}s, save={perf_counter()-save_started:.2f}s",
              flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Read contiguous frames and cache SVO; one worker/GPU per device")
    parser.add_argument("--data-dir", default=str(DATASETS))
    parser.add_argument("--output-dir", default=str(SVO))
    parser.add_argument("--raft-weights", default=str(RAFT_WEIGHTS))
    parser.add_argument("--num-frames", type=int, default=512, help="Maximum consecutive original frames; keep short videos whole")
    parser.add_argument("--frame-size", type=int, default=224)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--flow-batch-size", type=int, default=32,
                        help="Adjacent frame pairs per RAFT forward; CUDA OOM retries with smaller batches")
    parser.add_argument("--seed", type=int, required=True, help="User-selected seed for contiguous-window sampling; no default")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--devices", nargs="+", help="One device per worker, e.g. cuda:0 cuda:1")
    parser.add_argument("--workers", type=int,
                        help="Number of video workers; defaults to the number of --devices")
    parser.add_argument("--limit", type=int, help="Process only this many videos for a smoke run")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be an integer in [0, 2**32)")
    if args.num_frames < 2 or args.frame_size < 128 or args.iters < 1:
        parser.error("Require num-frames>=2, frame-size>=128 and iters>=1")
    if args.flow_batch_size < 1:
        parser.error("--flow-batch-size must be positive")
    devices = parse_devices(args.devices, args.device)
    if args.workers is not None and args.workers != len(devices):
        parser.error("--workers must equal the number of --devices; use one worker per GPU")
    devices = require_devices(devices, cuda_workers=any(d.startswith("cuda:") for d in devices))
    root, output = project_path(args.data_dir), project_path(args.output_dir)
    weights = project_path(args.raft_weights)
    samples = discover_videos(root)
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        samples = samples[:args.limit]
    settings = {"sampling": "contiguous", "requested_num_frames": args.num_frames,
                "frame_size": args.frame_size, "iters": args.iters, "seed": args.seed,
                "raft_sha256": hashlib.sha256(weights.read_bytes()).hexdigest()}
    print(f"Processing {len(samples)} videos with {len(devices)} workers: {devices}", flush=True)
    run_workers(_process_worker, [
        (index, len(devices), device, samples, root, output, weights, settings, args)
        for index, device in enumerate(devices)
    ])


if __name__ == "__main__":
    main()
