"""Frozen VideoLLaMA3 feature extraction, using the final token of the final layer."""
import argparse
import hashlib
import json

import numpy as np
import torch

from .alignment import build_inputs
from .paths import MODEL, SVO, FEATURES, project_path
from .placement import split_device_map
from .encoding import prepare_embeddings
from .video import validate_contiguous_svo
from .devices import cuda_indices, device_groups, parse_devices, require_devices
from .workers import run_workers


class VideoEncoder:
    def __init__(self, model_dir=MODEL, device="cuda:0", attention="sdpa", dtype="auto", device_map="single", vision_batch_size=8, devices=None):
        from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor
        if devices is None and device_map == "split":
            devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
        devices = parse_devices(devices, device)
        require_devices(devices, cuda_workers=any(d.startswith("cuda:") for d in devices))
        device = devices[0]
        if device.startswith("cuda:"):
            torch.cuda.set_device(device)
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Check nvidia-smi and the GPU allocation first.")
        placement = {"": device}
        if len(devices) > 1:
            config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
            placement = split_device_map(config.num_hidden_layers, len(devices), device_indices=cuda_indices(devices))
        if dtype == "auto":
            bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()
            if len(devices) > 1:
                bf16 = bf16 and all(torch.cuda.get_device_capability(i)[0] >= 8
                                    for i in cuda_indices(devices))
            dtype = "bfloat16" if bf16 else (
                "float16" if device.startswith("cuda") else "float32")
        self.device, self.dtype = device, getattr(torch, dtype)
        self.vision_batch_size = vision_batch_size
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), trust_remote_code=True, local_files_only=True,
            device_map=placement, torch_dtype=self.dtype, attn_implementation=attention)
        self.device = self.model.get_input_embeddings().weight.device
        if len(devices) > 1:
            loaded = {p.device.index for p in self.model.parameters() if p.is_cuda}
            if loaded != set(cuda_indices(devices)):
                raise RuntimeError(f"Model did not reach the selected GPUs: {loaded}")
        self.placement = {k: str(v) for k, v in self.model.hf_device_map.items()}
        print("Model device map: " + json.dumps(self.placement, sort_keys=True), flush=True)
        # Disable video compression so that all inserted flow and frame elements survive.
        self.model.config.use_token_compression = False
        self.model.eval().requires_grad_(False)
        self.processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True,
                                                       local_files_only=True)

    @torch.inference_mode()
    def encode(self, images, timestamps, aligned=True):
        inputs, trace = build_inputs(self.processor, images, timestamps, aligned)
        context_limit = self.model.config.max_position_embeddings
        if inputs["input_ids"].shape[1] > context_limit:
            raise ValueError("The complete contiguous window exceeds the context limit; use --num-frames 512 or a smaller contiguous window")
        trace["input_tokens"] = inputs["input_ids"].shape[1]
        trace["visual_tokens"] = int((inputs["grid_sizes"].prod(dim=1) // inputs["merge_sizes"] ** 2).sum())
        trace["visual_grid_sizes"] = inputs["grid_sizes"].tolist()
        # Microbatch only the independent visual encoder. All resulting visual
        # tokens and timestamps enter ONE decoder forward for the entire window.
        embeddings, mask, positions, batches = prepare_embeddings(
            self.model, inputs, self.device, self.dtype, getattr(self, "vision_batch_size", 8))
        trace["vision_batches"] = batches
        print(f"  Complete-window decoder: {trace['input_tokens']} tokens", flush=True)
        output = self.model.get_model()(inputs_embeds=embeddings,
                                        attention_mask=mask, position_ids=positions,
                                        use_cache=False, output_hidden_states=False, return_dict=True)
        last = int(torch.nonzero(mask[0], as_tuple=False)[-1]) if mask is not None else -1
        feature = output.last_hidden_state[0, last].float().cpu().numpy()
        if not np.isfinite(feature).all():
            raise ValueError("Nonfinite backbone features")
        return feature, trace


def _source_info(path):
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        filename, label = str(data["filename"]), int(data["label"])
    return metadata, filename, label


def _cache_path(path, settings, cache_dir):
    source, filename, label = _source_info(path)
    source = {k: v for k, v in source.items()
              if k not in {"runtime", "worker_device", "worker_index", "flow_batch_size"}}
    identity = json.dumps({"settings": settings, "source": source,
                           "filename": filename, "label": label}, sort_keys=True)
    return cache_dir / (hashlib.sha256(identity.encode()).hexdigest() + ".npz")


def _encode_worker(index, count, devices, files, cache_dir, settings, model_dir, args):
    encoder = None
    shard = files[index::count]
    for path in shard:
        cache = _cache_path(path, settings, cache_dir)
        if cache.exists():
            print(f"[replica {index}] Cached: {path.name}", flush=True)
            continue
        with np.load(path, allow_pickle=False) as data:
            images, times = data["images"], data["timestamps"]
            metadata = json.loads(str(data["metadata"]))
            if "frame_indices" not in data:
                raise ValueError(f"Old SVO cache: {path}; rebuild using preprocess_svo.py")
            indices = data["frame_indices"]
            filename, label = str(data["filename"]), int(data["label"])
        validate_contiguous_svo(images, times, indices, metadata)
        if args.no_svo:
            images, times = images[::2], times[::2]
        print(f"[replica {index}] {filename} on {devices}", flush=True)
        if encoder is None:
            encoder = VideoEncoder(model_dir, devices[0], args.attention, args.dtype,
                                   "split" if len(devices) > 1 else "single",
                                   args.vision_batch_size, devices=devices)
        feature, trace = encoder.encode(images, times, not args.no_alignment)
        trace.update(filename=filename, source_total_frames=metadata["source_total_frames"],
                     selected_frames=len(indices), frame_indices=indices.tolist())
        temporary = cache.with_suffix(".partial.npz")
        np.savez(temporary, feature=feature, trace=json.dumps(trace), filename=filename, label=label)
        temporary.replace(cache)
    placement = {"devices": devices, "module_map": encoder.placement if encoder else None}
    (cache_dir / f"replica-{index}.json").write_text(json.dumps(placement, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--svo-dir", default=str(SVO))
    parser.add_argument("--model-dir", default=str(MODEL))
    parser.add_argument("--output", default=str(FEATURES))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--devices", nargs="+", help="Selected CUDA devices, e.g. cuda:0 cuda:1")
    parser.add_argument("--gpus-per-model", type=int,
                        help="GPUs per replica: all selected by default; 1 means one model per GPU")
    parser.add_argument("--device-map", choices=("single", "split"), default="single",
                        help="split: distribute one model's decoder layers across every visible GPU")
    parser.add_argument("--attention", choices=("sdpa", "eager", "flash_attention_2"), default="sdpa")
    parser.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="auto")
    parser.add_argument("--no-svo", action="store_true", help="Use only original frames for ablation")
    parser.add_argument("--no-alignment", action="store_true", help="Omit timestamps and commas")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--vision-batch-size", type=int, default=8,
                        help="Images per vision-encoder batch; the complete contiguous window uses one decoder context")
    args = parser.parse_args()
    if args.vision_batch_size < 1:
        parser.error("--vision-batch-size must be positive")
    selected = args.devices
    if selected is None and args.device_map == "split":
        selected = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    devices = parse_devices(selected, args.device)
    require_devices(devices, cuda_workers=any(d.startswith("cuda:") for d in devices))
    groups = device_groups(devices, args.gpus_per_model)
    source, output = project_path(args.svo_dir), project_path(args.output)
    files = sorted(source.rglob("*.npz"))
    files = [f for f in files if not f.name.endswith(".partial.npz")]
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        files = files[:args.limit]
    if not files:
        raise ValueError(f"No cached SVO sequences in {source}; run preprocess_svo.py first")
    if output.exists():
        raise FileExistsError(f"Feature archive already exists: {output}; choose a new --output")
    model_dir = project_path(args.model_dir)
    manifest = model_dir / "download-manifest.json"
    snapshot = json.loads(manifest.read_text())
    run_settings = {"model": snapshot["repo_id"], "snapshot": snapshot["revision"],
                    "svo": not args.no_svo, "alignment": not args.no_alignment,
                    "dtype": args.dtype, "attention": args.attention,
                    "scope": "contiguous_window", "encoding": "single_context",
                    "vision_batch_size": args.vision_batch_size, "feature_schema": 2}
    features, labels, filenames, traces = [], [], [], []
    cache_dir = output.with_suffix(".cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    preprocessing = None
    for path in files:
        source_settings, _, _ = _source_info(path)
        common_settings = {k: source_settings[k] for k in
                           ("sampling", "requested_num_frames", "frame_size", "iters", "seed", "raft_sha256")}
        if preprocessing is None:
            preprocessing = common_settings
            run_settings["preprocessing"] = preprocessing
        elif common_settings != preprocessing:
            raise ValueError("Mixed preprocessing settings in SVO directory")
    if len(groups) > len(files):
        groups = groups[:len(files)]
    if len(groups) > 1:
        # Prepare HF's local dynamic-code cache once before independent workers
        # import it, avoiding simultaneous copies into the same cache directory.
        from transformers import AutoConfig, AutoProcessor
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
        get_class_from_dynamic_module(config.auto_map["AutoModelForCausalLM"], str(model_dir), local_files_only=True)
        AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    print(f"Extracting {len(files)} videos with model groups: {groups}", flush=True)
    run_workers(_encode_worker, [
        (index, len(groups), group, files, cache_dir, run_settings, model_dir, args)
        for index, group in enumerate(groups)
    ])
    for path in files:
        with np.load(_cache_path(path, run_settings, cache_dir), allow_pickle=False) as data:
            feature, trace = data["feature"], json.loads(str(data["trace"]))
            filename, label = str(data["filename"]), int(data["label"])
        if feature.ndim != 1 or not np.isfinite(feature).all():
            raise ValueError(f"Invalid cached feature: {path}")
        features.append(feature)
        labels.append(label)
        filenames.append(filename)
        traces.append(trace)
    if len(set(filenames)) != len(filenames):
        raise ValueError("Duplicate video identifiers in SVO inventory")
    order = np.argsort(filenames)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".partial.npz")
    np.savez(temporary, representations=np.stack(features)[order], labels=np.array(labels)[order],
             filenames=np.array(filenames)[order], metadata=json.dumps(run_settings))
    temporary.replace(output)
    output.with_suffix(".trace.json").write_text(json.dumps([traces[i] for i in order], indent=2) + "\n")
    placements = [json.loads((cache_dir / f"replica-{i}.json").read_text()) for i in range(len(groups))]
    output.with_suffix(".device-map.json").write_text(json.dumps({"replicas": placements}, indent=2) + "\n")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
