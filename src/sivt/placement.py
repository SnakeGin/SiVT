"""Place one VideoLLaMA3 across visible GPUs, keeping each decoder block intact."""


def split_device_map(num_layers, num_devices, *, device_indices=None):
    if not 2 <= num_devices <= num_layers:
        raise ValueError("Split loading needs >=2 visible GPUs and at least one decoder layer per GPU")
    indices = list(range(num_devices)) if device_indices is None else list(device_indices)
    if len(indices) != num_devices or len(set(indices)) != num_devices or any(i < 0 for i in indices):
        raise ValueError("device_indices must contain one distinct nonnegative index per device")
    placement = {
        "model.embed_tokens": indices[0],
        "model.vision_encoder": indices[0],
        "model.mm_projector": indices[0],
        "model.rotary_emb": indices[0],
        "model.norm": indices[-1],
        "lm_head": indices[-1],
    }
    placement.update({f"model.layers.{i}": indices[i * num_devices // num_layers] for i in range(num_layers)})
    return placement
