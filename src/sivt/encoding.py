"""Encode visuals in small batches, then build one complete language-model input."""
import torch


def prepare_embeddings(model, inputs, device, dtype, vision_batch_size=8):
    if vision_batch_size < 1:
        raise ValueError("vision_batch_size must be positive")
    if inputs["input_ids"].shape[0] != 1 or set(inputs["modals"]) != {"image"}:
        raise ValueError("Expected one video represented by ordered image elements")
    grids, merges, pixels = inputs["grid_sizes"], inputs["merge_sizes"], inputs["pixel_values"]
    counts = grids.prod(dim=1).tolist()
    if sum(counts) != len(pixels):
        raise ValueError("Pixel patch count does not match the visual inventory")
    features, offset, batches = [], 0, 0
    for start in range(0, len(grids), vision_batch_size):
        stop = min(start + vision_batch_size, len(grids))
        next_offset = offset + sum(counts[start:stop])
        features.append(model.encode_images(
            pixels[offset:next_offset].to(device=device, dtype=dtype),
            grids[start:stop].to(device), merges[start:stop].to(device)).to(device))
        offset, batches = next_offset, batches + 1
        if batches == 1 or batches % 25 == 0 or stop == len(grids):
            print(f"  Vision elements {stop}/{len(grids)}", flush=True)
    visual_features = torch.cat(features, dim=0)
    input_ids = inputs["input_ids"].to(device)
    selected = input_ids == model.config.image_token_index
    if int(selected.sum()) != len(visual_features):
        raise ValueError("Visual token mismatch; the complete sequence must not be truncated")
    embeddings = model.get_input_embeddings()(input_ids).clone()
    embeddings[selected] = visual_features.to(device=embeddings.device, dtype=embeddings.dtype)
    mask = inputs.get("attention_mask")
    positions = inputs.get("position_ids")
    return (embeddings, mask.to(device) if mask is not None else None,
            positions.to(device) if positions is not None else None, batches)
