"""Train and evaluate the same classifier with a persisted training-set scaler."""
import argparse
import hashlib
import json
import random

import numpy as np
import torch

from .classifier import DEFAULT_HIDDEN_DIMS, VideoMLP
from .devices import parse_devices, require_devices, wrap_data_parallel
from .paths import OUTPUTS, FEATURES, TRAINING, project_path


def load_features(path):
    with np.load(path, allow_pickle=False) as data:
        x = np.asarray(data["representations"], dtype=np.float32)
        y = np.asarray(data["labels"], dtype=np.int64)
        names = data["filenames"].astype(str)
        metadata = str(data["metadata"]) if "metadata" in data else "{}"
    if x.ndim != 2 or y.shape != (len(x),) or names.shape != (len(x),):
        raise ValueError("Expected [N,D] representations, [N] labels and filenames")
    if not np.isfinite(x).all() or set(np.unique(y)) != {0, 1}:
        raise ValueError("Features must be finite and contain both real=0 and fake=1 samples")
    if len(set(names)) != len(names):
        raise ValueError("Duplicate video identifiers would cause split leakage")
    # Keep split membership stable when a feature archive was built by a
    # different worker layout or arrived in a different filesystem order.
    order = np.argsort(names)
    return x[order], y[order], names[order], metadata


def metrics(labels, probabilities):
    from sklearn.metrics import accuracy_score, roc_auc_score
    return {"accuracy": float(accuracy_score(labels, probabilities >= 0.5)),
            "auc": float(roc_auc_score(labels, probabilities)), "samples": len(labels)}


def batches(indices, batch_size):
    """Keep every example and merge a singleton tail for BatchNorm training."""
    result = list(indices.split(batch_size))
    if len(result) > 1 and len(result[-1]) == 1:
        tail = result.pop()
        result[-1] = torch.cat((result[-1], tail))
    return result


@torch.inference_mode()
def predict(model, features, device, batch_size=64):
    model.eval()
    return torch.cat([model(batch.to(device)).sigmoid().cpu()
                      for batch in features.split(batch_size)]).numpy()


def train_main():
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    parser = argparse.ArgumentParser(description="Train SiVT's two-hidden-layer MLP")
    parser.add_argument("--features", default=str(FEATURES))
    parser.add_argument("--output-dir", default=str(TRAINING))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--hidden-dims", type=int, nargs=2, default=list(DEFAULT_HIDDEN_DIMS))
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--validation-fraction", type=float, default=0.075)
    parser.add_argument("--test-fraction", type=float, default=0.075)
    parser.add_argument("--seed", type=int, required=True,
                        help="User-selected seed for splitting and training; no default")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--devices", nargs="+",
                        help="Optional DataParallel devices, e.g. cuda:0 cuda:1")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be an integer in [0, 2**32)")
    if args.epochs < 1 or args.batch_size < 2 or args.patience < 1:
        parser.error("Need epochs>=1, batch-size>=2, patience>=1")
    v, t = args.validation_fraction, args.test_fraction
    if not 0 < v < 1 or not 0 < t < 1 or v + t >= 1:
        parser.error("Validation/test fractions must be positive and sum to less than 1")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    source = project_path(args.features)
    devices = parse_devices(args.devices, args.device)
    devices = require_devices(devices, cuda_workers=any(d.startswith("cuda:") for d in devices))
    primary_device = devices[0]
    if len(devices) > 1 and (args.batch_size < 2 * len(devices) or args.batch_size % len(devices)):
        parser.error("Multi-GPU training requires --batch-size divisible by the GPU count and >=2 samples/GPU")
    x, y, names, metadata = load_features(source)
    try:
        train_idx, held = train_test_split(np.arange(len(y)), test_size=v+t,
                                           stratify=y, random_state=args.seed)
        val_idx, test_idx = train_test_split(held, test_size=t/(v+t),
                                           stratify=y[held], random_state=args.seed)
        if any(len(np.unique(y[idx])) != 2 for idx in (train_idx, val_idx, test_idx)):
            raise ValueError("Every split must have both classes")
    except ValueError as error:
        raise ValueError("Too few samples for these stratified splits. Adjust --validation-fraction and "
                         "--test-fraction or add samples so that every split contains both classes.") from error
    scaler = StandardScaler().fit(x[train_idx])
    normalized = torch.from_numpy(scaler.transform(x).astype(np.float32))
    targets = torch.from_numpy(y.astype(np.float32))
    model_config = {"input_dim": x.shape[1], "hidden_dims": args.hidden_dims, "dropout": args.dropout}
    model = VideoMLP(**model_config).to(primary_device)
    model, model_core = wrap_data_parallel(model, devices)
    parameter_count = sum(parameter.numel() for parameter in model_core.parameters())
    print(f"MLP {x.shape[1]} -> {args.hidden_dims[0]} -> {args.hidden_dims[1]} -> 1: "
          f"{parameter_count:,} trainable parameters", flush=True)
    # Class 1 denotes fake: inverse-frequency weighted BCE has pos_weight=n_real/n_fake.
    counts = np.bincount(y[train_idx], minlength=2)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(counts[0]/counts[1], device=primary_device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    output = project_path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "best.pt"
    if checkpoint.exists():
        raise FileExistsError(f"Existing training run: {output}; select another --output-dir")
    provenance = {"features_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "feature_metadata": metadata,
                  "splits": {k: names[idx].tolist() for k, idx in
                             (("train", train_idx), ("validation", val_idx), ("test", test_idx))}}
    (output / "split.json").write_text(json.dumps(provenance, indent=2) + "\n")
    best, stale, history = float("-inf"), 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.from_numpy(train_idx)[torch.randperm(len(train_idx))]
        total_loss = 0.0
        for idx in batches(order, args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            # A residual batch can produce a singleton BatchNorm replica. Keep
            # every sample by running only that residual batch on the primary GPU.
            active_model = model if len(idx) % len(devices) == 0 and len(idx) >= 2 * len(devices) else model_core
            loss = loss_fn(active_model(normalized[idx].to(primary_device)), targets[idx].to(primary_device))
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
        val_metrics = metrics(y[val_idx], predict(model, normalized[val_idx], primary_device, args.batch_size))
        scheduler.step(val_metrics["auc"])
        row = {"epoch": epoch, "loss": total_loss / len(train_idx), "validation": val_metrics}
        history.append(row)
        print(json.dumps(row), flush=True)
        if val_metrics["auc"] > best:
            best, stale = val_metrics["auc"], 0
            torch.save({"model_state": model_core.state_dict(), "model_config": model_config,
                        "parameter_count": parameter_count,
                        "scaler_mean": torch.tensor(scaler.mean_, dtype=torch.float32),
                        "scaler_scale": torch.tensor(scaler.scale_, dtype=torch.float32),
                        "epoch": epoch, "validation": val_metrics,
                        "training_args": vars(args), **provenance}, checkpoint)
        else:
            stale += 1
            if stale >= args.patience:
                break
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model_core.load_state_dict(saved["model_state"])
    test_metrics = metrics(y[test_idx], predict(model, normalized[test_idx], primary_device, args.batch_size))
    (output / "metrics.json").write_text(json.dumps({"model_config": model_config,
                                                    "parameter_count": parameter_count,
                                                    "history": history, "test": test_metrics}, indent=2) + "\n")
    print("Held-out test: " + json.dumps(test_metrics))


def eval_main():
    parser = argparse.ArgumentParser(description="Evaluate with the saved classifier and training scaler")
    parser.add_argument("--features", required=True)
    parser.add_argument("--checkpoint", default=str(TRAINING / "best.pt"))
    parser.add_argument("--output", default=str(OUTPUTS / "evaluation.json"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--devices", nargs="+",
                        help="Optional DataParallel devices, e.g. cuda:0 cuda:1")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    devices = parse_devices(args.devices, args.device)
    devices = require_devices(devices, cuda_workers=any(d.startswith("cuda:") for d in devices))
    primary_device = devices[0]
    checkpoint = torch.load(project_path(args.checkpoint), map_location="cpu", weights_only=True)
    x, y, names, metadata = load_features(project_path(args.features))
    if metadata != checkpoint["feature_metadata"]:
        raise ValueError("Feature extraction settings differ from the training run")
    training_names = set(checkpoint["splits"]["train"]) | set(checkpoint["splits"]["validation"])
    if training_names.intersection(names):
        raise ValueError("Evaluation archive overlaps training/validation videos; use a held-out archive")
    model = VideoMLP(**checkpoint["model_config"]).to(primary_device)
    model, model_core = wrap_data_parallel(model, devices)
    model_core.load_state_dict(checkpoint["model_state"])
    normalized = (torch.from_numpy(x) - checkpoint["scaler_mean"]) / checkpoint["scaler_scale"]
    probs = predict(model, normalized, primary_device, args.batch_size)
    result = {**metrics(y, probs), "predictions": [
        {"filename": str(name), "label": int(label), "fake_probability": float(prob)}
        for name, label, prob in zip(names, y, probs)]}
    output = project_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "predictions"}))
