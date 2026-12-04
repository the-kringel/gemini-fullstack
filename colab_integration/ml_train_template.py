#!/usr/bin/env python3
"""
Ready-to-Use GPU ML / PyTorch Training Script Template for colab-gpu-bridge v1.2 + gemini-fullstack.

Follows the standard Bridge & Run Card v1 contract:
  - Reads input assets/datasets from os.environ["BRIDGE_INPUT_DIR"]
  - Uses CUDA GPU automatically when os.environ["BRIDGE_USE_GPU"] == "1" and PyTorch CUDA is available
  - Writes strictly numeric metrics to os.environ["BRIDGE_OUTPUT_DIR"]/metrics.json
  - Writes epoch history (training_history.json) and best checkpoint (model_best.pt or checkpoint.json)
    to os.environ["BRIDGE_OUTPUT_DIR"]

Launch on Google Colab GPU via colab_bridge.py v1.2:
    python ~/.gemini/config/plugins/colab-gpu-bridge/skills/colab-gpu-bridge/scripts/colab_bridge.py ml \
      --script colab_integration/ml_train_template.py \
      --project "My ML Project" \
      --notes "Baseline MLP with AdamW + cosine LR" \
      --extra-args "--epochs 10 --batch-size 64 --lr 3e-3 --amp" \
      --save-to-drive "my-ml-project/baseline" \
      --out ./ml_outputs \
      --log-to-hub

Local smoke test (works even without PyTorch installed):
    python colab_integration/ml_train_template.py --epochs 3 --backend stdlib
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any


# ---------------------------------------------------------------------------
# Dataset Loading (Optional CSV/JSON Asset in BRIDGE_INPUT_DIR or Synthetic)
# ---------------------------------------------------------------------------

def load_or_generate_dataset(
    input_dir: Path,
    dataset_name: str | None,
    *,
    num_samples: int,
    num_features: int,
    seed: int,
) -> tuple[list[list[float]], list[int]]:
    """Load tabular numeric dataset from BRIDGE_INPUT_DIR or synthesize a clean binary task."""
    if dataset_name:
        asset_path = Path(dataset_name)
        if not asset_path.is_file():
            asset_path = input_dir / dataset_name
        if not asset_path.is_file():
            raise FileNotFoundError(f"Dataset not found: {dataset_name} (also checked {input_dir})")

        if asset_path.suffix.lower() == ".json":
            payload = json.loads(asset_path.read_text(encoding="utf-8"))
            features = [[float(v) for v in row] for row in payload["x"]]
            labels = [int(y) for y in payload["y"]]
            return features, labels

        if asset_path.suffix.lower() == ".csv":
            features = []
            labels = []
            with asset_path.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.reader(fh)
                header = next(reader, None)
                if header:
                    try:
                        row_vals = [float(x) for x in header]
                        features.append(row_vals[:-1])
                        labels.append(int(row_vals[-1]))
                    except ValueError:
                        pass  # Skip header row
                for row in reader:
                    if not row:
                        continue
                    vals = [float(x) for x in row]
                    features.append(vals[:-1])
                    labels.append(int(vals[-1]))
            if not features:
                raise ValueError(f"CSV dataset {asset_path} contained no data rows.")
            return features, labels

        raise ValueError(f"Unsupported dataset format: {asset_path.suffix} (use .csv or .json)")

    # Deterministic synthetic binary classification task (linearly separable + mild noise)
    rng = random.Random(seed)
    true_weights = [rng.uniform(-1.5, 1.5) for _ in range(num_features)]
    true_bias = rng.uniform(-0.3, 0.3)

    features = []
    labels = []
    for _ in range(num_samples):
        x = [rng.gauss(0.0, 1.0) for _ in range(num_features)]
        logit = sum(w * xi for w, xi in zip(true_weights, x)) + true_bias + rng.gauss(0.0, 0.35)
        y = 1 if logit >= 0.0 else 0
        features.append(x)
        labels.append(y)
    return features, labels


def split_dataset(
    features: list[list[float]],
    labels: list[int],
    *,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[list[float]], list[int], list[list[float]], list[int]]:
    indices = list(range(len(features)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    split_idx = max(1, min(len(indices) - 1, int(len(indices) * (1.0 - val_ratio))))
    train_idx = indices[:split_idx]
    val_idx = indices[split_idx:]
    return (
        [features[i] for i in train_idx],
        [labels[i] for i in train_idx],
        [features[i] for i in val_idx],
        [labels[i] for i in val_idx],
    )


# ---------------------------------------------------------------------------
# PyTorch GPU Training Path (Primary on Google Colab T4 / L4 / A100)
# ---------------------------------------------------------------------------

def train_with_torch(
    x_train: list[list[float]],
    y_train: list[int],
    x_val: list[list[float]],
    y_val: list[int],
    *,
    args: argparse.Namespace,
    out_dir: Path,
) -> tuple[dict[str, int | float], list[dict[str, Any]]]:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(args.seed)
    use_gpu = os.environ.get("BRIDGE_USE_GPU", "1") == "1" and torch.cuda.is_available()
    device = torch.device("cuda" if use_gpu else "cpu")
    if use_gpu:
        torch.cuda.manual_seed_all(args.seed)
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"[Train] Using PyTorch CUDA device: {gpu_name} ({vram_gb:.1f} GiB)")
    else:
        print("[Train] Using PyTorch CPU")

    in_dim = len(x_train[0])
    num_classes = max(2, max(max(y_train), max(y_val)) + 1)

    model = nn.Sequential(
        nn.Linear(in_dim, args.hidden_dim),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(args.hidden_dim, args.hidden_dim),
        nn.GELU(),
        nn.Linear(args.hidden_dim, num_classes),
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters())
    train_ds = TensorDataset(
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    val_ds = TensorDataset(
        torch.tensor(x_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long),
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    criterion = nn.CrossEntropyLoss()
    amp_enabled = bool(args.amp and use_gpu)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    history: list[dict[str, Any]] = []
    best_eval_loss = float("inf")
    best_accuracy = 0.0
    last_train_loss = 0.0
    last_eval_loss = 0.0
    last_accuracy = 0.0
    total_train_samples = 0

    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for bx, by in train_loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(bx)
                loss = criterion(logits, by)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            batch_n = bx.size(0)
            running_loss += float(loss.item()) * batch_n
            seen += batch_n

        scheduler.step()
        total_train_samples += seen
        last_train_loss = running_loss / max(1, seen)

        model.eval()
        val_loss_sum = 0.0
        correct = 0
        val_seen = 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx = bx.to(device, non_blocking=True)
                by = by.to(device, non_blocking=True)
                logits = model(bx)
                loss = criterion(logits, by)
                preds = logits.argmax(dim=1)
                batch_n = bx.size(0)
                val_loss_sum += float(loss.item()) * batch_n
                correct += int((preds == by).sum().item())
                val_seen += batch_n

        last_eval_loss = val_loss_sum / max(1, val_seen)
        last_accuracy = correct / max(1, val_seen)
        history.append({
            "epoch": epoch,
            "train_loss": round(last_train_loss, 6),
            "eval_loss": round(last_eval_loss, 6),
            "accuracy": round(last_accuracy, 6),
            "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
        })
        print(
            f"[Epoch {epoch:02d}/{args.epochs}] "
            f"train_loss={last_train_loss:.4f} eval_loss={last_eval_loss:.4f} acc={last_accuracy:.4f}"
        )

        if last_eval_loss < best_eval_loss:
            best_eval_loss = last_eval_loss
            best_accuracy = max(best_accuracy, last_accuracy)
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "eval_loss": last_eval_loss,
                    "accuracy": last_accuracy,
                    "in_dim": in_dim,
                    "hidden_dim": args.hidden_dim,
                    "num_classes": num_classes,
                },
                out_dir / "model_best.pt",
            )

    train_seconds = max(1e-6, time.perf_counter() - t0)
    samples_per_sec = total_train_samples / train_seconds

    metrics: dict[str, int | float] = {
        "train_loss": round(last_train_loss, 6),
        "eval_loss": round(last_eval_loss, 6),
        "best_eval_loss": round(best_eval_loss, 6),
        "accuracy": round(last_accuracy, 6),
        "best_accuracy": round(best_accuracy, 6),
        "epochs": int(args.epochs),
        "samples_per_sec": round(samples_per_sec, 2),
        "train_seconds": round(train_seconds, 4),
        "param_count": int(param_count),
    }
    return metrics, history


# ---------------------------------------------------------------------------
# Pure-Stdlib Fallback Path (Local Smoke Testing Without PyTorch)
# ---------------------------------------------------------------------------

def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def train_with_stdlib(
    x_train: list[list[float]],
    y_train: list[int],
    x_val: list[list[float]],
    y_val: list[int],
    *,
    args: argparse.Namespace,
    out_dir: Path,
) -> tuple[dict[str, int | float], list[dict[str, Any]]]:
    print("[Train] Using pure-Python stdlib logistic regression fallback")
    rng = random.Random(args.seed)
    in_dim = len(x_train[0])
    weights = [rng.gauss(0.0, 0.05) for _ in range(in_dim)]
    bias = 0.0
    param_count = in_dim + 1

    history: list[dict[str, Any]] = []
    best_eval_loss = float("inf")
    best_accuracy = 0.0
    best_weights = list(weights)
    best_bias = bias
    last_train_loss = 0.0
    last_eval_loss = 0.0
    last_accuracy = 0.0
    total_samples = 0

    t0 = time.perf_counter()
    order = list(range(len(x_train)))
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(order)
        loss_sum = 0.0
        for start in range(0, len(order), args.batch_size):
            batch_idx = order[start:start + args.batch_size]
            grad_w = [0.0] * in_dim
            grad_b = 0.0
            for idx in batch_idx:
                xi = x_train[idx]
                yi = 1.0 if y_train[idx] > 0 else 0.0
                z = sum(w * xj for w, xj in zip(weights, xi)) + bias
                p = min(1.0 - 1e-7, max(1e-7, _sigmoid(z)))
                loss_sum += -(yi * math.log(p) + (1.0 - yi) * math.log(1.0 - p))
                diff = p - yi
                for j in range(in_dim):
                    grad_w[j] += diff * xi[j]
                grad_b += diff
            scale = args.lr / max(1, len(batch_idx))
            for j in range(in_dim):
                weights[j] -= scale * (grad_w[j] + 1e-4 * weights[j])
            bias -= scale * grad_b

        total_samples += len(order)
        last_train_loss = loss_sum / max(1, len(order))

        val_loss_sum = 0.0
        correct = 0
        for xi, y_int in zip(x_val, y_val):
            yi = 1.0 if y_int > 0 else 0.0
            z = sum(w * xj for w, xj in zip(weights, xi)) + bias
            p = min(1.0 - 1e-7, max(1e-7, _sigmoid(z)))
            val_loss_sum += -(yi * math.log(p) + (1.0 - yi) * math.log(1.0 - p))
            pred = 1 if p >= 0.5 else 0
            if pred == (1 if y_int > 0 else 0):
                correct += 1

        last_eval_loss = val_loss_sum / max(1, len(x_val))
        last_accuracy = correct / max(1, len(x_val))
        history.append({
            "epoch": epoch,
            "train_loss": round(last_train_loss, 6),
            "eval_loss": round(last_eval_loss, 6),
            "accuracy": round(last_accuracy, 6),
            "lr": round(args.lr, 8),
        })
        print(
            f"[Epoch {epoch:02d}/{args.epochs}] "
            f"train_loss={last_train_loss:.4f} eval_loss={last_eval_loss:.4f} acc={last_accuracy:.4f}"
        )

        if last_eval_loss < best_eval_loss:
            best_eval_loss = last_eval_loss
            best_accuracy = max(best_accuracy, last_accuracy)
            best_weights = list(weights)
            best_bias = bias

    (out_dir / "checkpoint.json").write_text(
        json.dumps(
            {
                "backend": "stdlib",
                "in_dim": in_dim,
                "weights": [round(w, 6) for w in best_weights],
                "bias": round(best_bias, 6),
                "best_eval_loss": round(best_eval_loss, 6),
                "best_accuracy": round(best_accuracy, 6),
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    train_seconds = max(1e-6, time.perf_counter() - t0)
    samples_per_sec = total_samples / train_seconds

    metrics: dict[str, int | float] = {
        "train_loss": round(last_train_loss, 6),
        "eval_loss": round(last_eval_loss, 6),
        "best_eval_loss": round(best_eval_loss, 6),
        "accuracy": round(last_accuracy, 6),
        "best_accuracy": round(best_accuracy, 6),
        "epochs": int(args.epochs),
        "samples_per_sec": round(samples_per_sec, 2),
        "train_seconds": round(train_seconds, 4),
        "param_count": int(param_count),
    }
    return metrics, history


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Colab GPU Bridge ML / PyTorch Training Template")
    p.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    p.add_argument("--batch-size", type=int, default=64, help="Mini-batch size")
    p.add_argument("--lr", type=float, default=3e-3, help="Learning rate")
    p.add_argument("--hidden-dim", type=int, default=128, help="Hidden MLP width (PyTorch backend)")
    p.add_argument("--num-samples", type=int, default=2048, help="Synthetic dataset size when --dataset is omitted")
    p.add_argument("--num-features", type=int, default=32, help="Synthetic feature dimension")
    p.add_argument("--dataset", default=None, help="Optional .csv or .json dataset filename in BRIDGE_INPUT_DIR")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--amp", action="store_true", help="Enable CUDA automatic mixed precision when on GPU")
    p.add_argument(
        "--backend",
        choices=["auto", "torch", "stdlib"],
        default="auto",
        help="Execution backend ('auto' uses PyTorch if installed, else pure-stdlib fallback)",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(os.environ.get("BRIDGE_OUTPUT_DIR", "./ml_outputs"))
    in_dir = Path(os.environ.get("BRIDGE_INPUT_DIR", "."))
    out_dir.mkdir(parents=True, exist_ok=True)

    features, labels = load_or_generate_dataset(
        in_dir,
        args.dataset,
        num_samples=args.num_samples,
        num_features=args.num_features,
        seed=args.seed,
    )
    x_train, y_train, x_val, y_val = split_dataset(features, labels, val_ratio=0.2, seed=args.seed)

    use_torch = False
    if args.backend == "torch":
        use_torch = True
    elif args.backend == "auto":
        try:
            import torch  # noqa: F401
            use_torch = True
        except ImportError:
            use_torch = False

    if use_torch:
        metrics, history = train_with_torch(x_train, y_train, x_val, y_val, args=args, out_dir=out_dir)
    else:
        metrics, history = train_with_stdlib(x_train, y_train, x_val, y_val, args=args, out_dir=out_dir)

    # Strictly numeric flat metrics.json consumed by colab_bridge.py emit_run_card()
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    history_path = out_dir / "training_history.json"
    history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

    print(f"[Train] Wrote metrics to {metrics_path}")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
