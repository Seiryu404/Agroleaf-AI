from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from dotenv import load_dotenv
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def read_train_config() -> dict[str, Any]:
    params_path = ROOT / "params.yaml"
    config: dict[str, Any] = {}
    if params_path.exists():
        with params_path.open("r", encoding="utf-8") as handle:
            config = (yaml.safe_load(handle) or {}).get("train", {})
    # Environment variables override params.yaml for container/CI runs.
    env_map = {
        "IMAGE_SIZE": ("image_size", int),
        "BATCH_SIZE": ("batch_size", int),
        "EPOCHS": ("epochs", int),
        "LEARNING_RATE": ("learning_rate", float),
        "WEIGHT_DECAY": ("weight_decay", float),
        "VAL_GROUP_FRACTION": ("val_group_fraction", float),
        "NUM_WORKERS": ("num_workers", int),
        "SEED": ("seed", int),
    }
    for env_name, (key, cast) in env_map.items():
        if os.getenv(env_name):
            config[key] = cast(os.environ[env_name])
    defaults = {
        "image_size": 224, "batch_size": 32, "epochs": 10,
        "learning_rate": 1e-3, "weight_decay": 1e-4,
        "val_group_fraction": 0.10, "num_workers": 2,
        "seed": 42, "patience": 3,
        "max_train_samples": 0, "max_val_samples": 0, "max_test_samples": 0,
    }
    defaults.update(config)
    if not 0.01 <= float(defaults["val_group_fraction"]) <= 0.4:
        raise ValueError("val_group_fraction must be between 0.01 and 0.4")
    return defaults


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(num_classes: int = 38) -> torch.nn.Module:
    # Proposal: training starts from random initialization (no pretrained ImageNet weights).
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = torch.nn.Linear(model.last_channel, num_classes)
    return model


def make_transforms(image_size: int, training: bool = False):
    ops = [transforms.Resize((image_size, image_size))]
    if training:
        ops.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=12),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.12),
        ])
    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    return transforms.Compose(ops)


def artifact_paths() -> tuple[Path, Path, Path]:
    model_dir = Path(os.getenv("MODEL_DIR", str(ROOT / "artifacts" / "model")))
    if not model_dir.is_absolute():
        model_dir = ROOT / model_dir
    metrics_dir = ROOT / "artifacts" / "metrics"
    model_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = Path(os.getenv("DATASET_DIR", str(ROOT / "data" / "plantvillage_color")))
    if not dataset_dir.is_absolute():
        dataset_dir = ROOT / dataset_dir
    return model_dir, metrics_dir, dataset_dir


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)


def mlflow_tracking_uri() -> str:
    return os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
