from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset
from PIL import Image

from model.common import make_transforms


class PlantVillageSplit:
    """Small JSONL-backed split compatible with the training/evaluation code."""

    def __init__(self, index_file: Path, class_names: list[str]):
        self.rows: list[dict] = []
        with index_file.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if line.strip():
                    try:
                        self.rows.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        raise RuntimeError(f"Invalid JSONL at {index_file}:{line_number}: {exc}") from exc
        self.column_names = ["image", "image_path", "label", "class_name", "leaf_id"]
        self.features = {"label": SimpleNamespace(names=class_names)}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index):
        if isinstance(index, str):
            return [row[index] for row in self.rows]
        return self.rows[index]


class PlantVillageTorchDataset(Dataset):
    def __init__(self, split: PlantVillageSplit, indices: list[int] | np.ndarray, image_size: int, training: bool = False):
        self.dataset = split
        self.indices = list(map(int, indices))
        self.transform = make_transforms(image_size=image_size, training=training)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        row = self.dataset[self.indices[index]]
        image_path = Path(row["image"])
        if not image_path.is_file():
            raise FileNotFoundError(f"Image path in dataset index does not exist: {image_path}")
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        tensor = self.transform(image)
        label = int(row["label"])
        return tensor, label


def load_plantvillage(dataset_dir: Path):
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_dir}. Run `python -m model.download_dataset` first."
        )
    manifest_path = dataset_dir.parent / "plantvillage_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}. Re-run the dataset downloader.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    class_names = manifest.get("class_names", [])
    if len(class_names) != 38:
        raise RuntimeError(f"Expected 38 classes in dataset manifest, found {len(class_names)}")

    train_file = dataset_dir / "train.jsonl"
    test_file = dataset_dir / "test.jsonl"
    if not train_file.exists() or not test_file.exists():
        raise FileNotFoundError(
            f"Dataset index files are missing under {dataset_dir}. Re-run `python -m model.download_dataset`."
        )
    dataset = {
        "train": PlantVillageSplit(train_file, class_names),
        "test": PlantVillageSplit(test_file, class_names),
    }
    if len(dataset["train"]) == 0 or len(dataset["test"]) == 0:
        raise RuntimeError("PlantVillage train/test index is empty. Re-run the dataset downloader.")
    return dataset, class_names


def grouped_train_validation_indices(train_split, val_fraction: float, seed: int):
    groups = np.asarray(train_split["leaf_id"])
    indices = np.arange(len(train_split))
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_indices, val_indices = next(splitter.split(indices, groups=groups))
    train_group_ids = set(groups[train_indices].tolist())
    val_group_ids = set(groups[val_indices].tolist())
    overlap = train_group_ids.intersection(val_group_ids)
    if overlap:
        raise RuntimeError("Data leakage detected: leaf_id appears in both train and validation")
    return train_indices, val_indices


def limit_indices(indices, limit: int, seed: int):
    if not limit or limit <= 0 or len(indices) <= limit:
        return indices
    rng = np.random.default_rng(seed)
    chosen = rng.choice(indices, size=limit, replace=False)
    return np.sort(chosen)
