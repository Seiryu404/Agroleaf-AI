from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import mlflow
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from model.common import ROOT, artifact_paths, build_model, get_device, read_train_config, seed_everything, write_json, mlflow_tracking_uri
from model.data import PlantVillageTorchDataset, grouped_train_validation_indices, limit_indices, load_plantvillage


def run_epoch(model, loader, criterion, device, optimizer=None, num_classes: int = 38):
    training = optimizer is not None
    model.train(training)
    losses, true_labels, predictions = [], [], []
    for images, labels in tqdm(loader, leave=False):
        images = images.to(device)
        labels = labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
        losses.append(float(loss.item()))
        predictions.extend(logits.argmax(dim=1).detach().cpu().numpy().tolist())
        true_labels.extend(labels.detach().cpu().numpy().tolist())
    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "accuracy": float(accuracy_score(true_labels, predictions)),
        "macro_precision": float(precision_score(true_labels, predictions, labels=list(range(num_classes)), average="macro", zero_division=0)),
        "macro_recall": float(recall_score(true_labels, predictions, labels=list(range(num_classes)), average="macro", zero_division=0)),
        "macro_f1": float(f1_score(true_labels, predictions, labels=list(range(num_classes)), average="macro", zero_division=0)),
    }


def main():
    config = read_train_config()
    seed_everything(int(config["seed"]))
    torch.set_num_threads(int(os.getenv("TORCH_NUM_THREADS", "4")))
    model_dir, metrics_dir, dataset_dir = artifact_paths()
    dataset, class_names = load_plantvillage(dataset_dir)
    train_split = dataset["train"]
    train_idx, val_idx = grouped_train_validation_indices(
        train_split, float(config["val_group_fraction"]), int(config["seed"])
    )
    train_idx = limit_indices(train_idx, int(config.get("max_train_samples", 0)), int(config["seed"]))
    val_idx = limit_indices(val_idx, int(config.get("max_val_samples", 0)), int(config["seed"]) + 1)

    train_ds = PlantVillageTorchDataset(train_split, train_idx, int(config["image_size"]), training=True)
    val_ds = PlantVillageTorchDataset(train_split, val_idx, int(config["image_size"]), training=False)
    batch_size = int(config["batch_size"])
    workers = int(config["num_workers"])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=torch.cuda.is_available())

    device = get_device()
    model = build_model(num_classes=len(class_names)).to(device)
    manifest_path = ROOT / "data" / "plantvillage_manifest.json"
    dataset_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        git_commit = "unknown"
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["learning_rate"]), weight_decay=float(config["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)

    mlflow.set_tracking_uri(mlflow_tracking_uri())
    mlflow.set_experiment("AgroLeafAI-MobileNetV2-38Class")
    best_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    started = time.perf_counter()

    with mlflow.start_run(run_name="mobilenetv2-from-scratch") as run:
        mlflow.log_params({
            **{k: v for k, v in config.items() if isinstance(v, (str, int, float, bool))},
            "architecture": "MobileNetV2", "weights_init": "random", "num_classes": len(class_names),
            "train_rows_after_group_split": len(train_ds), "validation_rows": len(val_ds),
            "official_test_rows_not_used_for_training": len(dataset["test"]), "device": str(device),
            "dataset_repo": dataset_manifest.get("dataset_repo", "mohanty/PlantVillage"),
            "dataset_revision": dataset_manifest.get("resolved_commit_sha", "unknown"),
            "dataset_metadata_sha256": dataset_manifest.get("metadata_sha256", "unknown"),
            "git_commit": git_commit,
        })
        for epoch in range(1, int(config["epochs"]) + 1):
            epoch_start = time.perf_counter()
            train_metrics = run_epoch(model, train_loader, criterion, device, optimizer, num_classes=len(class_names))
            val_metrics = run_epoch(model, val_loader, criterion, device, num_classes=len(class_names))
            scheduler.step(val_metrics["macro_f1"])
            current_lr = float(optimizer.param_groups[0]["lr"])
            log_metrics = {f"train_{k}": v for k, v in train_metrics.items()}
            log_metrics.update({f"validation_{k}": v for k, v in val_metrics.items()})
            log_metrics["learning_rate"] = current_lr
            log_metrics["epoch_seconds"] = time.perf_counter() - epoch_start
            mlflow.log_metrics(log_metrics, step=epoch)
            print(f"Epoch {epoch}/{config['epochs']} | train loss={train_metrics['loss']:.4f} | val acc={val_metrics['accuracy']:.4f} | val macro-F1={val_metrics['macro_f1']:.4f}")

            if val_metrics["macro_f1"] > best_f1:
                best_f1 = val_metrics["macro_f1"]
                best_epoch = epoch
                epochs_without_improvement = 0
                torch.save(model.state_dict(), model_dir / "best_model.pth")
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= int(config["patience"]):
                    print("Early stopping: validation macro-F1 did not improve.")
                    break

        # Reload the checkpoint selected by validation macro-F1 before writing final validation metrics.
        try:
            best_state = torch.load(model_dir / "best_model.pth", map_location=device, weights_only=True)
        except TypeError:
            best_state = torch.load(model_dir / "best_model.pth", map_location=device)
        model.load_state_dict(best_state)
        final_val = run_epoch(model, val_loader, criterion, device, num_classes=len(class_names))
        checkpoint_sha256 = hashlib.sha256((model_dir / "best_model.pth").read_bytes()).hexdigest()
        metadata = {
            "architecture": "MobileNetV2", "weights_init": "random", "num_classes": len(class_names),
            "image_size": int(config["image_size"]), "normalization_mean": [0.485, 0.456, 0.406],
            "normalization_std": [0.229, 0.224, 0.225], "best_epoch": best_epoch,
            "best_validation_macro_f1": best_f1, "mlflow_run_id": run.info.run_id,
            "mlflow_registered_model_name": "AgroLeafAI-MobileNetV2",
            "checkpoint_sha256": checkpoint_sha256,
            "dataset_repo": dataset_manifest.get("dataset_repo", "mohanty/PlantVillage"),
            "dataset_revision": dataset_manifest.get("resolved_commit_sha", "unknown"),
            "dataset_metadata_sha256": dataset_manifest.get("metadata_sha256", "unknown"),
            "git_commit": git_commit,
            "device": str(device), "class_names": class_names,
        }
        write_json(model_dir / "labels.json", {"class_names": class_names})
        write_json(model_dir / "model_metadata.json", metadata)
        validation_metrics = {"best_epoch": best_epoch, "best_validation_macro_f1": best_f1, **final_val,
                             "train_rows": len(train_ds), "validation_rows": len(val_ds), "train_seconds": time.perf_counter() - started}
        write_json(metrics_dir / "validation_metrics.json", validation_metrics)
        mlflow.log_artifact(str(model_dir / "best_model.pth"), artifact_path="model")
        mlflow.log_artifact(str(model_dir / "labels.json"), artifact_path="model")
        mlflow.log_artifact(str(model_dir / "model_metadata.json"), artifact_path="model")
        mlflow.log_dict(validation_metrics, "validation_metrics.json")
        # Register the selected best checkpoint as a versioned PyTorch model in MLflow Model Registry.
        # `artifact_path` remains accepted by MLflow 2.x/3.x (deprecated in favor of `name` in current docs).
        # Store a CPU copy in the registry so the serialized model is not tied to a CUDA device.
        model.cpu()
        registered_info = mlflow.pytorch.log_model(
            model,
            name="mobilenetv2-best",
            registered_model_name="AgroLeafAI-MobileNetV2",
            await_registration_for=60,
            serialization_format="pickle",
        )
        registry_version = getattr(registered_info, "registered_model_version", None)
        if registry_version is not None:
            metadata["mlflow_registered_model_version"] = int(registry_version)
            write_json(model_dir / "model_metadata.json", metadata)
            mlflow.log_artifact(str(model_dir / "model_metadata.json"), artifact_path="model")
        print(f"Registered model version: {registry_version or 'see MLflow UI'}")
        print(json.dumps(validation_metrics, indent=2))
        print(f"Saved best checkpoint to {model_dir / 'best_model.pth'}")


if __name__ == "__main__":
    main()
