from __future__ import annotations

import json
import os
import time

import mlflow
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

from model.common import artifact_paths, build_model, get_device, read_train_config, seed_everything, write_json, mlflow_tracking_uri
from model.data import PlantVillageTorchDataset, limit_indices, load_plantvillage


def main():
    config = read_train_config()
    seed_everything(int(config["seed"]))
    torch.set_num_threads(int(os.getenv("TORCH_NUM_THREADS", "4")))
    model_dir, metrics_dir, dataset_dir = artifact_paths()
    checkpoint = model_dir / "best_model.pth"
    labels_file = model_dir / "labels.json"
    if not checkpoint.exists() or not labels_file.exists():
        raise FileNotFoundError("Model artifacts missing. Run `python -m model.train` first.")
    dataset, dataset_class_names = load_plantvillage(dataset_dir)
    saved_labels = json.loads(labels_file.read_text(encoding="utf-8"))["class_names"]
    if saved_labels != dataset_class_names:
        raise RuntimeError("Checkpoint label order differs from downloaded dataset label order")
    test_split = dataset["test"]
    test_idx = limit_indices(np.arange(len(test_split)), int(config.get("max_test_samples", 0)), int(config["seed"]) + 2)
    test_ds = PlantVillageTorchDataset(test_split, test_idx, int(config["image_size"]), training=False)
    device = get_device()
    loader = DataLoader(
        test_ds,
        batch_size=8,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
)
    model = build_model(num_classes=len(saved_labels)).to(device)
    try:
        state = torch.load(checkpoint, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()

    y_true, y_pred = [], []
    with torch.inference_mode():
        for images, labels in tqdm(loader, desc="Evaluating official test split"):
            logits = model(images.to(device))
            y_pred.extend(logits.argmax(dim=1).cpu().numpy().tolist())
            y_true.extend(labels.numpy().tolist())

    manifest_path = (dataset_dir.parent / "plantvillage_manifest.json")
    dataset_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "test_rows": len(test_ds), "num_classes": len(saved_labels), "device": str(device),
        "dataset_revision": dataset_manifest.get("resolved_commit_sha", "unknown"),
    }
    report = classification_report(y_true, y_pred, labels=list(range(len(saved_labels))), target_names=saved_labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(saved_labels))))
    write_json(metrics_dir / "test_metrics.json", metrics)
    write_json(metrics_dir / "classification_report.json", report)
    np.savetxt(metrics_dir / "confusion_matrix.csv", cm, delimiter=",", fmt="%d")

    fig, ax = plt.subplots(figsize=(18, 16))
    image = ax.imshow(cm, interpolation="nearest")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set(title="AgroLeaf AI — PlantVillage Test Confusion Matrix", xlabel="Predicted label", ylabel="True label")
    ax.set_xticks(range(len(saved_labels)), labels=saved_labels, rotation=90, fontsize=6)
    ax.set_yticks(range(len(saved_labels)), labels=saved_labels, fontsize=6)
    fig.tight_layout()
    fig.savefig(metrics_dir / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    # Single-image latency benchmark (CPU/GPU noted explicitly; the proposal target is CPU-specific).
    first_batch, _ = next(iter(loader))
    sample = first_batch[:1].to(device)
    latency_samples = []
    with torch.inference_mode():
        for _ in range(10):
            _ = model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize()
        for _ in range(min(200, len(test_ds))):
            start = time.perf_counter()
            _ = model(sample)
            if device.type == "cuda":
                torch.cuda.synchronize()
            latency_samples.append((time.perf_counter() - start) * 1000.0)
    metrics["single_image_latency_median_ms"] = float(np.median(latency_samples))
    metrics["single_image_latency_p95_ms"] = float(np.percentile(latency_samples, 95))
    metrics["latency_benchmark_device"] = str(device)
    write_json(metrics_dir / "test_metrics.json", metrics)

    mlflow.set_tracking_uri(mlflow_tracking_uri())
    mlflow.set_experiment("AgroLeafAI-MobileNetV2-38Class")
    with mlflow.start_run(run_name="official-test-evaluation"):
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        mlflow.log_artifact(str(metrics_dir / "test_metrics.json"), artifact_path="test")
        mlflow.log_artifact(str(metrics_dir / "classification_report.json"), artifact_path="test")
        mlflow.log_artifact(str(metrics_dir / "confusion_matrix.png"), artifact_path="test")
    print(json.dumps(metrics, indent=2))
    print(f"Test metrics saved to {metrics_dir}")


if __name__ == "__main__":
    main()
