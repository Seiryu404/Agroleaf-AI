from __future__ import annotations

import json
from pathlib import Path

import mlflow
import torch

from model.common import ROOT, artifact_paths, build_model, mlflow_tracking_uri


def main() -> None:
    model_dir, metrics_dir, _ = artifact_paths()
    checkpoint_path = model_dir / "best_model.pth"
    labels_path = model_dir / "labels.json"
    metadata_path = model_dir / "model_metadata.json"

    required_files = [checkpoint_path, labels_path, metadata_path]
    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Checkpoint/metadata belum lengkap. File tidak ditemukan:\n- "
            + "\n- ".join(missing)
            + "\nJangan jalankan script ini sebelum model.train berhasil menyimpan checkpoint."
        )

    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    class_names = labels.get("class_names")
    if not isinstance(class_names, list) or not class_names:
        raise ValueError("labels.json tidak berisi daftar class_names yang valid.")

    model = build_model(num_classes=len(class_names))
    try:
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:  # compatibility with older PyTorch releases
        state_dict = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()

    tracking_uri = mlflow_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri)
    registered_model_name = metadata.get(
        "mlflow_registered_model_name", "AgroLeafAI-MobileNetV2"
    )

    print(f"Checkpoint : {checkpoint_path}")
    print(f"Classes    : {len(class_names)}")
    print(f"Best epoch : {metadata.get('best_epoch', 'unknown')}")
    print(f"Val macro-F1: {metadata.get('best_validation_macro_f1', 'unknown')}")
    print(f"MLflow URI : {tracking_uri}")
    print(f"Registry   : {registered_model_name}")

    with mlflow.start_run(run_name="register-existing-best-checkpoint"):
        mlflow.log_param("source_checkpoint", str(checkpoint_path.relative_to(ROOT)))
        mlflow.log_param("architecture", metadata.get("architecture", "MobileNetV2"))
        mlflow.log_param("num_classes", len(class_names))
        if metadata.get("best_epoch") is not None:
            mlflow.log_metric("best_epoch", float(metadata["best_epoch"]))
        if metadata.get("best_validation_macro_f1") is not None:
            mlflow.log_metric(
                "best_validation_macro_f1",
                float(metadata["best_validation_macro_f1"]),
            )

        mlflow.log_artifact(str(checkpoint_path), artifact_path="checkpoint")
        mlflow.log_artifact(str(labels_path), artifact_path="metadata")
        mlflow.log_artifact(str(metadata_path), artifact_path="metadata")

        model_info = mlflow.pytorch.log_model(
            pytorch_model=model,
            name="mobilenetv2-best-checkpoint",
            registered_model_name=registered_model_name,
            await_registration_for=60,
            serialization_format="pickle",
        )

    version = getattr(model_info, "registered_model_version", None)
    print("\nBerhasil mendaftarkan model ke MLflow Model Registry.")
    print(f"Registered model: {registered_model_name}")
    print(f"Model version   : {version or 'periksa MLflow UI'}")
    print("Checkpoint training tidak perlu dilatih ulang.")


if __name__ == "__main__":
    main()
