from __future__ import annotations

"""Download PlantVillage color images and create portable JSONL indexes.

This downloader intentionally avoids `datasets.load_dataset()`. The current
Hugging Face repository script has changed its builder configuration metadata
across revisions, while its raw archive and official split lists are stable.
We download the data archive, the official color train/test lists, and the leaf
mapping at one resolved commit, then derive the fields required by AgroLeaf AI.
"""

import ast
import hashlib
import json
import os
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def get_class_names(script_path: Path) -> list[str]:
    """Read the upstream class ordering without executing the remote script."""
    source = script_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "_CLASS_NAMES"
            for target in node.targets
        ):
            names = ast.literal_eval(node.value)
            if isinstance(names, list) and all(isinstance(item, str) for item in names):
                return names
    raise RuntimeError("Could not find a literal _CLASS_NAMES list in the upstream plant_village.py")


def extract_color_images(zip_path: Path, destination: Path) -> int:
    """Extract only raw/color files from data.zip; avoid grayscale/segmented copies."""
    destination.mkdir(parents=True, exist_ok=True)
    expected_prefix = "raw/color/"
    extracted = 0
    with zipfile.ZipFile(zip_path) as archive:
        members = [
            member for member in archive.infolist()
            if not member.is_dir() and member.filename.replace("\\", "/").startswith(expected_prefix)
        ]
        if not members:
            sample_names = [item.filename for item in archive.infolist()[:20]]
            raise RuntimeError(
                "No raw/color images were found inside data.zip. "
                f"Sample archive paths: {sample_names}"
            )
        for member in members:
            relative = PurePosixPath(member.filename)
            if relative.is_absolute() or ".." in relative.parts:
                raise RuntimeError(f"Unsafe path in dataset archive: {member.filename}")
            target = destination.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() or target.stat().st_size != member.file_size:
                with archive.open(member) as src, target.open("wb") as dst:
                    while chunk := src.read(1024 * 1024):
                        dst.write(chunk)
            extracted += 1
    return extracted


def normalize_leaf_id(file_rel_path: str, leaf_map: dict) -> tuple[str, str]:
    """Mirror the grouping convention documented in the upstream dataset script."""
    parts = file_rel_path.replace("\\", "/").split("/")
    if len(parts) < 4 or parts[0] != "raw" or parts[1] != "color":
        raise ValueError(f"Unexpected color split path: {file_rel_path}")

    class_name = parts[2]
    file_name = parts[3]
    image_identifier = file_name.replace("_final_masked", "")
    if "___" in image_identifier:
        image_identifier = image_identifier.split("___")[-1]
    image_identifier = image_identifier.split("copy")[0]
    image_identifier = re.sub(r"\.(jpg|jpeg|png)$", "", image_identifier, flags=re.IGNORECASE).strip()

    lookup_key = image_identifier.lower().strip()
    leaf_id = f"fallback_{image_identifier}"
    suggestions = leaf_map.get(lookup_key)
    if suggestions:
        if len(suggestions) == 1:
            leaf_id = suggestions[0]
        else:
            matched = next((item for item in suggestions if class_name in item), None)
            if matched:
                leaf_id = matched
    return class_name, str(leaf_id)


def create_split_index(
    split_file: Path,
    image_root: Path,
    output_jsonl: Path,
    class_to_id: dict[str, int],
    leaf_map: dict,
) -> tuple[int, str]:
    rows = 0
    digest = hashlib.sha256()
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with split_file.open("r", encoding="utf-8") as src, output_jsonl.open("w", encoding="utf-8") as dst:
        for raw_line in src:
            file_rel_path = raw_line.strip().replace("\\", "/")
            if not file_rel_path:
                continue
            class_name, leaf_id = normalize_leaf_id(file_rel_path, leaf_map)
            if class_name not in class_to_id:
                raise RuntimeError(f"Unknown class {class_name!r} found in {split_file.name}")
            image_path = image_root.joinpath(*PurePosixPath(file_rel_path).parts)
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Image listed in {split_file.name} was not extracted: {image_path}. "
                    "Check the data.zip archive and retry the download."
                )
            row = {
                "image": str(image_path.resolve()),
                "image_path": file_rel_path,
                "label": class_to_id[class_name],
                "class_name": class_name,
                "leaf_id": leaf_id,
            }
            serialized = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
            dst.write(serialized + "\n")
            digest.update(serialized.encode("utf-8"))
            digest.update(b"\n")
            rows += 1
    return rows, digest.hexdigest()


def main() -> None:
    repo_id = os.getenv("PLANTVILLAGE_REPO", "mohanty/PlantVillage")
    requested_revision = os.getenv("PLANTVILLAGE_REVISION", "main").strip()
    requested_config = os.getenv("PLANTVILLAGE_CONFIG", "color").strip().lower()
    if requested_config not in {"color", "default"}:
        raise ValueError(
            f"This AgroLeaf AI pipeline expects RGB/color images. Set PLANTVILLAGE_CONFIG=color or default, got {requested_config!r}."
        )

    output_dir = Path(os.getenv("DATASET_DIR", str(ROOT / "data" / "plantvillage_color")))
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir

    print(f"Resolving {repo_id}@{requested_revision} ...")
    info = HfApi().dataset_info(repo_id=repo_id, revision=requested_revision)
    resolved_sha = info.sha
    print(f"Resolved dataset commit: {resolved_sha}")
    print("Using repository raw RGB image archive and official color train/test split lists.")
    print("The Hugging Face builder config is bypassed to avoid config/schema drift.")
    print("First download is about 2.2 GB; Hugging Face Hub cache supports resuming downloads.")

    # Use Hugging Face's standard cache so files already fetched by a previous
    # attempt can be reused instead of downloading the 2.2 GB archive again.
    download_args = {
        "repo_id": repo_id,
        "repo_type": "dataset",
        "revision": resolved_sha,
    }

    files = {
        "archive": "data.zip",
        "train_list": "splits/color_train.txt",
        "test_list": "splits/color_test.txt",
        "leaf_map": "leaf_grouping/leaf-map.json",
        "dataset_script": "plant_village.py",
    }
    downloaded: dict[str, Path] = {}
    for key, filename in files.items():
        print(f"Downloading/verifying {filename} ...")
        downloaded[key] = Path(hf_hub_download(filename=filename, **download_args))

    class_names = get_class_names(downloaded["dataset_script"])
    if len(class_names) != 38:
        raise RuntimeError(f"Expected 38 classes from dataset metadata, found {len(class_names)}")
    class_to_id = {name: index for index, name in enumerate(class_names)}
    leaf_map = json.loads(downloaded["leaf_map"].read_text(encoding="utf-8"))

    image_root = output_dir
    image_count = extract_color_images(downloaded["archive"], image_root)
    train_count, train_digest = create_split_index(
        downloaded["train_list"], image_root, output_dir / "train.jsonl", class_to_id, leaf_map
    )
    test_count, test_digest = create_split_index(
        downloaded["test_list"], image_root, output_dir / "test.jsonl", class_to_id, leaf_map
    )

    all_index_digest = hashlib.sha256((train_digest + test_digest).encode("utf-8")).hexdigest()
    manifest = {
        "dataset_repo": repo_id,
        "configuration": "color",
        "requested_configuration": requested_config,
        "image_variant": "RGB/color",
        "requested_revision": requested_revision,
        "resolved_commit_sha": resolved_sha,
        "license_from_dataset_card": "cc-by-sa-3.0",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "splits": {"train": train_count, "test": test_count},
        "total_rows": train_count + test_count,
        "num_classes": len(class_names),
        "class_names": class_names,
        "color_images_extracted": image_count,
        "archive_sha256": sha256_file(downloaded["archive"]),
        "train_index_sha256": train_digest,
        "test_index_sha256": test_digest,
        "metadata_sha256": all_index_digest,
        "index_format": "JSONL with image absolute path, image_path, integer label, class_name, and leaf_id",
        "note": "Train/test membership follows the upstream color split files. Actual counts are read from these files; audit counts before reporting.",
    }
    manifest_path = ROOT / "data" / "plantvillage_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps({
        "dataset_dir": str(output_dir),
        "manifest": str(manifest_path),
        "splits": manifest["splits"],
        "classes": len(class_names),
        "images_extracted": image_count,
        "revision": resolved_sha,
    }, indent=2))
    print("Dataset preparation completed.")
    print("Next: run `dvc add data/plantvillage_color` to version the local dataset and split indexes.")


if __name__ == "__main__":
    main()
