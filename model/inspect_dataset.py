from __future__ import annotations

import json
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
DATASET_DIR = Path("data/plantvillage_color")
if not DATASET_DIR.is_absolute():
    DATASET_DIR = ROOT / DATASET_DIR
MANIFEST = ROOT / "data" / "plantvillage_manifest.json"

if not MANIFEST.exists():
    raise SystemExit("Manifest belum ada. Jalankan `python -m model.download_dataset` terlebih dahulu.")

metadata = json.loads(MANIFEST.read_text(encoding="utf-8"))
print("Dataset:", metadata.get("dataset_repo"))
print("Resolved commit:", metadata.get("resolved_commit_sha"))
print("Image variant:", metadata.get("image_variant"))
print("Class count:", metadata.get("num_classes"))
print("Split counts:", metadata.get("splits"))
print("Index SHA256:", metadata.get("metadata_sha256"))
print("Class names:")
for index, class_name in enumerate(metadata.get("class_names", [])):
    print(f"  {index:02d}: {class_name}")

for split_name in ("train", "test"):
    index_path = DATASET_DIR / f"{split_name}.jsonl"
    if not index_path.exists():
        raise SystemExit(f"File index belum ada: {index_path}. Jalankan downloader kembali.")
    with index_path.open("r", encoding="utf-8") as handle:
        first = next((line for line in handle if line.strip()), None)
    if first is None:
        raise SystemExit(f"Index {split_name} kosong: {index_path}")
    sample = json.loads(first)
    image_path = Path(sample["image"])
    print(f"\n[{split_name}] first record:")
    print("  class:", sample["class_name"])
    print("  label id:", sample["label"])
    print("  leaf id:", sample["leaf_id"])
    print("  image exists:", image_path.is_file(), "-", image_path)
