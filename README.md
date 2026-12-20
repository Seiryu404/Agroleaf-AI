# AgroLeaf AI

Prototipe aplikasi web untuk klasifikasi awal daun sehat/penyakit tanaman menggunakan **MobileNetV2 38 kelas** dari dataset **PlantVillage konfigurasi `color`**. Sistem ini mengikuti proposal UAS Sistem Operasi Kelompok 5: model dilatih sendiri dari bobot acak, inference berjalan sebagai service self-hosted, dan aplikasi dipisah menjadi Frontend, Backend, AI Inference, PostgreSQL, serta MLflow Tracking. Prometheus dan Grafana digunakan untuk observability.

> **Batas penggunaan:** model hanya mengenali 38 label pada PlantVillage. Dataset diambil pada kondisi relatif terkontrol. Hasil aplikasi adalah skrining awal, bukan diagnosis ahli atau rekomendasi pestisida. Foto lapangan dengan latar, pencahayaan, atau tanaman berbeda bisa menghasilkan prediksi keliru.

## 1. Arsitektur yang dibuat

```text
Browser
  |
  v
Frontend React + Nginx (8080)
  |
  v
Backend FastAPI (8000) -----> PostgreSQL (5432)
  |
  v
AI Model Inference FastAPI (8001) <---- model artifacts (best_model.pth + labels.json)

Training script (lokal) -----> MLflow Tracking Server (5000) -----> PostgreSQL database `mlflow`
          |
          +---- DVC: versioning dataset dan pipeline

Prometheus (9090) scrapes Backend + Inference; Grafana (3000) menampilkan dashboard.
```

Lima service inti pada proposal:

1. **Frontend Service** — React + Nginx.
2. **Backend API Service** — FastAPI, validasi gambar, pemanggilan model, penyimpanan metadata.
3. **AI Model Inference Service** — PyTorch MobileNetV2 38 kelas.
4. **Database Service** — PostgreSQL untuk riwayat pemeriksaan dan backend store MLflow pada database terpisah.
5. **MLOps Tracking Service** — MLflow Tracking Server; DVC dijalankan sebagai CLI dalam workflow dataset/training.

Prometheus dan Grafana merupakan komponen monitoring pendukung.

## 2. Prasyarat

- Python 3.11 (disarankan), pip, Git.
- Docker Desktop dengan Docker Compose v2.
- Node.js 20+ hanya jika ingin menjalankan frontend di development mode.
- Untuk Kubernetes: Minikube, kubectl, dan `metrics-server`.
- Dataset membutuhkan ruang disk sekitar beberapa GB. Dataset tidak disertakan dalam repository/ZIP.

## 3. Persiapan konfigurasi

```bash
cp .env.example .env
```

Pada Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Ubah password pada `.env` sebelum menjalankan sistem. Nilai contoh hanya untuk pengembangan lokal, bukan produksi.

## 4. Unduh dan audit PlantVillage

Proposal menggunakan Hugging Face `mohanty/PlantVillage`, varian RGB/color dan split resmi `train` serta `test`. Untuk menghindari perubahan schema atau `BuilderConfig` pada `datasets.load_dataset()`, downloader project **tidak memanggil `load_dataset()`**. Downloader menyelesaikan satu commit SHA, kemudian mengunduh `data.zip`, `splits/color_train.txt`, `splits/color_test.txt`, `leaf_grouping/leaf-map.json`, dan `plant_village.py` pada commit yang sama. Gambar yang diekstrak dibatasi pada `raw/color/`; keanggotaan train/test tetap mengikuti file split resmi.

```powershell
python -m model.download_dataset
```

File hasil yang diharapkan:

```text
data/plantvillage_color/
├── raw/color/<class>/<image>.jpg
├── train.jsonl
└── test.jsonl

data/plantvillage_manifest.json
```

Setiap baris JSONL berisi path gambar, path relatif, ID kelas, nama kelas, dan `leaf_id`. `leaf_id` dihitung mengikuti aturan pada script upstream sehingga data training dapat dibagi menjadi train/validation berdasarkan kelompok daun. Split test resmi tidak dipakai untuk training. Manifest mencatat commit SHA, jumlah data aktual, daftar 38 kelas, serta checksum arsip dan indeks.

Unduhan pertama sekitar 2.2 GB. File `data.zip` diambil melalui cache standar Hugging Face Hub agar dapat dilanjutkan/digunakan ulang jika proses sebelumnya sudah mengunduh file tersebut. Pastikan ruang disk cukup untuk arsip cache dan gambar hasil ekstraksi.

Untuk memeriksa hasil unduhan dan contoh record:

```powershell
python -m model.inspect_dataset
```

Jika muncul error lama `BuilderConfig 'color' not found` atau kolom `image/label/leaf_id` tidak ditemukan, pastikan folder project yang dibuka adalah versi terbaru. Downloader versi ini tidak menggunakan `datasets.load_dataset()`, jadi nama builder config tidak lagi memengaruhi proses. Warning HF token hanya berpengaruh pada limit/kecepatan unduhan; warning Windows symlink hanya berarti cache dapat memakai ruang disk lebih besar.

## 5. Versioning dataset dengan DVC

Setelah dataset terunduh, pastikan folder proyek sudah menjadi Git repository (jalankan sekali):

```bash
git init
```

Kemudian inisialisasi dan konfigurasi DVC:

```bash
dvc init
dvc remote add -d localstore ../agroleaf-dvc-storage
dvc add data/plantvillage_color
```

Tambahkan `data/plantvillage_color.dvc`, `.gitignore`, `.dvc/config` dan `data/plantvillage_manifest.json` ke Git. Remote DVC pada contoh ini adalah folder lokal di luar repository; kelompok dapat menggantinya dengan storage bersama yang disepakati. Jangan commit file gambar mentah ke Git.

```bash
git add .dvc .dvcignore data/plantvillage_color.dvc data/plantvillage_manifest.json .gitignore
git commit -m "Track PlantVillage dataset with DVC"
dvc push
```

## 6. Jalankan MLflow dan PostgreSQL

Untuk training, MLflow harus dapat diakses dari komputer host pada `http://localhost:5000`.

```bash
docker compose up -d db mlflow
```

UI MLflow: <http://localhost:5000>.

## 7. Training MobileNetV2 (dilatih dari bobot acak)

```bash
python -m model.train
```

Training menggunakan split `train` dari PlantVillage; validation dipilih dari bagian train dengan `leaf_id` sebagai group. Split resmi `test` **tidak digunakan saat training**.

Parameter dapat diubah pada `params.yaml` atau melalui environment variables. Secara default model dilatih di CPU bila GPU CUDA tidak tersedia. Training MobileNetV2 dari awal pada CPU dapat membutuhkan waktu lama; gunakan GPU jika tersedia dan tetap catat spesifikasinya.

Output:

- `artifacts/model/best_model.pth`
- `artifacts/model/labels.json`
- `artifacts/model/model_metadata.json`
- `artifacts/metrics/validation_metrics.json`

Eksperimen, parameter, metrik, dan checkpoint dicatat ke MLflow. Pastikan `MLFLOW_TRACKING_URI=http://localhost:5000` (default dalam `.env`).

## 8. Evaluasi test resmi

Jalankan setelah training selesai:

```bash
python -m model.evaluate
```

Script ini memuat checkpoint terbaik, mengevaluasi split resmi `test`, lalu menghasilkan accuracy, macro-precision, macro-recall, macro-F1, classification report, confusion matrix, dan latency median/p95.

Output berada di `artifacts/metrics/`. Target proposal (accuracy >= 0.85, macro-F1 >= 0.85, median latency <= 2 detik pada CPU uji) adalah **target eksperimen, bukan hasil yang dijamin**. Laporkan nilai aktual.

## 9. Jalankan seluruh stack dengan Docker Compose

Pastikan file model tersedia. Kemudian:

```bash
docker compose up --build -d
```

Akses:

- AgroLeaf AI: <http://localhost:8080>
- Backend API docs: <http://localhost:8000/docs>
- Inference health: <http://localhost:8001/health/ready>
- MLflow: <http://localhost:5000>
- Prometheus: <http://localhost:9090>
- Grafana: <http://localhost:3000> (default lokal `admin` / password pada `.env`)

Tanpa checkpoint, inference service tetap dapat hidup tetapi readiness akan bernilai `503` dan permintaan prediksi akan diberi pesan bahwa model belum tersedia. Ini disengaja agar container bisa dibangun sebelum training.

Untuk menghentikan stack:

```bash
docker compose down
```

Untuk menghapus juga volume database/artefak (HATI-HATI, data hilang):

```bash
docker compose down -v
```

### Opsional: build dan push image ke registry

```bash
REGISTRY=ghcr.io/USERNAME/agroleaf-ai VERSION=v1.0.0 bash scripts/push-images.sh
```

Login terlebih dahulu dengan `docker login` dan pastikan token registry memiliki izin push. Jangan menyimpan token/password dalam repository.

## 10. Kubernetes pada Minikube

Build image ke Docker daemon Minikube:

```bash
minikube start --driver=docker --cpus=4 --memory=8192
minikube addons enable metrics-server
minikube image build -t agroleaf-frontend:local -f docker/frontend.Dockerfile .
minikube image build -t agroleaf-backend:local -f docker/backend.Dockerfile .
minikube image build -t agroleaf-inference:local -f docker/inference.Dockerfile .
minikube image build -t agroleaf-postgres:local -f docker/db.Dockerfile .
minikube image build -t agroleaf-mlflow:local -f docker/mlflow.Dockerfile .
```

Periksa/edit password di `k8s/secret.yaml`, lalu deploy:

```bash
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/configmaps.yaml
kubectl apply -f k8s/secret.yaml
kubectl apply -f k8s/storage.yaml
kubectl apply -f k8s/postgres.yaml
kubectl apply -f k8s/mlflow.yaml
kubectl apply -f k8s/inference.yaml
kubectl apply -f k8s/backend.yaml
kubectl apply -f k8s/frontend.yaml
kubectl apply -f k8s/grafana-dashboard.yaml
kubectl apply -f k8s/monitoring.yaml
kubectl apply -f k8s/hpa.yaml
```

### Salin model ke PersistentVolumeClaim Kubernetes

Kubernetes tidak otomatis membaca folder `artifacts/model` di host. Setelah PVC dibuat, jalankan pod loader sementara:

```bash
kubectl apply -f k8s/model-loader.yaml
kubectl wait --for=condition=Ready pod/agroleaf-model-loader --timeout=120s
kubectl cp artifacts/model/best_model.pth agroleaf-model-loader:/models/best_model.pth
kubectl cp artifacts/model/labels.json agroleaf-model-loader:/models/labels.json
kubectl cp artifacts/model/model_metadata.json agroleaf-model-loader:/models/model_metadata.json
kubectl delete -f k8s/model-loader.yaml
kubectl rollout restart deployment/agroleaf-inference -n agroleaf
```

Lihat hasil:

```bash
kubectl get pods -n agroleaf
kubectl get svc -n agroleaf
kubectl get hpa -n agroleaf
kubectl top pods -n agroleaf
minikube service frontend -n agroleaf
```

Frontend menggunakan NodePort `30080`. Untuk HPA, pastikan `metrics-server` aktif dan resource requests di `k8s/inference.yaml` sudah diperbarui berdasarkan profiling. Nilai pada manifest adalah baseline awal untuk percobaan lokal, bukan hasil profiling final.

### Bukti self-healing

```bash
kubectl get pods -n agroleaf -w
kubectl delete pod -n agroleaf -l app=agroleaf-backend
```

Deployment akan membuat Pod pengganti. Simpan screenshot/perintah dan hasilnya untuk dokumentasi.

## 11. Load test dan Resource Management

Pilih satu gambar JPG/PNG dari dataset lokal sebagai fixture. Jalankan sistem, lalu:

```bash
pip install -r experiments/requirements.txt
TEST_IMAGE=/path/to/leaf.jpg locust -f experiments/locustfile.py --host http://localhost:8000
```

PowerShell:

```powershell
$env:TEST_IMAGE="C:\\path\\to\\leaf.jpg"
locust -f experiments/locustfile.py --host http://localhost:8000
```

Di UI Locust, gunakan jumlah user, spawn rate, dan durasi yang sama untuk setiap konfigurasi. Untuk eksperimen CPU/memori, ubah requests/limits inference setelah profiling baseline (contoh skenario 2 = +50%, skenario 3 = +100%), jaga replica tetap satu saat membandingkan alokasi resource, ulangi minimal tiga kali, lalu lakukan uji HPA terpisah. Catat latency mean/median/p95/p99, throughput, error, CPU, memori, throttling, restart, OOMKilled, dan jumlah replica.

File hasil eksperimen simpan di `experiments/results/` atau `artifacts/metrics/`.

## 12. Struktur repository

```text
agroleaf-ai/
├── backend/                 # FastAPI + PostgreSQL history
├── inference/               # Self-hosted MobileNetV2 inference API
├── frontend/                # React web interface
├── model/                   # Download, train, evaluate, preprocessing
├── docker/                  # Multi-stage Dockerfiles
├── db/init/                 # PostgreSQL init scripts
├── k8s/                     # Minikube manifests, HPA, PVC, probes
├── mlops/                   # MLflow settings / notes
├── monitoring/              # Prometheus, Grafana provisioning
├── experiments/             # Locust load test
├── scripts/                 # Helper scripts
├── artifacts/               # Local model and metrics (not committed)
├── data/                    # Dataset DVC-managed (not committed)
├── docker-compose.yml
├── dvc.yaml
└── params.yaml
```

## 13. Pembagian kerja (sesuai proposal)

- **Mochammad Nasrudin:** audit PlantVillage, preprocessing, training/evaluasi MobileNetV2, MLflow eksperimen, DVC dataset, checkpoint model.
- **Muhammad Ferdiansyah:** React, FastAPI backend, PostgreSQL history, validasi upload, Dockerfile multi-stage/non-root, Docker Compose.
- **Khairul Rafi Jiratullah:** Kubernetes Deployment/Service/ConfigMap/Secret/probes/HPA, deployment berulang, Prometheus/Grafana, profiling/load test, analisis Sistem Operasi.

## 14. Keterbatasan dan keamanan

- Sistem tidak mengenali kelas selain 38 kelas model. Jangan anggap top-1 sebagai diagnosis pasti.
- Confidence score bukan probabilitas klinis/agrikultur yang terkalibrasi.
- Gambar hanya diproses di memory dan tidak disimpan; metadata prediksi dicatat ke PostgreSQL.
- Secret lokal hanya untuk development. Ganti secret, gunakan HTTPS, dan batasi akses sebelum deployment publik.
- Periksa ketentuan CC BY-SA 3.0 PlantVillage dan sertakan atribusi Mohanty et al. (2016). Jangan unggah salinan dataset mentah ke repository publik.

## Referensi data dan model

- Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). *Using deep learning for image-based plant disease detection*. Frontiers in Plant Science, 7, 1419. https://doi.org/10.3389/fpls.2016.01419
- Hugging Face Dataset: https://huggingface.co/datasets/mohanty/PlantVillage (configuration `color`, license shown as CC BY-SA 3.0; revision SHA recorded by download script).
- Sandler, M. et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR. https://doi.org/10.1109/CVPR.2018.00474
- TorchVision source license: BSD-3-Clause. https://github.com/pytorch/vision/blob/main/LICENSE


## Windows setup note (important)

Use a dedicated virtual environment. Python 3.11 is recommended for a consistent PyTorch/TorchVision installation. The downloader itself uses `huggingface_hub` and Python's standard ZIP/JSON tools; it does not use `datasets.load_dataset()`.

PowerShell setup from the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r model/requirements.txt
Copy-Item .env.example .env
# Confirm .env contains PLANTVILLAGE_CONFIG=color
python -m model.download_dataset
python -m model.inspect_dataset
```

The inspection command validates the local manifest, index files, and first image paths; it does not download data or call the Hugging Face dataset builder.

Only run `python -m model.train` after the downloader successfully creates `data/plantvillage_color` and `data/plantvillage_manifest.json`. The training script logs to the MLflow server configured in `.env`, so start Docker Compose first:

```powershell
docker compose up -d db mlflow
python -m model.train
```

If PowerShell says `docker` is not recognized, install and start Docker Desktop for Windows, then close and reopen VS Code. Verify with `docker --version` and `docker compose version` before running Compose.
