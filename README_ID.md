# Catatan awal untuk demo dosen

1. Pastikan `artifacts/model/best_model.pth`, `labels.json`, dan `model_metadata.json` terbentuk setelah training.
2. Tunjukkan UI unggah gambar, hasil label/confidence/top-3, dan riwayat yang tersimpan di PostgreSQL.
3. Tunjukkan `http://localhost:5000` untuk MLflow run, parameters, metrics, artifacts.
4. Tunjukkan Prometheus targets dan dashboard Grafana.
5. Pada Minikube, tunjukkan 5 service inti, Deployment, probes, HPA, dan PVC.
6. Hapus satu Pod backend untuk bukti self-healing.
7. Jalankan load test dengan fixture gambar yang sama; dokumentasikan latency p95/p99, throughput, CPU, RAM, throttling/OOM, dan konfigurasi resource.
8. Jelaskan tiga konsep OS: CFS/CPU throttling, memory management/OOM killer, cgroups/namespaces.

Jangan menyebut target proposal sebagai hasil aktual. Tampilkan angka dari log eksperimen yang benar-benar dijalankan.


## Perbaikan loader dataset

Downloader versi terbaru tidak memakai `datasets.load_dataset()`. Ia mengunduh `data.zip`, `splits/color_train.txt`, `splits/color_test.txt`, `leaf_grouping/leaf-map.json`, dan `plant_village.py` pada satu commit SHA. Hanya gambar `raw/color/` yang diekstrak. Kolom `image`, `label`, dan `leaf_id` dibuat ke file index `train.jsonl` dan `test.jsonl` secara lokal. Cara ini menghindari error `BuilderConfig` dan ketidaksesuaian schema.

Pada PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r model/requirements.txt
Copy-Item .env.example .env
python -m model.download_dataset
python -m model.inspect_dataset
```

Pastikan ruang disk cukup: unduhan arsip sekitar 2.2 GB, selain file gambar yang diekstrak. Setelah downloader berhasil, baru jalankan `python -m model.train`. Training dan evaluasi memakai index JSONL lokal; split resmi test tidak digunakan dalam training.

Jika `docker` tidak dikenali, pasang dan jalankan Docker Desktop untuk Windows, lalu restart VS Code dan verifikasi dengan `docker --version` serta `docker compose version`.
