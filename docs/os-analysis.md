# Sistem Operasi: konsep dan bukti eksperimen

1. **CPU Scheduling (CFS) dan CPU throttling.** Kubernetes CPU limits diterapkan melalui quota cgroup. Ketika workload inference meminta CPU melebihi quota dalam satu periode, container dapat mengalami throttling. Hubungkan jumlah throttled periods/time dengan p95/p99 dan throughput pada skenario resource.
2. **Manajemen memori dan OOM Killer.** Catat working set/RSS container, batas memori, restart count, dan alasan termination. Jika melampaui memory limit, kernel dapat menghentikan proses/container dan Pod akan dimulai kembali oleh Deployment.
3. **Cgroups dan namespaces.** Cgroups membatasi dan mengukur pemakaian CPU/memori; namespaces mengisolasi PID, network, mount, dan ruang nama lain antar-container. Jelaskan bagaimana isolasi terlihat melalui Pod/container dan bagaimana limit memengaruhi model inference.

Gunakan hasil aktual dari `kubectl top pods`, `kubectl describe pod`, Prometheus, Grafana, serta log load test. Jangan mengklaim CPU throttling/OOM terjadi bila tidak muncul pada eksperimen.
