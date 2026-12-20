PYTHON ?= python

.PHONY: env data dvc-init dvc-track train evaluate compose-up compose-down k8s-build k8s-deploy k8s-status images-push

env:
	$(PYTHON) scripts/check_environment.py

data:
	$(PYTHON) -m model.download_dataset

dvc-init:
	dvc init
	dvc remote add -d localstore ../agroleaf-dvc-storage

dvc-track:
	dvc add data/plantvillage_color

train:
	$(PYTHON) -m model.train

evaluate:
	$(PYTHON) -m model.evaluate

compose-up:
	docker compose up --build -d

compose-down:
	docker compose down

k8s-build:
	bash scripts/build-minikube-images.sh

k8s-deploy:
	bash scripts/deploy-k8s.sh

k8s-status:
	kubectl get pods,svc,hpa,pvc -n agroleaf

images-push:
	bash scripts/push-images.sh
