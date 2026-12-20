FROM python:3.11-slim AS builder
WORKDIR /build
RUN pip wheel --no-cache-dir --wheel-dir /wheels "mlflow>=2.13,<4.0" "psycopg2-binary>=2.9,<3.0"

FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /mlflow
COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir --no-index --find-links=/wheels mlflow psycopg2-binary \
    && groupadd --system mlflow && useradd --system --gid mlflow --home-dir /mlflow mlflow \
    && mkdir -p /mlflow/artifacts && chown -R mlflow:mlflow /mlflow
USER mlflow
EXPOSE 5000
CMD ["sh", "-c", "mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri \"$MLFLOW_BACKEND_STORE_URI\" --default-artifact-root \"$MLFLOW_ARTIFACT_ROOT\""]
