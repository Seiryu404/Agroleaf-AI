FROM alpine:3.20 AS init-builder
COPY db/init/01-create-mlflow-db.sh /01-create-mlflow-db.sh

FROM postgres:16-alpine AS runtime
COPY --from=init-builder --chown=postgres:postgres /01-create-mlflow-db.sh /docker-entrypoint-initdb.d/01-create-mlflow-db.sh
USER postgres
