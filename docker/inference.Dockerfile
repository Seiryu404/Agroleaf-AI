FROM python:3.11-slim AS builder
WORKDIR /build
COPY inference/requirements.txt ./requirements.txt
RUN pip wheel --timeout 120 --retries 10 \
    --index-url https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --no-cache-dir --wheel-dir /wheels -r requirements.txt
FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MODEL_DIR=/models
WORKDIR /app
COPY --from=builder /wheels /wheels
COPY inference/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --no-index --find-links=/wheels -r requirements.txt \
    && groupadd --system app && useradd --system --gid app --home-dir /app app \
    && mkdir -p /models && chown -R app:app /app /models
COPY --chown=app:app inference/app ./app
USER app
EXPOSE 8001
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
