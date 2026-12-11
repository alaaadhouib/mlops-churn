# Container 3/3: FastAPI prediction API
# (model from MLflow with docker-compose, or from classifier.joblib alone)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Same first layers as the other two images: pip install is done only once
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# Application code and the local model (used when MLflow is not configured)
COPY app.py model_pipeline.py classifier.joblib ./

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

# 0.0.0.0 so the API is reachable from outside the container
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
