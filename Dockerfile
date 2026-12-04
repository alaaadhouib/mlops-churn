# Image for the customer churn prediction API (FastAPI + scikit-learn model)
FROM python:3.12-slim

# Python settings: no .pyc files, logs shown immediately
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# 1) Dependencies first (only what the API needs), so this layer is cached
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# 2) Then the application code and the trained model
COPY app.py model_pipeline.py classifier.joblib ./

# Run as a normal user, not root (safer)
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

# Start the API; 0.0.0.0 so it is reachable from outside the container
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
