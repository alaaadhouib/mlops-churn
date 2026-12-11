"""
app.py
REST API exposing the churn prediction model with FastAPI.

Start it with:
    uvicorn app:app --reload --host 0.0.0.0 --port 8000
Interactive documentation: http://127.0.0.1:8000/docs

The model comes from the MLflow Model Registry when the environment variable
MLFLOW_MODEL_URI is set (Docker Compose), otherwise from classifier.joblib.
"""

import os
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import load_model, predict

MODEL_PATH = "classifier.joblib"
MLFLOW_MODEL_URI = os.environ.get("MLFLOW_MODEL_URI")  # models:/<name>/latest

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts whether a bank customer will leave the bank (churn).",
    version="1.0",
)


def load_serving_model():
    """Load the model to serve: from MLflow if configured, else the local file."""
    if MLFLOW_MODEL_URI:
        import mlflow.sklearn  # only needed when the model comes from MLflow

        loaded = mlflow.sklearn.load_model(MLFLOW_MODEL_URI)
        print(f"Model loaded from MLflow: {MLFLOW_MODEL_URI}")
        return loaded
    return load_model(MODEL_PATH)


# Load the trained model once, when the API starts (not at every request)
try:
    model = load_serving_model()
except Exception as error:  # missing file, MLflow unreachable, no model yet...
    print(f"WARNING: model not loaded: {error}")
    model = None  # /predict will answer with a clear error message


class CustomerFeatures(BaseModel):
    """Features of one customer (same columns as the training data)."""

    CreditScore: int = Field(ge=300, le=900, description="Credit score")
    Gender: Literal["Female", "Male"] = Field(description="Female or Male")
    Age: int = Field(ge=18, le=100, description="Age in years")
    Tenure: int = Field(ge=0, le=10, description="Years as a customer")
    Balance: float = Field(ge=0, description="Account balance")
    NumOfProducts: int = Field(ge=1, le=4, description="Number of bank products")
    HasCrCard: int = Field(ge=0, le=1, description="1 if the customer has a card")
    IsActiveMember: int = Field(ge=0, le=1, description="1 if active member")
    EstimatedSalary: float = Field(ge=0, description="Estimated yearly salary")

    # Example shown (and pre-filled) in the /docs page
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "CreditScore": 850,
                    "Gender": "Female",
                    "Age": 43,
                    "Tenure": 2,
                    "Balance": 125510.82,
                    "NumOfProducts": 1,
                    "HasCrCard": 1,
                    "IsActiveMember": 1,
                    "EstimatedSalary": 79084.10,
                }
            ]
        }
    }


@app.get("/")
def home():
    """Check that the API is running and whether the model is loaded."""
    return {
        "message": "Churn prediction API",
        "model_loaded": model is not None,
        "model_source": MLFLOW_MODEL_URI or MODEL_PATH,
    }


@app.post("/predict")
def predict_churn(customer: CustomerFeatures):
    """Predict whether a customer will leave the bank.

    Args:
        customer: the customer's features, sent as JSON in the request body.

    Returns:
        dict: the prediction (1 = leaves, 0 = stays) and its meaning.

    Raises:
        HTTPException: 503 if the model is not loaded, 500 if the prediction fails.
    """
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded: train a model first (see the API logs).",
        )
    try:
        label = predict(model, customer.model_dump())
    except Exception as error:
        raise HTTPException(
            status_code=500, detail=f"Prediction failed: {error}"
        ) from error
    return {"prediction": label, "meaning": "leaves" if label == 1 else "stays"}
