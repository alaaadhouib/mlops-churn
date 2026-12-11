"""
train.py
Entry point of the 'model' container: trains the model, evaluates it and
records it in the MLflow server (run + new version in the Model Registry).
"""

import os

from model_pipeline import evaluate_model, log_run_to_mlflow, prepare_data, train_model

if __name__ == "__main__":
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    n_estimators = int(os.environ.get("N_ESTIMATORS", "100"))
    X_train, X_test, y_train, y_test = prepare_data("Churn_Modelling.csv")
    model = train_model(X_train, y_train, n_estimators=n_estimators)
    results = evaluate_model(model, X_test, y_test)
    log_run_to_mlflow(model, X_test, results, tracking_uri=tracking_uri)
