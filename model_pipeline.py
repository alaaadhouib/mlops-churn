"""
model_pipeline.py
Reusable functions for the customer churn ML pipeline.
Each function is one step: prepare -> train -> evaluate -> save / load.
"""

import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

TARGET = "Exited"
DROP_COLUMNS = ["RowNumber", "CustomerId", "Surname", "Geography"]
GENDER_MAP = {"Female": 0, "Male": 1}


def prepare_data(data_path="Churn_Modelling.csv", test_size=0.2, random_state=1):
    """Load the CSV, clean and encode it, then split it into train/test sets.

    Args:
        data_path (str): path to the CSV file.
        test_size (float): share of rows kept for testing (0.2 = 20%).
        random_state (int): seed so the split is the same every run.

    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")

    df = pd.read_csv(data_path)
    if TARGET not in df.columns:
        raise ValueError(f"Column '{TARGET}' is missing from {data_path}")

    # Cleaning: the notebook only checked for missing values / duplicates,
    # the pipeline removes them in case future data contains some.
    df = df.dropna().drop_duplicates()

    # Encoding: fixed mapping (same as LabelEncoder: Female=0, Male=1)
    df["Gender"] = df["Gender"].map(GENDER_MAP)

    # Features / target
    X = df.drop(columns=DROP_COLUMNS + [TARGET])
    y = df[TARGET]

    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def train_model(X_train, y_train, n_estimators=100, random_state=42):
    """Train a Random Forest classifier.

    Args:
        X_train (DataFrame): training features.
        y_train (Series): training labels.
        n_estimators (int): number of trees in the forest.
        random_state (int): seed for reproducible training.

    Returns:
        RandomForestClassifier: the trained model.
    """
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate the model on the test set and print the results.

    Precision, recall and F1 are computed for the churn class (Exited = 1),
    the customers we want to detect.

    Args:
        model: a trained classifier.
        X_test (DataFrame): test features.
        y_test (Series): true test labels.

    Returns:
        dict: accuracy, precision, recall, f1, confusion matrix and full report.
    """
    y_pred = model.predict(X_test)
    results = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "report": classification_report(y_test, y_pred),
    }
    print(f"Accuracy : {results['accuracy'] * 100:.2f}%")
    print(f"Precision: {results['precision'] * 100:.2f}%")
    print(f"Recall   : {results['recall'] * 100:.2f}%")
    print(f"F1-score : {results['f1'] * 100:.2f}%")
    print("Confusion matrix:\n", results["confusion_matrix"])
    print("Classification report:\n", results["report"])
    return results


def save_model(model, model_path="classifier.joblib"):
    """Save the trained model to disk with joblib.

    Args:
        model: the trained model.
        model_path (str): destination file.
    """
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


def load_model(model_path="classifier.joblib"):
    """Load a model previously saved with save_model().

    Args:
        model_path (str): path to the .joblib file.

    Returns:
        the loaded model.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}. Train a model first."
        )
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model


def predict(model, customer):
    """Predict whether one customer will leave the bank.

    Args:
        model: a trained classifier.
        customer (dict): raw customer data with the same columns as the CSV
            (Gender as "Female"/"Male"; extra columns are ignored).

    Returns:
        int: 1 if the customer is predicted to leave, 0 otherwise.
    """
    row = pd.DataFrame([customer])
    row["Gender"] = row["Gender"].map(GENDER_MAP)
    row = row[list(model.feature_names_in_)]
    return int(model.predict(row)[0])


# ---------------------------------------------------------------- MLflow
MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
MLFLOW_EXPERIMENT = "churn-prediction"
REGISTERED_MODEL_NAME = "churn-random-forest"


def setup_mlflow(tracking_uri=MLFLOW_TRACKING_URI, experiment=MLFLOW_EXPERIMENT):
    """Configure MLflow: where to store the runs and which experiment to use.

    Args:
        tracking_uri (str): storage backend (here a local SQLite database).
        experiment (str): name of the experiment (created if it does not exist).
    """
    import mlflow  # imported here so the API and its Docker image don't need it

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)


def log_run_to_mlflow(model, X_test, results, tracking_uri=MLFLOW_TRACKING_URI):
    """Record one training run in MLflow.

    Logs the hyperparameters, the test metrics, two artifacts (classification
    report and confusion matrix) and the model, registered in the Model Registry.

    Args:
        model: the trained model.
        X_test (DataFrame): test features (a few rows are saved as an example).
        results (dict): output of evaluate_model().
        tracking_uri (str): MLflow storage backend.

    Returns:
        str: the id of the MLflow run.
    """
    import tempfile

    import mlflow
    import mlflow.sklearn

    setup_mlflow(tracking_uri)
    run_name = f"random-forest-{model.n_estimators}-trees"
    with mlflow.start_run(run_name=run_name) as run:
        # 1) Hyperparameters
        mlflow.log_params(model.get_params())
        # 2) Metrics on the test set
        metric_names = ("accuracy", "precision", "recall", "f1")
        mlflow.log_metrics({name: results[name] for name in metric_names})
        # 3) Artifacts: classification report (file) and confusion matrix
        with tempfile.TemporaryDirectory() as tmp_dir:
            report_path = os.path.join(tmp_dir, "classification_report.txt")
            with open(report_path, "w", encoding="utf-8") as report_file:
                report_file.write(results["report"])
            mlflow.log_artifact(report_path)
        matrix = results["confusion_matrix"].tolist()
        mlflow.log_dict({"confusion_matrix": matrix}, "confusion_matrix.json")
        # 4) The model itself, as a new version in the Model Registry.
        # MLflow saves it in the safe "skops" format, which asks us to trust
        # the tree structure of the Random Forest: we trained it, so we do.
        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=X_test.head(3),
            registered_model_name=REGISTERED_MODEL_NAME,
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
    print(f"MLflow run '{run_name}' logged (id: {run.info.run_id})")
    return run.info.run_id
