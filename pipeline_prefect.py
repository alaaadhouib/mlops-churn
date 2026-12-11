"""
pipeline_prefect.py
Prefect orchestration of the customer churn pipeline.

Usage:
    python pipeline_prefect.py --flow all  [--n-estimators 200]
    python pipeline_prefect.py --flow train        (or: --flow entrainement)
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow install
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow predict
    python pipeline_prefect.py --flow api
    python pipeline_prefect.py --flow cd
    python pipeline_prefect.py --flow mlflow
"""

import argparse
import subprocess
import sys
import time

import httpx
from prefect import flow, task
from prefect.cache_policies import NO_CACHE

# The functions come from main.py (which imports them from model_pipeline.py)
from main import (
    SAMPLE_CUSTOMER,
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)
from model_pipeline import MLFLOW_TRACKING_URI, log_run_to_mlflow

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"
# Only our own files are checked (not venv/, which would take ages)
CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py", "app.py"]
TEST_FILE = "test_model_pipeline.py"
API_PORT = 8000
API_URL = f"http://127.0.0.1:{API_PORT}"
# Docker image (name required by the workshop) and Docker Hub repository
IMAGE_NAME = "ala_dhouib_4das17_mlops"
DOCKERHUB_USER = "aladhouib"
DOCKERHUB_IMAGE = f"{DOCKERHUB_USER}/{IMAGE_NAME}:latest"
CONTAINER_NAME = "churn-api"
MLFLOW_PORT = 5000
MLFLOW_URL = f"http://127.0.0.1:{MLFLOW_PORT}"


def run_command(args, python_tool=True):
    """Run a command, show its output, and fail if it reports problems.

    Python tools (pip, black, pytest...) run as 'python -m <tool>' so the venv's
    version is used; other programs (git) run directly.
    """
    command = [sys.executable, "-m", *args] if python_tool else list(args)
    print("Running:", " ".join(args))
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    print(result.stdout + result.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"'{args[0]}' failed (exit code {result.returncode})")


# ---------------------------------------------------------------- TASKS
@task(name="fetch-project", retries=2, retry_delay_seconds=10)
def fetch_project_task():
    """0) Get the latest version of the project from the remote Git repo."""
    run_command(["git", "pull", "--ff-only"], python_tool=False)


@task(name="install-dependencies", retries=2, retry_delay_seconds=10)
def install_dependencies_task(requirements="requirements.txt"):
    """1) Install the packages listed in requirements.txt."""
    run_command(["pip", "install", "-q", "-r", requirements])
    print("Dependencies installed")


@task(name="format-code")
def format_code_task():
    """Format the code automatically with black."""
    run_command(["black", *CODE_FILES])


@task(name="check-quality")
def check_quality_task():
    """Check code quality and style with flake8."""
    run_command(["flake8", "--max-line-length=88", *CODE_FILES])
    print("No quality issues found")


@task(name="check-security")
def check_security_task():
    """Scan the code for security issues with bandit (medium/high severity)."""
    run_command(["bandit", "-ll", *CODE_FILES])


@task(name="run-tests")
def run_tests_task():
    """Run the unit tests with pytest."""
    run_command(["pytest", "-v", TEST_FILE])


@task(name="prepare-data")
def prepare_data_task(data_path=DATA_PATH):
    """2) Load, clean and split the data."""
    X_train, X_test, y_train, y_test = prepare_data(data_path)
    print(f"Data ready: {len(X_train)} train rows, {len(X_test)} test rows")
    return X_train, X_test, y_train, y_test


@task(name="train-model", cache_policy=NO_CACHE)
def train_model_task(X_train, y_train, n_estimators=100):
    """3) Train the Random Forest."""
    return train_model(X_train, y_train, n_estimators=n_estimators)


@task(name="save-model", cache_policy=NO_CACHE)
def save_model_task(model, model_path=MODEL_PATH):
    """4) Save the trained model to disk."""
    save_model(model, model_path)


@task(name="load-model", cache_policy=NO_CACHE)
def load_model_task(model_path=MODEL_PATH):
    """5) Load a saved model from disk."""
    return load_model(model_path)


@task(name="evaluate-model", cache_policy=NO_CACHE)
def evaluate_model_task(model, X_test, y_test):
    """6) Evaluate the model: accuracy, precision, recall, F1."""
    return evaluate_model(model, X_test, y_test)


@task(name="log-mlflow", cache_policy=NO_CACHE)
def log_mlflow_task(model, X_test, results):
    """Record the run in MLflow: hyperparameters, metrics, artifacts, model."""
    run_id = log_run_to_mlflow(model, X_test, results)
    print(f"See it in the MLflow UI: {MLFLOW_URL}")
    return run_id


@task(name="predict", cache_policy=NO_CACHE)
def predict_task(model, customer=None):
    """7) Predict whether one customer will leave (sample customer by default)."""
    label = predict(model, customer or SAMPLE_CUSTOMER)
    answer = "leaves (1)" if label == 1 else "stays (0)"
    print(f"Prediction for the customer: {answer}")
    return label


def is_up(url):
    """Return True if a web service answers on this URL."""
    try:
        return httpx.get(url, timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


def api_is_up():
    """Return True if the API answers on its home route."""
    return is_up(f"{API_URL}/")


@task(name="start-api")
def start_api_task():
    """8) Start the FastAPI REST API in the background with uvicorn."""
    if api_is_up():
        print(f"API already running: {API_URL}/docs")
        return
    command = [sys.executable, "-m", "uvicorn", "app:app", "--port", str(API_PORT)]
    with open("api.log", "w", encoding="utf-8") as log_file:
        subprocess.Popen(
            command, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True
        )
    for _ in range(30):  # wait up to 30 s for the API to answer
        if api_is_up():
            print(f"API running: {API_URL}/docs  (logs in api.log)")
            print('To stop it: pkill -f "uvicorn app:app"')
            return
        time.sleep(1)
    raise RuntimeError("The API did not start, see api.log")


@task(name="start-mlflow-ui")
def start_mlflow_ui_task():
    """Start the MLflow web interface in the background (port 5000)."""
    if is_up(f"{MLFLOW_URL}/health"):
        print(f"MLflow UI already running: {MLFLOW_URL}")
        return
    command = [
        sys.executable,
        "-m",
        "mlflow",
        "ui",
        "--backend-store-uri",
        MLFLOW_TRACKING_URI,
        "--port",
        str(MLFLOW_PORT),
    ]
    with open("mlflow_ui.log", "w", encoding="utf-8") as log_file:
        subprocess.Popen(
            command, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True
        )
    for _ in range(60):  # wait up to 60 s for the UI to answer
        if is_up(f"{MLFLOW_URL}/health"):
            print(f"MLflow UI running: {MLFLOW_URL}  (logs in mlflow_ui.log)")
            print('To stop it: pkill -f "mlflow ui"')
            return
        time.sleep(1)
    raise RuntimeError("The MLflow UI did not start, see mlflow_ui.log")


@task(name="docker-build")
def docker_build_task():
    """9) Build the API Docker image from the Dockerfile."""
    run_command(["docker", "build", "-t", IMAGE_NAME, "."], python_tool=False)


@task(name="docker-push", retries=2, retry_delay_seconds=30)
def docker_push_task():
    """10) Tag the image with the Docker Hub name and push it."""
    run_command(["docker", "tag", IMAGE_NAME, DOCKERHUB_IMAGE], python_tool=False)
    run_command(["docker", "push", DOCKERHUB_IMAGE], python_tool=False)


@task(name="docker-run")
def docker_run_task():
    """11) (Re)start the API container and check that it answers."""
    # Remove the old container if there is one (no error if there is none)
    run_command(["docker", "rm", "-f", CONTAINER_NAME], python_tool=False)
    for _ in range(5):  # give the old container a moment to free the port
        if not api_is_up():
            break
        time.sleep(1)
    else:
        raise RuntimeError(
            f"Port {API_PORT} is already used (local API?). "
            'Stop it first: pkill -f "uvicorn app:app"'
        )
    run_command(
        [
            "docker",
            "run",
            "-d",
            "--name",
            CONTAINER_NAME,
            "-p",
            f"{API_PORT}:8000",
            IMAGE_NAME,
        ],
        python_tool=False,
    )
    for _ in range(30):  # wait up to 30 s for the API in the container
        if api_is_up():
            print(f"Container '{CONTAINER_NAME}' running: {API_URL}/docs")
            return
        time.sleep(1)
    raise RuntimeError(f"Container did not answer, see: docker logs {CONTAINER_NAME}")


# ---------------------------------------------------------------- FLOWS
@flow(name="install", log_prints=True)
def install_flow():
    """Install the project dependencies."""
    install_dependencies_task()


@flow(name="code", log_prints=True)
def code_flow():
    """Code checks: formatting -> quality -> security -> unit tests."""
    format_code_task()
    check_quality_task()
    check_security_task()
    run_tests_task()


@flow(name="all", log_prints=True)
def all_flow(n_estimators=100):
    """Full pipeline: fetch, install, checks, data, train, evaluate, MLflow, predict."""
    fetch_project_task()
    install_dependencies_task()
    format_code_task()
    check_quality_task()
    check_security_task()
    run_tests_task()
    X_train, X_test, y_train, y_test = prepare_data_task()
    model = train_model_task(X_train, y_train, n_estimators)
    save_model_task(model)
    results = evaluate_model_task(model, X_test, y_test)
    log_mlflow_task(model, X_test, results)
    predict_task(model)


@flow(name="train", log_prints=True)
def train_flow(n_estimators=100):
    """Prepare the data and train the model (saved so 'evaluate' can load it)."""
    X_train, _, y_train, _ = prepare_data_task()
    model = train_model_task(X_train, y_train, n_estimators)
    save_model_task(model)


@flow(name="evaluate", log_prints=True)
def evaluate_flow():
    """Load the saved model and evaluate it on the test set."""
    _, X_test, _, y_test = prepare_data_task()
    model = load_model_task()
    return evaluate_model_task(model, X_test, y_test)


@flow(name="predict", log_prints=True)
def predict_flow():
    """Load the saved model and predict the sample customer."""
    model = load_model_task()
    return predict_task(model)


@flow(name="api", log_prints=True)
def api_flow():
    """Start the REST API that serves predictions (FastAPI + uvicorn)."""
    start_api_task()


@flow(name="cd", log_prints=True)
def cd_flow():
    """Continuous deployment: build the image -> push it -> run the container."""
    docker_build_task()
    docker_push_task()
    docker_run_task()


@flow(name="mlflow", log_prints=True)
def mlflow_flow():
    """Start the MLflow web interface to explore the logged runs."""
    start_mlflow_ui_task()


FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "install": install_flow,
    "code": code_flow,
    "predict": predict_flow,
    "api": api_flow,
    "cd": cd_flow,
    "mlflow": mlflow_flow,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run a Prefect flow of the churn pipeline"
    )
    parser.add_argument(
        "--flow", required=True, choices=FLOWS.keys(), help="flow to run"
    )
    parser.add_argument(
        "--n-estimators", type=int, default=100, help="trees (all/train flows)"
    )
    args = parser.parse_args()
    if args.flow in ("all", "train", "entrainement"):
        FLOWS[args.flow](n_estimators=args.n_estimators)
    else:
        FLOWS[args.flow]()
