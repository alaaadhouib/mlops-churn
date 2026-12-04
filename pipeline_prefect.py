"""
pipeline_prefect.py
Prefect orchestration of the customer churn pipeline.

Usage:
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow train        (or: --flow entrainement)
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow install
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow predict
    python pipeline_prefect.py --flow api
    python pipeline_prefect.py --flow cd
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
def train_model_task(X_train, y_train):
    """3) Train the Random Forest."""
    return train_model(X_train, y_train)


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


@task(name="predict", cache_policy=NO_CACHE)
def predict_task(model, customer=None):
    """7) Predict whether one customer will leave (sample customer by default)."""
    label = predict(model, customer or SAMPLE_CUSTOMER)
    answer = "leaves (1)" if label == 1 else "stays (0)"
    print(f"Prediction for the customer: {answer}")
    return label


def api_is_up():
    """Return True if the API answers on its home route."""
    try:
        return httpx.get(f"{API_URL}/", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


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
def all_flow():
    """Full pipeline: fetch, install, code checks, data, train, evaluate, predict."""
    fetch_project_task()
    install_dependencies_task()
    format_code_task()
    check_quality_task()
    check_security_task()
    run_tests_task()
    X_train, X_test, y_train, y_test = prepare_data_task()
    model = train_model_task(X_train, y_train)
    save_model_task(model)
    evaluate_model_task(model, X_test, y_test)
    predict_task(model)


@flow(name="train", log_prints=True)
def train_flow():
    """Prepare the data and train the model (saved so 'evaluate' can load it)."""
    X_train, _, y_train, _ = prepare_data_task()
    model = train_model_task(X_train, y_train)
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
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run a Prefect flow of the churn pipeline"
    )
    parser.add_argument(
        "--flow", required=True, choices=FLOWS.keys(), help="flow to run"
    )
    args = parser.parse_args()
    FLOWS[args.flow]()
