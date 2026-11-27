"""
deploiement_prefect.py
Registers the pipeline flows as Prefect deployments and keeps running
to execute them (on schedule or when triggered manually).

Run it from the project folder, with the Prefect server started:
    python deploiement_prefect.py
"""

from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import (
    all_flow,
    code_flow,
    evaluate_flow,
    install_flow,
    predict_flow,
    train_flow,
)

TIMEZONE = "Africa/Tunis"

if __name__ == "__main__":
    deployments = [
        # Full pipeline, scheduled once a day at 02:00
        all_flow.to_deployment(
            name="ml-pipeline-all",
            schedule=Cron("0 2 * * *", timezone=TIMEZONE),
            tags=["mlops", "full-pipeline"],
        ),
        # Code checks, scheduled once a day at 01:00
        code_flow.to_deployment(
            name="ml-pipeline-code",
            schedule=Cron("0 1 * * *", timezone=TIMEZONE),
            tags=["mlops", "code-quality"],
        ),
        # The other flows are launched on demand
        install_flow.to_deployment(name="ml-pipeline-install", tags=["mlops", "setup"]),
        train_flow.to_deployment(name="ml-pipeline-train", tags=["mlops", "training"]),
        evaluate_flow.to_deployment(
            name="ml-pipeline-evaluate", tags=["mlops", "evaluation"]
        ),
        predict_flow.to_deployment(
            name="ml-pipeline-predict", tags=["mlops", "prediction"]
        ),
    ]
    serve(*deployments)
