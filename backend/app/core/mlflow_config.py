from pathlib import Path

import mlflow
from mlflow import MlflowClient


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[3]


# MLflow storage directories
MLFLOW_DIR = PROJECT_ROOT / "experiments"

ARTIFACT_DIR = MLFLOW_DIR / "mlflow_artifacts"

DATABASE_PATH = MLFLOW_DIR / "mlflow.db"


# Create artifact directory
ARTIFACT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# SQLite backend store
TRACKING_URI = (
    f"sqlite:///{DATABASE_PATH.as_posix()}"
)


# Configure MLflow
mlflow.set_tracking_uri(TRACKING_URI)


# Default experiment
EXPERIMENT_NAME = "ARQON_AI_Experiments"


def initialize_mlflow():

    experiment = mlflow.get_experiment_by_name(
        EXPERIMENT_NAME
    )

    if experiment is None:

        experiment_id = mlflow.create_experiment(
            name=EXPERIMENT_NAME,
            artifact_location=ARTIFACT_DIR.as_uri()
        )

    else:

        experiment_id = experiment.experiment_id

    mlflow.set_experiment(EXPERIMENT_NAME)

    return {
        "experiment_name": EXPERIMENT_NAME,
        "experiment_id": experiment_id,
        "tracking_uri": TRACKING_URI,
        "artifact_location": ARTIFACT_DIR.as_uri()
    }


def get_mlflow_client():

    return MlflowClient(
        tracking_uri=TRACKING_URI
    )