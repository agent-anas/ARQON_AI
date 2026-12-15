import mlflow

from app.core.mlflow_config import (
    initialize_mlflow,
    EXPERIMENT_NAME
)


def log_experiment(
    run_name: str,
    parameters: dict,
    metrics: dict,
    tags: dict = None
):

    initialize_mlflow()

    experiment = mlflow.get_experiment_by_name(
        EXPERIMENT_NAME
    )

    with mlflow.start_run(
        run_name=run_name,
        experiment_id=experiment.experiment_id
    ) as run:

        mlflow.log_params(parameters)

        mlflow.log_metrics(metrics)

        if tags:
            mlflow.set_tags(tags)

        run_id = run.info.run_id
        experiment_id = run.info.experiment_id

    # Run context has now finished.

    finished_run = mlflow.get_run(run_id)

    return {
        "run_id": run_id,
        "experiment_id": experiment_id,
        "run_name": run_name,
        "status": finished_run.info.status
    }