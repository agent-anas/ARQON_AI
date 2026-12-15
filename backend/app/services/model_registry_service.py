import mlflow
import mlflow.sklearn

from sklearn.pipeline import Pipeline

from app.core.mlflow_config import (
    initialize_mlflow,
    get_mlflow_client
)


def log_model_artifact(
    run_id: str,
    preprocessor,
    trained_model,
    model_name: str,
    registered_model_name: str,
    feature_names: list,
    metrics: dict = None
):

    initialize_mlflow()

    # Combine fitted preprocessing and trained model
    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", trained_model)
        ]
    )

    client = get_mlflow_client()

    # Attach model to existing experiment run
    with mlflow.start_run(run_id=run_id):

        model_info = mlflow.sklearn.log_model(
            sk_model=model_pipeline,
            name="model",
            registered_model_name=registered_model_name,
            serialization_format="skops",
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.tree._tree.Tree"
            ],
            params={
                "model_name": model_name
            },
            tags={
                "framework": "scikit-learn",
                "project": "ARQON AI"
            }
        )

        # Save model metadata
        mlflow.log_dict(
            {
                "model_name": model_name,
                "registered_model_name": registered_model_name,
                "feature_names": feature_names,
                "metrics": metrics or {}
            },
            "model_metadata.json"
        )

    # Retrieve registered model versions
    versions = client.search_model_versions(
        f"name='{registered_model_name}'"
    )

    if not versions:
        raise RuntimeError(
            "Model registration failed"
        )

    latest_version = max(
        versions,
        key=lambda version: int(version.version)
    )

    return {
        "run_id": run_id,
        "model_name": model_name,
        "registered_model_name": registered_model_name,
        "model_uri": model_info.model_uri,
        "model_version": latest_version.version,
        "artifact_logged": True
    }