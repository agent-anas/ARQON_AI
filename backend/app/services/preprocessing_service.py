from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def preprocess_dataset(
    file_path: str,
    target_column: str,
    test_size: float = 0.2,
    random_state: int = 42,
    task_type: str = "classification"
):

    if task_type not in {"classification", "regression"}:
        raise ValueError("Unsupported task type")

    dataset_path = (PROJECT_ROOT / file_path).resolve()

    uploads_directory = (
        PROJECT_ROOT / "datasets" / "uploads"
    ).resolve()

    if not dataset_path.is_relative_to(uploads_directory):
        raise ValueError("Invalid dataset file path")

    if not dataset_path.exists():
        raise FileNotFoundError("Dataset file not found")

    if dataset_path.suffix.lower() != ".csv":
        raise ValueError("Only CSV files are supported")

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    dataframe = pd.read_csv(dataset_path)

    if target_column not in dataframe.columns:
        raise ValueError("Target column not found")

    if dataframe.empty:
        raise ValueError("Dataset is empty")

    if dataframe[target_column].isna().any():
        raise ValueError("Target column contains missing values")

    X = dataframe.drop(columns=[target_column])
    y = dataframe[target_column]

    if X.shape[1] == 0:
        raise ValueError("No feature columns found")

    if y.nunique() < 2:
        raise ValueError(
            "Target must contain at least two unique values"
        )

    if (
        task_type == "regression"
        and not pd.api.types.is_numeric_dtype(y)
    ):
        raise ValueError("Regression requires a numeric target")

    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                numeric_features
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        ]
    )

    stratification = (
        y if task_type == "classification" else None
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratification
    )

    X_train_processed = preprocessor.fit_transform(X_train)

    X_test_processed = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out().tolist()

    return {
        "task_type": task_type,

        "X_train_raw": X_train.copy(),
        "X_test_raw": X_test.copy(),

        "X_train": X_train_processed,
        "X_test": X_test_processed,

        "y_train": y_train,
        "y_test": y_test,

        "feature_names": feature_names,

        "numeric_features": numeric_features,
        "categorical_features": categorical_features,

        "train_rows": len(X_train),
        "test_rows": len(X_test),

        "train_shape": X_train_processed.shape,
        "test_shape": X_test_processed.shape,

        "preprocessor": preprocessor
    }