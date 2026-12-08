from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def profile_dataset(file_path: str):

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

    dataframe = pd.read_csv(dataset_path)

    total_rows = len(dataframe)

    total_columns = len(dataframe.columns)

    missing_values = dataframe.isnull().sum()

    total_missing_values = int(
        missing_values.sum()
    )

    duplicate_rows = int(
        dataframe.duplicated().sum()
    )

    column_profiles = {}

    for column in dataframe.columns:

        column_data = dataframe[column]

        column_info = {
            "data_type": str(column_data.dtype),
            "missing_values": int(
                column_data.isnull().sum()
            ),
            "unique_values": int(
                column_data.nunique()
            )
        }

        if pd.api.types.is_numeric_dtype(column_data):

            column_info["statistics"] = {
                "mean": (
                    float(column_data.mean())
                    if not column_data.empty
                    and column_data.notna().any()
                    else None
                ),
                "median": (
                    float(column_data.median())
                    if not column_data.empty
                    and column_data.notna().any()
                    else None
                ),
                "minimum": (
                    float(column_data.min())
                    if not column_data.empty
                    and column_data.notna().any()
                    else None
                ),
                "maximum": (
                    float(column_data.max())
                    if not column_data.empty
                    and column_data.notna().any()
                    else None
                )
            }

        column_profiles[column] = column_info

    return {
        "total_rows": total_rows,
        "total_columns": total_columns,
        "total_missing_values": total_missing_values,
        "duplicate_rows": duplicate_rows,
        "columns": column_profiles
    }