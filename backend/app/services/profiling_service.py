import csv
import os
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROFILE_MAX_FILE_SIZE_BYTES = 64 * 1024 * 1024
PROFILE_MAX_FILE_SIZE_ENV = "ARQON_PROFILE_MAX_FILE_SIZE_BYTES"


class DatasetProfileLimitExceeded(ValueError):
    pass


def _profile_size_limit() -> int:
    """Read the profiling cap from ARQON_PROFILE_MAX_FILE_SIZE_BYTES."""
    configured_limit = os.getenv(PROFILE_MAX_FILE_SIZE_ENV)
    if configured_limit is None:
        return DEFAULT_PROFILE_MAX_FILE_SIZE_BYTES
    try:
        limit = int(configured_limit)
    except ValueError:
        raise RuntimeError(
            f"{PROFILE_MAX_FILE_SIZE_ENV} must be a positive integer"
        ) from None
    if limit <= 0:
        raise RuntimeError(
            f"{PROFILE_MAX_FILE_SIZE_ENV} must be a positive integer"
        )
    return limit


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

    if not dataset_path.is_file():
        raise FileNotFoundError("Dataset file not found")

    size_limit = _profile_size_limit()
    if dataset_path.stat().st_size > size_limit:
        limit_mib = size_limit / (1024 * 1024)
        raise DatasetProfileLimitExceeded(
            f"Dataset exceeds the {limit_mib:g} MiB profiling limit."
        )

    try:
        with dataset_path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as csv_file:
            reader = csv.reader(csv_file, strict=True)
            headers = next(reader, None)
            if not headers or not any(header.strip() for header in headers):
                raise ValueError(
                    "CSV must contain a header row and data rows"
                )
            if any(not header.strip() for header in headers):
                raise ValueError("CSV column names must not be empty")
            if len(set(headers)) != len(headers):
                raise ValueError("CSV column names must be unique")

            data_rows = 0
            for row in reader:
                if not row:
                    continue
                if len(row) != len(headers):
                    raise ValueError(
                        "CSV rows must contain the same number of fields "
                        "as the header"
                    )
                data_rows += 1
    except UnicodeDecodeError:
        raise ValueError("CSV must use valid UTF-8 encoding") from None
    except csv.Error:
        raise ValueError("Invalid CSV file") from None

    if not data_rows:
        raise ValueError("CSV contains headers but no data rows")

    try:
        dataframe = pd.read_csv(dataset_path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
        raise ValueError("Invalid CSV file") from None

    if dataframe.empty:
        raise ValueError("CSV contains headers but no data rows")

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