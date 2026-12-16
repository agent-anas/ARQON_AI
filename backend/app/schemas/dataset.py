
from datetime import datetime

from pydantic import BaseModel, ConfigDict


class DatasetResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    id: int
    filename: str
    original_filename: str
    file_format: str
    file_size_bytes: int
    status: str
    created_at: datetime


class DatasetColumnStatistics(BaseModel):
    mean: float | None
    median: float | None
    minimum: float | None
    maximum: float | None


class DatasetColumnProfile(BaseModel):
    data_type: str
    missing_values: int
    unique_values: int
    statistics: DatasetColumnStatistics | None = None


class DatasetProfilingResult(BaseModel):
    total_rows: int
    total_columns: int
    total_missing_values: int
    duplicate_rows: int
    columns: dict[str, DatasetColumnProfile]


class DatasetQualityResult(BaseModel):
    completeness_score: float
    uniqueness_score: float
    overall_quality_score: float


class DatasetProfileResponse(BaseModel):
    dataset_id: int
    filename: str
    original_filename: str
    file_format: str
    file_size_bytes: int
    status: str
    created_at: datetime
    profiling: DatasetProfilingResult
    data_quality: DatasetQualityResult