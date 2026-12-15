import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from math import isfinite
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)
from sklearn.model_selection import train_test_split

from app.schemas.experiment_recommendation import METRIC_DIRECTIONS
from app.services.experiment_validation_service import (
    CLASSIFICATION_MODELS,
    REGRESSION_MODELS,
)


_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,255}$")
_SAFE_COLUMN_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_. -]{0,127}$")
_SENSITIVE_SETTING_NAME = re.compile(
    r"(password|secret|token|credential|api.?key|connection|database|file.?path|uri)",
    re.IGNORECASE,
)
_SAFE_PARAMETER_VALUE = StrictStr | StrictInt | StrictFloat | StrictBool | None


class BenchmarkSplitConfig(BaseModel):
    """Fixed holdout split settings shared by both benchmark arms."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    test_fraction: StrictFloat = Field(default=0.2, gt=0.0, lt=0.5)
    shuffle: Literal[True] = True


class BenchmarkCandidate(BaseModel):
    """One explicitly approved configuration available to both benchmark arms."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    configuration_id: StrictStr = Field(min_length=1, max_length=128)
    model_name: StrictStr = Field(min_length=1, max_length=128)
    parameters: dict[StrictStr, _SAFE_PARAMETER_VALUE] = Field(
        default_factory=dict,
        max_length=100,
    )

    @field_validator("configuration_id")
    @classmethod
    def validate_configuration_id(cls, value: str) -> str:
        if (
            not _SAFE_IDENTIFIER.fullmatch(value)
            or re.match(r"^[A-Za-z]:", value)
            or "://" in value
        ):
            raise ValueError("configuration_id must be a safe identifier")
        return value

    @field_validator("model_name")
    @classmethod
    def validate_model_name(cls, value: str) -> str:
        if (
            value not in CLASSIFICATION_MODELS
            and value not in REGRESSION_MODELS
        ):
            raise ValueError("model_name is not an existing supported model")
        return value

    @field_validator("parameters")
    @classmethod
    def validate_parameters(
        cls,
        parameters: dict[str, Any],
    ) -> dict[str, Any]:
        for name, value in parameters.items():
            if _SENSITIVE_SETTING_NAME.search(name):
                raise ValueError("parameter names must not contain secrets or paths")
            if isinstance(value, str) and (
                "://" in value or re.match(r"^[A-Za-z]:[\\/]", value)
            ):
                raise ValueError("parameter values must not contain paths or URIs")
            if isinstance(value, float) and not isfinite(value):
                raise ValueError("parameter values must be finite")
        return parameters


class BenchmarkConfig(BaseModel):
    """Validated, serializable configuration for one reproducible comparison."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    benchmark_version: Literal["aei-benchmark-v1"] = "aei-benchmark-v1"
    dataset_signature: StrictStr = Field(min_length=1, max_length=256)
    task_type: Literal["classification", "regression"]
    target_column: StrictStr = Field(min_length=1, max_length=128)
    random_seed: StrictInt = Field(ge=0, le=4_294_967_295)
    split: BenchmarkSplitConfig = Field(default_factory=BenchmarkSplitConfig)
    cv_strategy: Literal["stratified_kfold", "kfold"]
    cv_fold_count: StrictInt = Field(ge=2, le=20)
    objective_metric: StrictStr = Field(min_length=1, max_length=128)
    objective_direction: Literal["maximize", "minimize"]
    compute_budget_seconds: StrictFloat = Field(gt=0.0, le=86_400.0)
    max_trials: StrictInt = Field(ge=1, le=100)
    model_candidates: list[BenchmarkCandidate] = Field(
        min_length=1,
        max_length=100,
    )
    target_cv_score: StrictFloat | None = None
    history_limit: StrictInt = Field(default=100, ge=1, le=1_000)

    @field_validator("dataset_signature")
    @classmethod
    def validate_dataset_signature(cls, value: str) -> str:
        if (
            not _SAFE_IDENTIFIER.fullmatch(value)
            or re.match(r"^[A-Za-z]:", value)
            or "://" in value
            or value.lower().startswith("file:")
        ):
            raise ValueError("dataset_signature must be a safe identifier")
        return value

    @field_validator("target_column")
    @classmethod
    def validate_target_column(cls, value: str) -> str:
        if (
            not _SAFE_COLUMN_NAME.fullmatch(value)
            or _SENSITIVE_SETTING_NAME.search(value)
        ):
            raise ValueError("target_column must be a safe column name")
        return value

    @field_validator("compute_budget_seconds", "target_cv_score")
    @classmethod
    def validate_finite_float(cls, value: float | None) -> float | None:
        if value is not None and not isfinite(value):
            raise ValueError("benchmark numeric settings must be finite")
        return value

    @model_validator(mode="after")
    def validate_benchmark_design(self):
        expected_direction = METRIC_DIRECTIONS[self.task_type].get(
            self.objective_metric
        )
        if expected_direction is None:
            raise ValueError("objective_metric is incompatible with task_type")
        if self.objective_direction != expected_direction:
            raise ValueError("objective_direction does not match the objective")

        expected_cv = (
            "stratified_kfold"
            if self.task_type == "classification"
            else "kfold"
        )
        if self.cv_strategy != expected_cv:
            raise ValueError("cv_strategy is incompatible with task_type")

        supported_models = (
            CLASSIFICATION_MODELS
            if self.task_type == "classification"
            else REGRESSION_MODELS
        )
        invalid_models = {
            candidate.model_name
            for candidate in self.model_candidates
            if candidate.model_name not in supported_models
        }
        if invalid_models:
            raise ValueError(
                f"Models are unsupported for task_type: {sorted(invalid_models)}"
            )

        identifiers = [
            candidate.configuration_id
            for candidate in self.model_candidates
        ]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("configuration_id values must be unique")
        if self.max_trials > len(self.model_candidates):
            raise ValueError("max_trials cannot exceed the candidate count")
        return self

    @property
    def metadata_fingerprint(self) -> str:
        serialized = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(serialized).hexdigest()


@dataclass(frozen=True)
class BenchmarkDataSplit:
    """In-memory split; selection callbacks receive training fields only."""

    dataset_signature: str
    random_seed: int
    train_rows: int
    holdout_rows: int
    train_indices: tuple[int, ...]
    holdout_indices: tuple[int, ...]
    split_fingerprint: str
    X_train: Any
    y_train: Any
    X_holdout: Any
    y_holdout: Any


def _subset_rows(data: Any, indices: list[int]):
    if hasattr(data, "iloc"):
        return data.iloc[indices]
    try:
        return data[indices]
    except (TypeError, IndexError):
        return [data[index] for index in indices]


def create_data_split(
    features: Any,
    target: Any,
    config: BenchmarkConfig,
) -> BenchmarkDataSplit:
    """Create one deterministic split that both comparison arms must share."""
    feature_rows = len(features)
    target_rows = len(target)
    if feature_rows != target_rows:
        raise ValueError("features and target must contain the same row count")
    if feature_rows < config.cv_fold_count + 1:
        raise ValueError("dataset is too small for the configured CV folds")

    indices = list(range(feature_rows))
    stratify = target if config.task_type == "classification" else None
    try:
        train_indices, holdout_indices = train_test_split(
            indices,
            test_size=config.split.test_fraction,
            random_state=config.random_seed,
            shuffle=config.split.shuffle,
            stratify=stratify,
        )
    except ValueError as exc:
        raise ValueError("could not create the configured benchmark split") from exc

    if len(train_indices) < config.cv_fold_count:
        raise ValueError("training split is too small for the configured CV folds")
    if config.task_type == "classification":
        training_target = _subset_rows(target, list(train_indices))
        target_values = (
            training_target.tolist()
            if hasattr(training_target, "tolist")
            else training_target
        )
        class_counts = Counter(target_values)
        if not class_counts or min(class_counts.values()) < config.cv_fold_count:
            raise ValueError(
                "training split has too few samples per class for CV"
            )

    train_tuple = tuple(int(index) for index in train_indices)
    holdout_tuple = tuple(int(index) for index in holdout_indices)
    split_description = {
        "benchmark_version": config.benchmark_version,
        "dataset_signature": config.dataset_signature,
        "random_seed": config.random_seed,
        "test_fraction": config.split.test_fraction,
        "shuffle": config.split.shuffle,
        "train_indices": train_tuple,
        "holdout_indices": holdout_tuple,
    }
    fingerprint = hashlib.sha256(
        json.dumps(
            split_description,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    return BenchmarkDataSplit(
        dataset_signature=config.dataset_signature,
        random_seed=config.random_seed,
        train_rows=len(train_tuple),
        holdout_rows=len(holdout_tuple),
        train_indices=train_tuple,
        holdout_indices=holdout_tuple,
        split_fingerprint=fingerprint,
        X_train=_subset_rows(features, list(train_indices)),
        y_train=_subset_rows(target, list(train_indices)),
        X_holdout=_subset_rows(features, list(holdout_indices)),
        y_holdout=_subset_rows(target, list(holdout_indices)),
    )
