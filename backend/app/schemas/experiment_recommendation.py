import re
from collections.abc import Mapping
from datetime import datetime
from math import isfinite
from numbers import Real
from typing import Literal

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


TaskType = Literal["classification", "regression"]
MetricDirection = Literal["maximize", "minimize"]

METRIC_DIRECTIONS = {
    "classification": {
        "accuracy": "maximize",
        "f1_weighted": "maximize",
        "precision_weighted": "maximize",
        "recall_weighted": "maximize",
        "precision": "maximize",
        "recall": "maximize",
        "f1_score": "maximize",
    },
    "regression": {
        "mae": "minimize",
        "rmse": "minimize",
        "r2": "maximize",
    },
}

_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,255}$")
_SAFE_MODEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_. -]{0,127}$")
_SENSITIVE_SETTING_NAME = re.compile(
    r"(password|secret|token|credential|api.?key|connection|database|file.?path|uri)",
    re.IGNORECASE,
)
_TEMPLATE_VALUE = StrictStr | StrictInt | StrictFloat | StrictBool | None


class ResourceCostEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    value: float = Field(ge=0)
    unit: Literal["cpu_seconds", "gpu_seconds", "joules", "usd"]
    resource_profile_id: str = Field(min_length=1, max_length=128)

    @field_validator("value", mode="before")
    @classmethod
    def validate_finite_cost(cls, value):
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not isfinite(float(value))
        ):
            raise ValueError("resource cost must be finite and numeric")
        return float(value)

    @field_validator("resource_profile_id")
    @classmethod
    def validate_profile_id(cls, value):
        if (
            not _SAFE_IDENTIFIER.fullmatch(value)
            or re.match(r"^[A-Za-z]:", value)
            or "://" in value
        ):
            raise ValueError("resource profile must be a safe identifier")
        return value


class ExperimentRunRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1, max_length=128)
    experiment_id: str = Field(min_length=1, max_length=128)
    status: Literal["FINISHED"]
    task_type: TaskType
    objective_metric: str = Field(min_length=1, max_length=128)
    objective_direction: MetricDirection
    metric_source: Literal["training_cv"]
    cv_folds: int = Field(ge=2, le=100)
    random_seed: int = Field(ge=0, le=4_294_967_295)
    dataset_signature: str = Field(min_length=1, max_length=256)
    model_name: str = Field(min_length=1, max_length=128)
    configuration_id: str = Field(min_length=1, max_length=128)
    metrics: dict[str, float]
    started_at: datetime | None = None
    ended_at: datetime | None = None
    runtime_seconds: float | None = Field(default=None, ge=0)
    trial_count: int | None = Field(default=None, ge=1)
    resource_cost: ResourceCostEvidence | None = None

    @field_validator("metrics", mode="before")
    @classmethod
    def validate_finite_metrics(cls, value):
        if not isinstance(value, Mapping) or not value:
            raise ValueError("metrics must be a non-empty mapping")
        for name, metric in value.items():
            if (
                not isinstance(name, str)
                or isinstance(metric, bool)
                or not isinstance(metric, Real)
                or not isfinite(float(metric))
            ):
                raise ValueError("metrics must contain finite numeric values")
        return value

    @field_validator(
        "run_id",
        "experiment_id",
        "dataset_signature",
        "configuration_id",
    )
    @classmethod
    def validate_safe_identifiers(cls, value):
        if (
            not _SAFE_IDENTIFIER.fullmatch(value)
            or re.match(r"^[A-Za-z]:", value)
            or "://" in value
            or value.lower().startswith("file:")
        ):
            raise ValueError("identifier must not contain a path or URI")
        return value

    @field_validator("model_name")
    @classmethod
    def validate_safe_model_name(cls, value):
        if not _SAFE_MODEL_NAME.fullmatch(value):
            raise ValueError("model_name must be a safe identifier")
        return value

    @model_validator(mode="after")
    def validate_objective_metric(self):
        if set(self.metrics) != {self.objective_metric}:
            raise ValueError(
                "metrics must contain only the declared objective metric"
            )
        return self


class ExperimentHistory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    eligible_runs: list[ExperimentRunRecord]
    retrieved_run_count: int = Field(ge=0)
    excluded_run_count: int = Field(ge=0)
    exclusion_reasons: dict[str, int]
    run_status_counts: dict[str, int] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_counts(self):
        if len(self.eligible_runs) + self.excluded_run_count != (
            self.retrieved_run_count
        ):
            raise ValueError(
                "Eligible and excluded counts must match retrieved runs"
            )
        if sum(self.exclusion_reasons.values()) != self.excluded_run_count:
            raise ValueError(
                "Exclusion reason counts must match excluded runs"
            )
        if any(count < 0 for count in self.run_status_counts.values()):
            raise ValueError("Run status counts must be non-negative")
        if (
            self.run_status_counts
            and sum(self.run_status_counts.values()) != self.retrieved_run_count
        ):
            raise ValueError(
                "Run status counts must match retrieved runs"
            )
        return self


class ExperimentAnalysisContext(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    task_type: TaskType | None = None
    objective_metric: str | None = Field(default=None, min_length=1)
    dataset_signature: str | None = Field(default=None, min_length=1)
    exact_dataset_match: bool = False

    @field_validator("dataset_signature")
    @classmethod
    def validate_dataset_signature(cls, value):
        if value is not None and (
            not _SAFE_IDENTIFIER.fullmatch(value)
            or re.match(r"^[A-Za-z]:", value)
            or "://" in value
            or value.lower().startswith("file:")
        ):
            raise ValueError("dataset_signature must not be a path or URI")
        return value

    @model_validator(mode="after")
    def validate_compatibility(self):
        if self.objective_metric is not None and self.task_type is None:
            raise ValueError(
                "task_type is required when objective_metric is provided"
            )
        if (
            self.task_type is not None
            and self.objective_metric is not None
            and self.objective_metric
            not in METRIC_DIRECTIONS[self.task_type]
        ):
            raise ValueError(
                "objective_metric is incompatible with task_type"
            )
        if self.exact_dataset_match and self.dataset_signature is None:
            raise ValueError(
                "dataset_signature is required for exact matching"
            )
        return self


class NumericSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    count: int = Field(ge=0)
    minimum: float | None
    mean: float | None
    median: float | None
    maximum: float | None

    @model_validator(mode="after")
    def validate_statistics(self):
        values = (self.minimum, self.mean, self.median, self.maximum)
        if self.count == 0:
            if any(value is not None for value in values):
                raise ValueError(
                    "Empty summaries must not contain statistic values"
                )
            return self
        if any(value is None or not isfinite(value) for value in values):
            raise ValueError(
                "Non-empty summaries require finite statistic values"
            )
        if not (
            self.minimum
            <= self.mean
            <= self.maximum
            and self.minimum
            <= self.median
            <= self.maximum
        ):
            raise ValueError("Summary statistics are inconsistent")
        if self.minimum < 0:
            raise ValueError("Runtime and trial summaries must be non-negative")
        return self


class ExperimentGroupSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    task_type: TaskType
    model_name: str = Field(min_length=1)
    objective_metric: str = Field(min_length=1)
    objective_direction: MetricDirection
    dataset_signature: str = Field(min_length=1)
    eligible_experiment_count: int = Field(ge=1)
    best_cv_score: float
    mean_cv_score: float
    runtime_summary: NumericSummary
    trial_count_summary: NumericSummary


class DatasetCompatibilityInfo(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    requested_signature: str | None
    exact_match_requested: bool
    status: Literal[
        "not_requested",
        "exact_match",
        "all_match",
        "mismatch_present",
        "no_match",
    ]
    compatible_experiment_count: int = Field(ge=0)
    incompatible_experiment_count: int = Field(ge=0)


class ExperimentAnalysisMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    method: Literal["within_group_mean_v1"]
    retrieved_run_count: int = Field(ge=0)
    source_eligible_run_count: int = Field(ge=0)
    source_excluded_run_count: int = Field(ge=0)
    run_status_counts: dict[str, int]
    unclassified_status_experiment_count: int = Field(ge=0)
    context: ExperimentAnalysisContext


class ExperimentHistoryAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    eligible_experiments: list[ExperimentRunRecord]
    eligible_experiment_count: int = Field(ge=0)
    successful_experiments: list[ExperimentRunRecord]
    poor_performing_experiments: list[ExperimentRunRecord]
    failed_experiment_count: int = Field(ge=0)
    incomplete_experiment_count: int = Field(ge=0)
    excluded_experiment_count: int = Field(ge=0)
    exclusion_summary: dict[str, int]
    groups: list[ExperimentGroupSummary]
    dataset_compatibility: DatasetCompatibilityInfo
    runtime_summary: NumericSummary
    trial_count_summary: NumericSummary
    model_distribution: dict[str, int]
    analysis_metadata: ExperimentAnalysisMetadata

    @model_validator(mode="after")
    def validate_analysis_counts(self):
        if self.eligible_experiment_count != len(self.eligible_experiments):
            raise ValueError(
                "Eligible experiment count must match eligible records"
            )
        if any(count < 0 for count in self.exclusion_summary.values()):
            raise ValueError("Exclusion counts must be non-negative")
        if sum(self.exclusion_summary.values()) != (
            self.excluded_experiment_count
        ):
            raise ValueError(
                "Exclusion summary must match excluded experiment count"
            )
        if len(self.successful_experiments) + len(
            self.poor_performing_experiments
        ) != len(self.eligible_experiments):
            raise ValueError(
                "Eligible experiments must be classified exactly once"
            )
        if sum(self.model_distribution.values()) != len(
            self.eligible_experiments
        ):
            raise ValueError(
                "Model distribution must match eligible experiment count"
            )
        if (
            self.eligible_experiment_count + self.excluded_experiment_count
            != self.analysis_metadata.retrieved_run_count
        ):
            raise ValueError(
                "Eligible and excluded counts must match retrieved runs"
            )
        return self


class RecommendationMonitoringEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    dataset_drift: bool | None = None
    drifted_features: list[str] = Field(default_factory=list)
    performance_available: bool = False
    baseline_comparison_status: Literal[
        "compared",
        "unavailable",
        "incompatible",
    ] | None = None
    baseline_metric_differences: dict[str, float] = Field(
        default_factory=dict
    )

    @field_validator("baseline_metric_differences", mode="before")
    @classmethod
    def validate_finite_baseline_differences(cls, value):
        if not isinstance(value, Mapping):
            raise ValueError("baseline differences must be a mapping")
        for name, difference in value.items():
            if (
                not isinstance(name, str)
                or isinstance(difference, bool)
                or not isinstance(difference, Real)
                or not isfinite(float(difference))
            ):
                raise ValueError("baseline differences must be finite numbers")
        return value


class ApprovedAutoMLTemplate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    template_id: str = Field(min_length=1, max_length=128)
    task_type: TaskType
    model_name: str = Field(min_length=1, max_length=128)
    configuration_id: str = Field(min_length=1, max_length=128)
    configuration: dict[str, _TEMPLATE_VALUE] = Field(max_length=100)

    @field_validator("template_id", "configuration_id")
    @classmethod
    def validate_template_ids(cls, value):
        if (
            not _SAFE_IDENTIFIER.fullmatch(value)
            or re.match(r"^[A-Za-z]:", value)
            or "://" in value
            or value.lower().startswith("file:")
        ):
            raise ValueError("template IDs must be safe identifiers")
        return value

    @field_validator("model_name")
    @classmethod
    def validate_template_model_name(cls, value):
        if not _SAFE_MODEL_NAME.fullmatch(value):
            raise ValueError("template model_name must be safe")
        return value

    @field_validator("configuration", mode="before")
    @classmethod
    def validate_template_configuration(cls, value):
        if not isinstance(value, Mapping):
            raise ValueError("template configuration must be a mapping")
        for key, setting in value.items():
            if not isinstance(key, str) or not re.fullmatch(
                r"[A-Za-z][A-Za-z0-9_.-]{0,63}",
                key,
            ):
                raise ValueError("template parameter names must be safe")
            if _SENSITIVE_SETTING_NAME.search(key):
                raise ValueError("sensitive settings are not allowed in templates")
            if isinstance(setting, str) and (
                len(setting) > 256
                or "/" in setting
                or "\\" in setting
                or "://" in setting
                or setting.lower().startswith("file:")
                or re.match(r"^[A-Za-z]:", setting)
            ):
                raise ValueError("template values must not contain paths")
            if isinstance(setting, float) and not isfinite(setting):
                raise ValueError("template values must be finite")
        return value


class ApprovedAutoMLTemplateCatalog(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    catalog_id: str = Field(min_length=1, max_length=128)
    catalog_version: str = Field(min_length=1, max_length=64)
    approval_status: Literal["approved"]
    templates: list[ApprovedAutoMLTemplate] = Field(
        min_length=1,
        max_length=100,
    )

    @model_validator(mode="after")
    def validate_unique_template_ids(self):
        template_ids = [template.template_id for template in self.templates]
        if len(set(template_ids)) != len(template_ids):
            raise ValueError("Template IDs must be unique")
        return self


class RecommendationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    task_type: TaskType
    objective_metric: str = Field(min_length=1, max_length=128)
    dataset_signature: str | None = Field(default=None, min_length=1)
    exact_dataset_match: bool = False
    approved_template_catalog: ApprovedAutoMLTemplateCatalog | None = None
    monitoring_evidence: RecommendationMonitoringEvidence | None = None

    @field_validator("dataset_signature")
    @classmethod
    def validate_request_dataset_signature(cls, value):
        if value is not None and (
            not _SAFE_IDENTIFIER.fullmatch(value)
            or re.match(r"^[A-Za-z]:", value)
            or "://" in value
            or value.lower().startswith("file:")
        ):
            raise ValueError("dataset_signature must be a safe identifier")
        return value

    @model_validator(mode="after")
    def validate_request_metric(self):
        if self.objective_metric not in METRIC_DIRECTIONS[self.task_type]:
            raise ValueError(
                "objective_metric is incompatible with task_type"
            )
        if self.exact_dataset_match and self.dataset_signature is None:
            raise ValueError(
                "dataset_signature is required for exact matching"
            )
        return self


class RankingPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    policy_version: Literal["aei-pareto-v1"] = "aei-pareto-v1"


class ExperimentRecommendation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    rank: int | None = Field(default=None, ge=1)
    relative_score: float | None = Field(
        default=None,
        ge=0,
        le=1,
        allow_inf_nan=False,
    )
    run_id: str | None = None
    template_id: str | None = None
    source: Literal["historical", "approved_template"]
    model_name: str = Field(min_length=1)
    task_type: TaskType
    objective_metric: str = Field(min_length=1)
    objective_direction: MetricDirection
    training_cv_score: float | None = Field(
        default=None,
        allow_inf_nan=False,
    )
    runtime_seconds: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
    )
    trial_count: int | None = Field(default=None, ge=1)
    resource_cost: ResourceCostEvidence | None = None
    configuration_id: str = Field(min_length=1)
    configuration: dict[str, _TEMPLATE_VALUE] | None = None
    pareto_front: int | None = Field(default=None, ge=1)
    evidence_notes: list[str]
    missing_evidence: list[
        Literal[
            "training_cv_score",
            "runtime",
            "trial_count",
            "resource_cost",
        ]
    ]
    data_provenance: Literal[
        "validated_training_cv",
        "approved_automl_template",
    ]

    @field_validator("run_id", "template_id", "configuration_id")
    @classmethod
    def validate_recommendation_identifiers(cls, value):
        if value is not None and (
            not _SAFE_IDENTIFIER.fullmatch(value)
            or re.match(r"^[A-Za-z]:", value)
            or "://" in value
            or value.lower().startswith("file:")
        ):
            raise ValueError("recommendation identifiers must be safe")
        return value

    @field_validator("model_name")
    @classmethod
    def validate_recommendation_model_name(cls, value):
        if not _SAFE_MODEL_NAME.fullmatch(value):
            raise ValueError("recommendation model name must be safe")
        return value

    @model_validator(mode="after")
    def validate_source_fields(self):
        if self.source == "historical":
            if (
                self.run_id is None
                or self.template_id is not None
                or self.rank is None
                or self.relative_score is None
                or self.training_cv_score is None
                or self.pareto_front is None
                or self.data_provenance != "validated_training_cv"
                or self.configuration is not None
            ):
                raise ValueError("Historical recommendation fields are invalid")
        elif (
            self.template_id is None
            or self.run_id is not None
            or self.rank is not None
            or self.relative_score is not None
            or self.training_cv_score is not None
            or self.pareto_front is not None
            or self.data_provenance != "approved_automl_template"
            or self.configuration is None
        ):
            raise ValueError("Template recommendations must not have scores")
        return self


class RecommendationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    recommendations: list[ExperimentRecommendation]
    ranking_policy_version: Literal["aei-pareto-v1"]
    score_semantics: Literal[
        "normalized_pareto_front_rank_not_probability"
    ]
    cold_start_status: Literal[
        "historical_evidence",
        "approved_templates",
        "no_history_no_templates",
    ]
    data_provenance: Literal[
        "historical_training_cv",
        "approved_template",
        "none",
    ]
    active_dimensions: list[
        Literal["predictive_quality", "runtime", "trial_count", "resource_cost"]
    ]
    omitted_dimensions: dict[str, str]
    excluded_candidate_count: int = Field(ge=0)
    exclusion_summary: dict[str, int]
    pareto_front_count: int = Field(ge=0)
    monitoring_evidence: RecommendationMonitoringEvidence | None = None
    explanation: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_result_consistency(self):
        if any(count < 0 for count in self.exclusion_summary.values()):
            raise ValueError("Exclusion counts must be non-negative")
        if sum(self.exclusion_summary.values()) != self.excluded_candidate_count:
            raise ValueError(
                "Exclusion summary must match excluded candidate count"
            )
        if self.cold_start_status == "historical_evidence":
            if (
                not self.recommendations
                or self.data_provenance != "historical_training_cv"
                or self.pareto_front_count < 1
            ):
                raise ValueError("Historical ranking result is inconsistent")
        elif self.cold_start_status == "approved_templates":
            if (
                not self.recommendations
                or self.data_provenance != "approved_template"
                or self.pareto_front_count != 0
            ):
                raise ValueError("Cold-start template result is inconsistent")
        elif (
            self.recommendations
            or self.data_provenance != "none"
            or self.pareto_front_count != 0
        ):
            raise ValueError("Empty cold-start result is inconsistent")
        return self


class ExperimentRecommendationAPIRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    task_type: TaskType
    objective_metric: StrictStr = Field(min_length=1, max_length=128)
    dataset_signature: StrictStr | None = Field(
        default=None,
        min_length=1,
        max_length=256,
    )
    exact_dataset_matching: StrictBool = False
    result_count: StrictInt = Field(default=10, ge=1, le=50)
    ranking_policy: Literal["aei-pareto-v1"] | None = None
    explanation_enabled: StrictBool = True

    @field_validator("dataset_signature")
    @classmethod
    def validate_api_dataset_signature(cls, value):
        if value is not None and (
            not value.strip()
            or not _SAFE_IDENTIFIER.fullmatch(value)
            or re.match(r"^[A-Za-z]:", value)
            or "://" in value
            or value.lower().startswith("file:")
        ):
            raise ValueError("dataset_signature must be a safe identifier")
        return value

    @model_validator(mode="after")
    def validate_api_request(self):
        if self.objective_metric not in METRIC_DIRECTIONS[self.task_type]:
            raise ValueError(
                "objective_metric is incompatible with task_type"
            )
        if self.exact_dataset_matching and self.dataset_signature is None:
            raise ValueError(
                "dataset_signature is required for exact matching"
            )
        return self


class ArchiveCandidateExplanation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    candidate_index: StrictInt = Field(ge=1)
    source: Literal["historical", "approved_template"]
    rank: StrictInt | None = Field(default=None, ge=1)
    run_id: StrictStr | None = None
    template_id: StrictStr | None = None
    model_name: StrictStr = Field(min_length=1, max_length=128)
    pareto_front: StrictInt | None = Field(default=None, ge=1)
    explanation: StrictStr = Field(min_length=1, max_length=1_000)

    @field_validator("explanation")
    @classmethod
    def validate_explanation_text(cls, value):
        if not value.strip():
            raise ValueError("explanation must not be blank")
        return value


class ArchiveExplanationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    summary: StrictStr = Field(min_length=1, max_length=1_000)
    candidate_explanations: list[ArchiveCandidateExplanation] = Field(
        max_length=50
    )
    explanation_source: Literal["ollama", "deterministic_fallback"]
    fallback_reason: Literal["llm_unavailable_or_invalid"] | None = None

    @field_validator("summary")
    @classmethod
    def validate_summary_text(cls, value):
        if not value.strip():
            raise ValueError("summary must not be blank")
        return value


class ExplainedExperimentRecommendation(ExperimentRecommendation):
    archive_explanation: StrictStr | None = Field(
        default=None,
        min_length=1,
        max_length=1_000,
    )

    @field_validator("archive_explanation")
    @classmethod
    def validate_archive_explanation(cls, value):
        if value is not None and not value.strip():
            raise ValueError("archive explanation must not be blank")
        return value


class ExperimentRecommendationAPIResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    status: Literal["success"]
    task_type: TaskType
    objective_metric: StrictStr
    data_source: Literal["mlflow_experiment_history"]
    historical_experiment_count: StrictInt = Field(ge=0)
    eligible_experiment_count: StrictInt = Field(ge=0)
    excluded_experiment_count: StrictInt = Field(ge=0)
    exclusion_reasons: dict[StrictStr, StrictInt]
    cold_start: StrictBool
    ranking_policy_version: Literal["aei-pareto-v1"]
    recommendations: list[ExplainedExperimentRecommendation] = Field(
        max_length=50
    )
    explanation_status: Literal["generated", "fallback", "disabled"]
    explanation_summary: StrictStr | None = Field(
        default=None,
        min_length=1,
        max_length=1_000,
    )
    training_started: Literal[False] = False

    @model_validator(mode="after")
    def validate_api_response_consistency(self):
        if (
            self.historical_experiment_count
            != self.eligible_experiment_count + self.excluded_experiment_count
        ):
            raise ValueError(
                "Historical, eligible, and excluded counts are inconsistent"
            )
        if any(value < 0 for value in self.exclusion_reasons.values()):
            raise ValueError("Exclusion counts must be non-negative")
        if sum(self.exclusion_reasons.values()) != (
            self.excluded_experiment_count
        ):
            raise ValueError(
                "Exclusion reasons must match the excluded count"
            )
        has_historical = any(
            item.source == "historical"
            for item in self.recommendations
        )
        has_templates = any(
            item.source == "approved_template"
            for item in self.recommendations
        )
        if has_historical and has_templates:
            raise ValueError(
                "Historical recommendations and templates must not be mixed"
            )
        if self.cold_start == has_historical:
            raise ValueError("Cold-start status does not match recommendations")
        if self.explanation_status == "disabled":
            if self.explanation_summary is not None or any(
                item.archive_explanation is not None
                for item in self.recommendations
            ):
                raise ValueError(
                    "Disabled explanations must not contain ARCHIVE text"
                )
        elif (
            self.explanation_summary is None
            or any(
                item.archive_explanation is None
                for item in self.recommendations
            )
        ):
            raise ValueError("Enabled explanations require ARCHIVE text")
        return self
