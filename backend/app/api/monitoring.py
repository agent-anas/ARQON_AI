import pandas as pd
from fastapi import APIRouter, HTTPException

from app.monitoring.drift_service import detect_data_drift
from app.monitoring.performance_service import evaluate_model_performance
from app.schemas.monitoring import (
    DriftMonitoringRequest,
    DriftMonitoringResponse,
    MonitoringHealthResponse,
    MonitoringReportRequest,
    MonitoringReportResponse,
    PerformanceMonitoringRequest,
    PerformanceMonitoringResponse,
)
from app.schemas.errors import HTTPErrorResponse, InternalServerErrorResponse
from app.services.monitoring_service import generate_monitoring_report


router = APIRouter(prefix="/monitoring", tags=["Model Monitoring"])


def _dataframe(records: list[dict]) -> pd.DataFrame:
    return pd.DataFrame.from_records(records)


def _invalid_monitoring_input() -> HTTPException:
    return HTTPException(
        status_code=422,
        detail=(
            "Invalid monitoring input. Check that data is non-empty, "
            "features match, and values are compatible with the selected task."
        ),
    )


@router.post(
    "/drift",
    response_model=DriftMonitoringResponse,
    responses={
        422: {
            "model": HTTPErrorResponse,
            "description": "The monitoring input is invalid.",
        },
        500: {
            "model": InternalServerErrorResponse,
            "description": "An unexpected server error occurred.",
        },
    },
)
def monitor_drift(
    request: DriftMonitoringRequest,
) -> DriftMonitoringResponse:
    try:
        result = detect_data_drift(
            _dataframe(request.reference_data.records),
            _dataframe(request.current_data.records),
        )
        return DriftMonitoringResponse.model_validate(result)
    except (TypeError, ValueError) as exc:
        raise _invalid_monitoring_input() from exc


@router.post(
    "/performance",
    response_model=PerformanceMonitoringResponse,
    responses={
        422: {
            "model": HTTPErrorResponse,
            "description": "The monitoring input is invalid.",
        },
        500: {
            "model": InternalServerErrorResponse,
            "description": "An unexpected server error occurred.",
        },
    },
)
def monitor_performance(
    request: PerformanceMonitoringRequest,
) -> PerformanceMonitoringResponse:
    try:
        result = evaluate_model_performance(
            request.y_true,
            request.y_pred,
            request.task_type,
        )
        return PerformanceMonitoringResponse.model_validate(result)
    except (TypeError, ValueError) as exc:
        raise _invalid_monitoring_input() from exc


@router.post(
    "/report",
    response_model=MonitoringReportResponse,
    responses={
        422: {
            "model": HTTPErrorResponse,
            "description": "The monitoring input is invalid.",
        },
        500: {
            "model": InternalServerErrorResponse,
            "description": "An unexpected server error occurred.",
        },
    },
)
def monitor_report(
    request: MonitoringReportRequest,
) -> MonitoringReportResponse:
    try:
        result = generate_monitoring_report(
            _dataframe(request.reference_data.records),
            _dataframe(request.current_data.records),
            y_true=request.y_true,
            y_pred=request.y_pred,
            task_type=request.task_type,
            baseline_metrics=(
                request.baseline_metrics.metrics
                if request.baseline_metrics is not None
                else None
            ),
            baseline_task_type=(
                request.baseline_metrics.task_type
                if request.baseline_metrics is not None
                else None
            ),
        )
        return MonitoringReportResponse.model_validate(result)
    except (TypeError, ValueError) as exc:
        raise _invalid_monitoring_input() from exc


@router.get(
    "/health",
    response_model=MonitoringHealthResponse,
    responses={
        500: {
            "model": InternalServerErrorResponse,
            "description": "An unexpected server error occurred.",
        },
    },
)
def monitoring_health() -> MonitoringHealthResponse:
    return MonitoringHealthResponse(
        service="model_monitoring",
        status="available",
        drift_engine="Evidently AI",
        performance_engine="scikit-learn",
    )
