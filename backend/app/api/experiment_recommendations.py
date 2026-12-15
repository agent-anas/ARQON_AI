import re
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import ValidationError

from app.agents.state import ExperimentMemoryAgentState
from app.core.logging_config import logger
from app.schemas.experiment_recommendation import (
    ArchiveExplanationResult,
    ApprovedAutoMLTemplateCatalog,
    ExperimentAnalysisContext,
    ExperimentRecommendationAPIRequest,
    ExperimentRecommendationAPIResponse,
    ExplainedExperimentRecommendation,
    RankingPolicy,
    RecommendationRequest,
    RecommendationResult,
)
from app.schemas.errors import HTTPErrorResponse
from app.services.aei_recommendation_service import (
    rank_experiment_candidates,
)
from app.services.experiment_analysis_service import (
    analyze_experiment_history,
)
from app.services.experiment_history_service import (
    DEFAULT_HISTORY_LIMIT,
    read_experiment_history,
)
from app.services.experiment_validation_service import (
    CLASSIFICATION_MODELS,
    REGRESSION_MODELS,
)
from app.workflows.experiment_memory_workflow import (
    build_experiment_memory_workflow,
)


class _SanitizedValidationRoute(APIRoute):
    def get_route_handler(self):
        original_handler = super().get_route_handler()

        async def handler(request: Request):
            try:
                return await original_handler(request)
            except RequestValidationError as exc:
                raise HTTPException(
                    status_code=422,
                    detail="Invalid experiment recommendation request",
                ) from exc

        return handler


router = APIRouter(
    tags=["Adaptive Experiment Intelligence"],
    route_class=_SanitizedValidationRoute,
)

_SERVER_TEMPLATE_CATALOG_ID = "arqon-supported-automl-models"
_SERVER_TEMPLATE_CATALOG_VERSION = "automl-model-definitions-v1"


def _server_approved_template_catalog(
    task_type: str,
) -> ApprovedAutoMLTemplateCatalog:
    models = (
        CLASSIFICATION_MODELS
        if task_type == "classification"
        else REGRESSION_MODELS
    )
    templates = []
    for model_name in sorted(models):
        model_id = re.sub(
            r"[^a-z0-9]+",
            "-",
            model_name.lower(),
        ).strip("-")
        template_id = f"{task_type}-{model_id}-v1"
        templates.append({
            "template_id": template_id,
            "task_type": task_type,
            "model_name": model_name,
            "configuration_id": f"default-{model_id}-v1",
            "configuration": {},
        })

    return ApprovedAutoMLTemplateCatalog(
        catalog_id=_SERVER_TEMPLATE_CATALOG_ID,
        catalog_version=_SERVER_TEMPLATE_CATALOG_VERSION,
        approval_status="approved",
        templates=templates,
    )


def _bounded_result(
    result: RecommendationResult,
    result_count: int,
) -> RecommendationResult:
    payload = result.model_dump(mode="python")
    payload["recommendations"] = [
        item.model_dump(mode="python")
        for item in result.recommendations[:result_count]
    ]
    return RecommendationResult.model_validate(payload)


def _validated_archive_explanations(
    workflow_output: dict[str, Any],
    recommendations,
) -> tuple[ArchiveExplanationResult, str]:
    archive_status = workflow_output.get("archive_status")
    if archive_status not in {"completed", "completed_fallback"}:
        raise ValueError("ARCHIVE workflow did not complete")

    explanation = ArchiveExplanationResult.model_validate(
        workflow_output.get("archive_explanation")
    )
    if len(explanation.candidate_explanations) != len(recommendations):
        raise ValueError("ARCHIVE explanation count does not match candidates")

    expected_source = (
        "ollama"
        if archive_status == "completed"
        else "deterministic_fallback"
    )
    if explanation.explanation_source != expected_source:
        raise ValueError("ARCHIVE explanation status is inconsistent")

    for index, (candidate, explained) in enumerate(
        zip(recommendations, explanation.candidate_explanations),
        start=1,
    ):
        if (
            explained.candidate_index != index
            or explained.source != candidate.source
            or explained.rank != candidate.rank
            or explained.run_id != candidate.run_id
            or explained.template_id != candidate.template_id
            or explained.model_name != candidate.model_name
            or explained.pareto_front != candidate.pareto_front
        ):
            raise ValueError("ARCHIVE explanation changed candidate metadata")

    return explanation, (
        "generated"
        if archive_status == "completed"
        else "fallback"
    )


@router.post(
    "/recommendations",
    response_model=ExperimentRecommendationAPIResponse,
    responses={
        422: {
            "model": HTTPErrorResponse,
            "description": "The recommendation request is invalid.",
        },
        500: {
            "model": HTTPErrorResponse,
            "description": "Recommendations or explanations could not be generated.",
        },
        503: {
            "model": HTTPErrorResponse,
            "description": "Experiment history is temporarily unavailable.",
        },
    },
)
def recommend_experiments(
    request: ExperimentRecommendationAPIRequest,
) -> ExperimentRecommendationAPIResponse:
    try:
        history = read_experiment_history(limit=DEFAULT_HISTORY_LIMIT)
    except Exception:
        logger.error("AEI could not retrieve MLflow experiment history")
        raise HTTPException(
            status_code=503,
            detail="Experiment history is temporarily unavailable",
        ) from None

    context = ExperimentAnalysisContext(
        task_type=request.task_type,
        objective_metric=request.objective_metric,
        dataset_signature=request.dataset_signature,
        exact_dataset_match=request.exact_dataset_matching,
    )

    try:
        analysis = analyze_experiment_history(history, context)
        policy = RankingPolicy(
            policy_version=request.ranking_policy or "aei-pareto-v1"
        )
        ranking_request = RecommendationRequest(
            task_type=request.task_type,
            objective_metric=request.objective_metric,
            dataset_signature=request.dataset_signature,
            exact_dataset_match=request.exact_dataset_matching,
            approved_template_catalog=_server_approved_template_catalog(
                request.task_type
            ),
        )
        ranking_result = rank_experiment_candidates(
            analysis,
            ranking_request,
            policy,
        )
        bounded_result = _bounded_result(
            ranking_result,
            request.result_count,
        )
    except (TypeError, ValueError, ValidationError):
        logger.error("AEI could not analyze or rank experiment history")
        raise HTTPException(
            status_code=500,
            detail="Could not generate experiment recommendations",
        ) from None

    explanation_summary = None
    explanation_status = "disabled"
    explanation_by_index: dict[int, str] = {}
    if request.explanation_enabled:
        workflow_state: ExperimentMemoryAgentState = {
            "experiment_analysis": analysis,
            "recommendation_result": bounded_result,
        }
        try:
            workflow_output = build_experiment_memory_workflow().invoke(
                workflow_state
            )
            archive_result, explanation_status = (
                _validated_archive_explanations(
                    workflow_output,
                    bounded_result.recommendations,
                )
            )
        except (TypeError, ValueError, ValidationError):
            logger.error("AEI could not validate ARCHIVE explanations")
            raise HTTPException(
                status_code=500,
                detail="Could not generate recommendation explanations",
            ) from None
        except Exception:
            logger.error("AEI ARCHIVE workflow failed")
            raise HTTPException(
                status_code=500,
                detail="Could not generate recommendation explanations",
            ) from None

        explanation_summary = archive_result.summary
        explanation_by_index = {
            item.candidate_index: item.explanation
            for item in archive_result.candidate_explanations
        }

    response_recommendations = [
        ExplainedExperimentRecommendation.model_validate({
            **item.model_dump(mode="python"),
            "archive_explanation": explanation_by_index.get(index),
        })
        for index, item in enumerate(
            bounded_result.recommendations,
            start=1,
        )
    ]
    return ExperimentRecommendationAPIResponse(
        status="success",
        task_type=request.task_type,
        objective_metric=request.objective_metric,
        data_source="mlflow_experiment_history",
        historical_experiment_count=history.retrieved_run_count,
        eligible_experiment_count=analysis.eligible_experiment_count,
        excluded_experiment_count=analysis.excluded_experiment_count,
        exclusion_reasons=analysis.exclusion_summary,
        cold_start=bounded_result.cold_start_status != "historical_evidence",
        ranking_policy_version=bounded_result.ranking_policy_version,
        recommendations=response_recommendations,
        explanation_status=explanation_status,
        explanation_summary=explanation_summary,
        training_started=False,
    )
