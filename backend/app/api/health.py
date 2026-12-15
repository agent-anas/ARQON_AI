from fastapi import APIRouter

from app.core.config import (
    PROJECT_NAME,
    PROJECT_VERSION
)
from app.schemas.errors import InternalServerErrorResponse
from app.schemas.health import HealthResponse

router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={
        500: {
            "model": InternalServerErrorResponse,
            "description": "An unexpected server error occurred.",
        },
    },
)
def health_check() -> HealthResponse:

    return {
        "project": PROJECT_NAME,
        "status": "running",
        "version": PROJECT_VERSION,
        "message": "ARQON AI backend is operational"
    }