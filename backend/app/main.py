from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.core.config import (
    PROJECT_NAME,
    PROJECT_FULL_NAME,
    PROJECT_VERSION,
    API_PREFIX
)

from app.core.logging_config import logger
from app.schemas.errors import InternalServerErrorResponse
from app.schemas.health import RootResponse

from app.api.health import router as health_router
from app.api.datasets import router as datasets_router
from app.api.monitoring import router as monitoring_router
from app.api.experiment_recommendations import (
    router as experiment_recommendations_router,
)


@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("ARQON AI backend started successfully")

    yield

    logger.info("ARQON AI backend shutting down")


app = FastAPI(
    title=PROJECT_NAME,
    description=PROJECT_FULL_NAME,
    version=PROJECT_VERSION,
    lifespan=lifespan
)


@app.exception_handler(Exception)
async def global_exception_handler(
    request: Request,
    exc: Exception
):

    logger.exception(
        "Unhandled exception occurred: %s",
        exc
    )

    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "message": "Internal server error"
        }
    )


@app.get(
    "/",
    response_model=RootResponse,
    responses={
        500: {
            "model": InternalServerErrorResponse,
            "description": "An unexpected server error occurred.",
        },
    },
)
def root():

    logger.info("Root endpoint accessed")

    return {
        "project": PROJECT_NAME,
        "tagline": "Intelligence Beyond Algorithms.",
        "status": "operational"
    }


app.include_router(
    health_router,
    prefix=API_PREFIX,
    tags=["System Health"]
)


app.include_router(
    datasets_router,
    prefix=f"{API_PREFIX}/datasets",
    tags=["Dataset Management"]
)


app.include_router(
    monitoring_router,
    prefix=API_PREFIX
)


app.include_router(
    experiment_recommendations_router,
    prefix=f"{API_PREFIX}/experiments",
)