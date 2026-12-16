from fastapi import (
    APIRouter,
    Depends,
    File,
    UploadFile,
    HTTPException,
    Query,
    status
)

from sqlalchemy.orm import Session

from app.database.session import get_db
from app.models import Dataset
from app.schemas.dataset import DatasetProfileResponse, DatasetResponse
from app.schemas.errors import HTTPErrorResponse, InternalServerErrorResponse

from app.services.dataset_service import save_dataset
from app.services.profiling_service import (
    DatasetProfileLimitExceeded,
    profile_dataset,
)
from app.services.data_quality_service import calculate_data_quality


router = APIRouter()


@router.post(
    "/upload",
    response_model=DatasetResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        400: {
            "model": HTTPErrorResponse,
            "description": "The upload is empty or is not a CSV file.",
        },
        413: {
            "model": HTTPErrorResponse,
            "description": "The upload exceeds the upload size limit.",
        },
        422: {
            "model": HTTPErrorResponse,
            "description": "The multipart request is invalid.",
        },
        500: {
            "model": HTTPErrorResponse,
            "description": "The dataset could not be stored.",
        },
    },
)
async def upload_dataset(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):

    dataset = await save_dataset(
        file=file,
        db=db
    )

    return dataset


@router.get(
    "",
    response_model=list[DatasetResponse],
    responses={
        500: {
            "model": InternalServerErrorResponse,
            "description": "The dataset catalog could not be loaded.",
        },
    },
)
def list_datasets(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    return (
        db.query(Dataset)
        .order_by(Dataset.created_at.desc(), Dataset.id.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )


@router.get(
    "/{dataset_id}/profile",
    response_model=DatasetProfileResponse,
    response_model_exclude_none=True,
    responses={
        400: {
            "model": HTTPErrorResponse,
            "description": "The stored CSV is invalid or cannot be profiled.",
        },
        404: {
            "model": HTTPErrorResponse,
            "description": "The dataset or its file was not found.",
        },
        413: {
            "model": HTTPErrorResponse,
            "description": "The dataset exceeds the profiling size limit.",
        },
        422: {
            "model": HTTPErrorResponse,
            "description": "The dataset ID is invalid.",
        },
        500: {
            "model": InternalServerErrorResponse,
            "description": "An unexpected server error occurred.",
        },
    },
)
def get_dataset_profile(
    dataset_id: int,
    db: Session = Depends(get_db)
):

    dataset = db.query(Dataset).filter(
        Dataset.id == dataset_id
    ).first()

    if dataset is None:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found"
        )

    try:

        profile = profile_dataset(
            dataset.file_path
        )

        quality = calculate_data_quality(
            profile
        )

        return {
            "dataset_id": dataset.id,
            "filename": dataset.original_filename,
            "original_filename": dataset.original_filename,
            "file_format": dataset.file_format,
            "file_size_bytes": dataset.file_size_bytes,
            "status": dataset.status,
            "created_at": dataset.created_at,
            "profiling": profile,
            "data_quality": quality
        }

    except DatasetProfileLimitExceeded as exc:
        raise HTTPException(
            status_code=413,
            detail=str(exc),
        ) from exc

    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Dataset file not found"
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )