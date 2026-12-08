from fastapi import (
    APIRouter,
    Depends,
    File,
    UploadFile,
    HTTPException,
    status
)

from sqlalchemy.orm import Session

from app.database.session import get_db
from app.models import Dataset
from app.schemas.dataset import DatasetResponse

from app.services.dataset_service import save_dataset
from app.services.profiling_service import profile_dataset
from app.services.data_quality_service import calculate_data_quality


router = APIRouter()


@router.post(
    "/upload",
    response_model=DatasetResponse,
    status_code=status.HTTP_201_CREATED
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


@router.get("/{dataset_id}/profile")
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
            "profiling": profile,
            "data_quality": quality
        }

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