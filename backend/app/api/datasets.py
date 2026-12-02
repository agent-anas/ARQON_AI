from fastapi import (
    APIRouter,
    Depends,
    File,
    UploadFile,
    status
)

from sqlalchemy.orm import Session

from app.database.session import get_db
from app.schemas.dataset import DatasetResponse
from app.services.dataset_service import save_dataset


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