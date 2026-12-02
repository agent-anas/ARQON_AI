
import os
import uuid

from pathlib import Path

from fastapi import HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.models import Dataset


# ==========================================
# ARQON AI PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

UPLOAD_DIR = PROJECT_ROOT / "datasets" / "uploads"

# Maximum upload size: 5 GB
MAX_FILE_SIZE = 5 * 1024 * 1024 * 1024

# Read files in 1 MB chunks
CHUNK_SIZE = 1024 * 1024

# Supported file formats
ALLOWED_EXTENSIONS = {".csv"}


# ==========================================
# DATASET UPLOAD SERVICE
# ==========================================

async def save_dataset(
    file: UploadFile,
    db: Session
):

    original_filename = file.filename

    # Validate filename
    if not original_filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required"
        )

    # Remove directory components
    original_filename = Path(
        original_filename.replace("\\", "/")
    ).name

    # Validate extension
    extension = Path(
        original_filename
    ).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only CSV files are supported"
        )

    # Create upload directory
    UPLOAD_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Generate unique filename
    stored_filename = (
        f"{uuid.uuid4().hex}.csv"
    )

    destination = UPLOAD_DIR / stored_filename

    temporary_file = UPLOAD_DIR / (
        f"{stored_filename}.part"
    )

    file_size = 0

    try:

        # Stream file in chunks
        with temporary_file.open("wb") as output:

            while True:

                chunk = await file.read(CHUNK_SIZE)

                if not chunk:
                    break

                file_size += len(chunk)

                # Enforce 5 GB limit
                if file_size > MAX_FILE_SIZE:

                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds 5 GB limit"
                    )

                output.write(chunk)

        # Reject empty files
        if file_size == 0:

            raise HTTPException(
                status_code=400,
                detail="Empty files are not allowed"
            )

        # Move completed file to final location
        os.replace(
            temporary_file,
            destination
        )

        # Create PostgreSQL metadata record
        dataset = Dataset(
            filename=stored_filename,
            original_filename=original_filename,
            file_path=str(
                destination.relative_to(PROJECT_ROOT)
            ),
            file_format="csv",
            file_size_bytes=file_size,
            status="uploaded"
        )

        db.add(dataset)

        db.commit()

        db.refresh(dataset)

        return dataset

    except Exception as exc:

        # Rollback database transaction
        db.rollback()

        # Remove temporary and incomplete files
        temporary_file.unlink(
            missing_ok=True
        )

        destination.unlink(
            missing_ok=True
        )

        if isinstance(exc, HTTPException):
            raise

        raise HTTPException(
            status_code=500,
            detail="Dataset upload failed"
        ) from exc

    finally:

        await file.close()
