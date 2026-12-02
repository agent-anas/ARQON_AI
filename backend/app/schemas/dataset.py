
from datetime import datetime

from pydantic import BaseModel, ConfigDict


class DatasetResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    id: int
    filename: str
    original_filename: str
    file_format: str
    file_size_bytes: int
    status: str
    created_at: datetime