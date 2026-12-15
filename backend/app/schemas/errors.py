from typing import Any

from pydantic import BaseModel


class HTTPErrorResponse(BaseModel):
    detail: str | list[dict[str, Any]]


class InternalServerErrorResponse(BaseModel):
    status: str
    message: str
