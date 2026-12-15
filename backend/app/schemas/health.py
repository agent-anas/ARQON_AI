from pydantic import BaseModel


class RootResponse(BaseModel):
    project: str
    tagline: str
    status: str


class HealthResponse(BaseModel):
    project: str
    status: str
    version: str
    message: str
