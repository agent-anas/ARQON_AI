import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import URL

# Locate ARQON AI project root
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Load .env configuration
ENV_FILE = PROJECT_ROOT / ".env"
load_dotenv(ENV_FILE)

# Database configuration
DATABASE_HOST = os.getenv("DATABASE_HOST", "localhost")
DATABASE_PORT = int(os.getenv("DATABASE_PORT", "5432"))
DATABASE_NAME = os.getenv("DATABASE_NAME", "arqon_db")
DATABASE_USER = os.getenv("DATABASE_USER", "arqon_app")
DATABASE_PASSWORD = os.getenv("DATABASE_PASSWORD")

DATABASE_ECHO = (
    os.getenv("DATABASE_ECHO", "False").lower() == "true"
)

if not DATABASE_PASSWORD:
    raise RuntimeError("DATABASE_PASSWORD is missing from .env")

# Build PostgreSQL connection URL
DATABASE_URL = URL.create(
    drivername="postgresql+psycopg",
    username=DATABASE_USER,
    password=DATABASE_PASSWORD,
    host=DATABASE_HOST,
    port=DATABASE_PORT,
    database=DATABASE_NAME,
)