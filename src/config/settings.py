from pathlib import Path
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """
    Application Settings loaded from environment variables and .env file.
    Follows Pydantic V2 and 12-factor application design.
    """
    model_config = SettingsConfigDict(
        env_file=str(Path(__file__).resolve().parent.parent.parent / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM & Extraction Settings
    OLLAMA_HOST: str = Field(default="http://localhost:11434", description="Ollama API server URL")
    OLLAMA_MODEL: str = Field(default="gemma4:cloud", description="Ollama model for triple extraction")
    EMBEDDING_MODEL: str = Field(default="BAAI/bge-m3", description="Hugging Face embedding model for vector representation")
    EMBEDDING_DIM: int = Field(default=1024, description="Vector dimensions for BGE-M3 in pgvector")
    RATE_LIMIT_CONCURRENCY: int = Field(default=5, ge=1, description="Max concurrent async batch requests (default: 5)")
    BATCH_DELAY_SECONDS: float = Field(default=0.5, ge=0.0, description="Delay latency between batch requests in seconds")

    # LlamaParse Settings
    LLAMA_CLOUD_API_KEY: Optional[str] = Field(default=None, description="LlamaParse Cloud API Key")

    # Neo4j Settings
    NEO4J_URI: str = Field(default="bolt://localhost:7687", description="Neo4j Bolt connection URI")
    NEO4J_USER: str = Field(default="neo4j", description="Neo4j username")
    NEO4J_PASSWORD: str = Field(default="graphrag_secret_password", description="Neo4j password")

    # PostgreSQL + pgvector Settings
    POSTGRES_HOST: str = Field(default="localhost", description="PostgreSQL host")
    POSTGRES_PORT: int = Field(default=5432, description="PostgreSQL port")
    POSTGRES_DB: str = Field(default="graphrag_db", description="Database name")
    POSTGRES_USER: str = Field(default="postgres", description="PostgreSQL user")
    POSTGRES_PASSWORD: str = Field(default="postgres_secret_password", description="PostgreSQL password")
    POSTGRES_URL: Optional[str] = Field(
        default="postgresql://postgres:postgres_secret_password@localhost:5432/graphrag_db",
        description="Full SQLAlchemy/asyncpg connection URL"
    )

    # Path Settings
    PROJECT_ROOT: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent.parent.parent
    )
    DATA_DIR: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent.parent.parent / "data"
    )
    ONTOLOGY_PATH: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent.parent.parent / "ontology_schema.yaml"
    )


# Singleton factory instance
settings = AppSettings()
