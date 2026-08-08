import os
from pydantic import BaseModel, Field

class Settings(BaseModel):
    # LLM Settings
    default_llm_model: str = Field(default="gemma4:cloud")
    embedding_model: str = Field(default="BAAI/bge-m3")
    
    # File Paths
    data_dir: str = Field(default="data/")
    processed_cache_file: str = Field(default="data/processed_cache.json")
    model_cache_dir: str = Field(default="models/")
    
    # Processing Limits
    chunk_size: int = Field(default=1024)
    chunk_overlap: int = Field(default=32)
    hierarchical_chunk_sizes: list = Field(default_factory=lambda: [2048, 512, 128])
    latency_warning_threshold_ms: int = Field(default=300)
    
    # Neo4j Settings
    neo4j_uri: str = Field(default=os.getenv("NEO4J_URI", "bolt://localhost:7687"))
    neo4j_user: str = Field(default=os.getenv("NEO4J_USER", "neo4j"))
    neo4j_password: str = Field(default=os.getenv("NEO4J_PASSWORD", "password123"))
    
    # PostgreSQL / pgvector Settings
    pg_dbname: str = Field(default=os.getenv("PG_DBNAME", "vector_db"))
    pg_user: str = Field(default=os.getenv("PG_USER", "postgres"))
    pg_password: str = Field(default=os.getenv("PG_PASSWORD", "password123"))
    pg_host: str = Field(default=os.getenv("PG_HOST", "localhost"))
    pg_port: str = Field(default=os.getenv("PG_PORT", "5432"))
    
    # Vector DB Indexing
    vector_dimension: int = Field(default=1024)
    hnsw_m: int = Field(default=16)
    hnsw_ef_construction: int = Field(default=64)
    hnsw_ef_search: int = Field(default=100)

settings = Settings()
