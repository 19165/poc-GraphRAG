import json
from typing import List, Dict, Any, Optional
import asyncpg

from src.extraction.schema import DoCoChunk
from src.config.logger import logger


class PgVectorManager:
    """
    Manages PostgreSQL + pgvector vector store operations for DoCo Chunks.
    Uses HNSW index (cosine distance) for sub-millisecond vector similarity search.
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 5432,
        database: str = "graphrag_db",
        user: str = "postgres",
        password: str = "postgres_secret_password",
    ):
        self.host = host
        self.port = port
        self.database = database
        self.user = user
        self.password = password
        self.pool: Optional[asyncpg.Pool] = None

    async def connect(self):
        """Initializes connection pool."""
        if self.pool is None or self.pool._closed:
            self.pool = await asyncpg.create_pool(
                host=self.host,
                port=self.port,
                database=self.database,
                user=self.user,
                password=self.password,
                min_size=1,
                max_size=10,
                command_timeout=60,
            )

    async def close(self):
        """Closes connection pool."""
        if self.pool and not self.pool._closed:
            await self.pool.close()
            self.pool = None

    async def init_db(self, vector_dim: int = 1024):
        """
        Enables pgvector extension and creates doco_chunks table with HNSW index.
        """
        await self.connect()
        async with self.pool.acquire() as conn:
            # Enable vector extension
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")

            # Check if existing table matches vector_dim
            table_exists = await conn.fetchval("SELECT to_regclass('doco_chunks') IS NOT NULL;")
            if table_exists:
                table_info = await conn.fetchrow(
                    """
                    SELECT atttypmod FROM pg_attribute 
                    WHERE attrelid = 'doco_chunks'::regclass AND attname = 'embedding';
                    """
                )
                if table_info and table_info["atttypmod"] != vector_dim:
                    logger.info(f"🔄 Migrating doco_chunks table to vector_dim={vector_dim}...")
                    await conn.execute("DROP TABLE IF EXISTS doco_chunks CASCADE;")

            # Create doco_chunks table
            await conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS doco_chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    chapter_id TEXT NOT NULL,
                    section_id TEXT NOT NULL,
                    chapter_title TEXT,
                    section_title TEXT,
                    page_number INT,
                    content TEXT NOT NULL,
                    token_count INT,
                    content_hash TEXT,
                    next_chunk_id TEXT,
                    embedding vector({vector_dim}),
                    metadata JSONB,
                    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

            # Create HNSW index for cosine distance
            await conn.execute(
                """
                CREATE INDEX IF NOT EXISTS doco_chunks_embedding_hnsw_idx 
                ON doco_chunks USING hnsw (embedding vector_cosine_ops)
                WITH (m = 16, ef_construction = 64);
                """
            )

    async def insert_chunks(
        self,
        chunks: List[DoCoChunk],
        embeddings: List[List[float]],
    ):
        """
        Inserts chunks and their dense embeddings into pgvector.
        Uses UPSERT (ON CONFLICT DO UPDATE) for idempotency.
        """
        await self.connect()
        async with self.pool.acquire() as conn:
            for chunk, emb in zip(chunks, embeddings):
                metadata = {
                    "document_id": chunk.document_id,
                    "chapter_id": chunk.chapter_id,
                    "section_id": chunk.section_id,
                    "chapter_title": chunk.chapter_title,
                    "section_title": chunk.section_title,
                    "page_number": chunk.page_number,
                    "next_chunk_id": chunk.next_chunk_id,
                }
                emb_str = f"[{','.join(map(str, emb))}]"

                await conn.execute(
                    """
                    INSERT INTO doco_chunks (
                        id, document_id, chapter_id, section_id,
                        chapter_title, section_title, page_number,
                        content, token_count, content_hash, next_chunk_id,
                        embedding, metadata
                    ) VALUES (
                        $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11,
                        $12::vector, $13::jsonb
                    )
                    ON CONFLICT (id) DO UPDATE SET
                        content = EXCLUDED.content,
                        embedding = EXCLUDED.embedding,
                        metadata = EXCLUDED.metadata;
                    """,
                    chunk.id,
                    chunk.document_id,
                    chunk.chapter_id,
                    chunk.section_id,
                    chunk.chapter_title,
                    chunk.section_title,
                    chunk.page_number,
                    chunk.content,
                    chunk.token_count,
                    chunk.content_hash,
                    chunk.next_chunk_id,
                    emb_str,
                    json.dumps(metadata),
                )

    async def vector_search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        ef_search: int = 100,
        filter_document_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Performs approximate nearest neighbor cosine search using HNSW index.
        Sets session-level hnsw.ef_search dynamically for precision tuning.
        """
        await self.connect()
        emb_str = f"[{','.join(map(str, query_embedding))}]"

        query = """
            SELECT 
                id, document_id, chapter_title, section_title, page_number,
                content, next_chunk_id, metadata,
                1 - (embedding <=> $1::vector) AS cosine_similarity
            FROM doco_chunks
        """
        params: List[Any] = [emb_str]

        if filter_document_id:
            query += " WHERE document_id = $2"
            params.append(filter_document_id)

        query += f" ORDER BY embedding <=> $1::vector LIMIT {top_k};"

        try:
            async with self.pool.acquire() as conn:
                await conn.execute(f"SET LOCAL hnsw.ef_search = {ef_search};")
                rows = await conn.fetch(query, *params)
                return [dict(row) for row in rows]
        except (asyncpg.InterfaceError, asyncpg.PostgresConnectionError):
            # Reconnect once on stale connection
            self.pool = None
            await self.connect()
            async with self.pool.acquire() as conn:
                await conn.execute(f"SET LOCAL hnsw.ef_search = {ef_search};")
                rows = await conn.fetch(query, *params)
                return [dict(row) for row in rows]
