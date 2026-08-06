import os
import logging
from typing import List, Dict
import psycopg2
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer
from tenacity import retry, stop_after_attempt, wait_exponential

from src.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VectorClient:
    """
    คลาสสำหรับจัดการระบบ Vector Database (pgvector)
    [Task 2.1] มีการโหลดโมเดล BAAI/BGE-M3 พร้อมระบบ Caching & Retry
    [Task 2.2] บันทึกข้อมูล Embedding คู่กับ Shared Chunk ID เพื่อใช้ข้ามระบบกับ Graph
    """
    def __init__(self, model_name: str = None, cache_dir: str = None, db_params: dict = None):
        self.model_name = model_name or settings.embedding_model
        self.cache_dir = cache_dir or settings.model_cache_dir
        
        # กำหนด Environment Variable เพื่อบอก HuggingFace ว่าให้ Cache โมเดลไว้ตรงไหน
        os.environ["HF_HOME"] = os.path.abspath(self.cache_dir)
        os.makedirs(self.cache_dir, exist_ok=True)
        
        self.db_params = db_params or {
            "dbname": settings.pg_dbname,
            "user": settings.pg_user,
            "password": settings.pg_password,
            "host": settings.pg_host,
            "port": settings.pg_port
        }
        
        # เชื่อมต่อ DB และโหลดโมเดล
        self.conn = self._connect_db()
        self.model = self._load_model_with_retry()

    def _connect_db(self):
        try:
            conn = psycopg2.connect(**self.db_params)
            conn.autocommit = True
            
            # เปิดใช้งาน Extension pgvector
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                # สร้างตาราง document_chunks สำหรับเก็บ embeddings 
                # หมายเหตุ: Vector Dimension ตาม config (ค่าเริ่มต้น 1024)
                cur.execute(f"""
                    CREATE TABLE IF NOT EXISTS document_chunks (
                        chunk_id VARCHAR(255) PRIMARY KEY,
                        text TEXT,
                        embedding vector({settings.vector_dimension})
                    )
                """)
            # Register pgvector type กับ psycopg2
            register_vector(conn)
            logger.info("Connected to PostgreSQL and initialized pgvector.")
            return conn
        except Exception as e:
            logger.error(f"Failed to connect to PostgreSQL. Make sure docker-compose is running. Error: {e}")
            raise

    # [Task 2.1] ระบบ Retry Mechanism ถ้าล้มเหลวให้รอเวลาแล้วลองใหม่ สูงสุด 5 ครั้ง
    @retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=1, min=4, max=30))
    def _load_model_with_retry(self) -> SentenceTransformer:
        """
        โหลดโมเดลเข้าหน่วยความจำ โดยเช็ค Local Cache ก่อนเพื่อตัดปัญหาเน็ตเวิร์ค
        (Offline mode ถ้าระบบเจอไฟล์โมเดลแล้ว)
        """
        logger.info(f"Loading embedding model: {self.model_name}...")
        
        # ค้นหาว่ามีโฟลเดอร์ Cache ของ HuggingFace สำหรับโมเดลนี้แล้วหรือยัง
        # รูปแบบ: models--BAAI--bge-m3
        safe_model_name = self.model_name.replace("/", "--")
        cache_path = os.path.join(self.cache_dir, f"models--{safe_model_name}")
        
        local_only = False
        if os.path.exists(cache_path) and os.path.isdir(cache_path) and "snapshots" in os.listdir(cache_path):
            logger.info(f"Local cache found at {cache_path}. Forcing local_files_only=True to prevent network hangs.")
            local_only = True
            
        try:
            model = SentenceTransformer(
                self.model_name, 
                cache_folder=self.cache_dir,
                local_files_only=local_only
            )
            logger.info("Embedding model loaded successfully.")
            return model
        except Exception as e:
            if local_only:
                logger.warning(f"Incomplete local cache detected. Falling back to download... (Error: {e})")
                model = SentenceTransformer(self.model_name, cache_folder=self.cache_dir, local_files_only=False)
                logger.info("Embedding model downloaded and loaded successfully.")
                return model
            else:
                logger.error(f"Error loading model {self.model_name}. Retrying... Error: {e}")
                raise

    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """แปลงข้อความเป็น Vector (Embedding)"""
        # normalize_embeddings=True ช่วยให้สามารถใช้ Dot Product แทน Cosine Similarity ได้หากต้องการเพื่อความเร็ว
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        return embeddings.tolist()

    def ingest_chunks(self, chunks: List[Dict[str, str]]):
        """
        [Task 2.2] นำ Chunks ที่หั่นมา เขียนลง Vector DB
        โครงสร้าง Input: [{'chunk_id': 'xxx', 'text': 'yyy'}, ...]
        """
        if not chunks:
            return

        texts = [c['text'] for c in chunks]
        chunk_ids = [c['chunk_id'] for c in chunks]
        
        logger.info(f"Generating embeddings for {len(chunks)} chunks...")
        embeddings = self.get_embeddings(texts)

        logger.info("Upserting into pgvector...")
        with self.conn.cursor() as cur:
            for c_id, txt, emb in zip(chunk_ids, texts, embeddings):
                # ใช้ ON CONFLICT DO UPDATE เพื่อทำ Idempotent Ingestion เหมือนที่ทำใน Graph DB
                cur.execute("""
                    INSERT INTO document_chunks (chunk_id, text, embedding)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (chunk_id) DO UPDATE 
                    SET text = EXCLUDED.text,
                        embedding = EXCLUDED.embedding
                """, (c_id, txt, emb))
                
        logger.info(f"Successfully ingested {len(chunks)} chunks into Vector DB.")

    def build_hnsw_index(self):
        """
        [Task 2.3] สร้าง HNSW Index บน Vector Column เพื่อทำให้การค้นหา Nearest Neighbors เร็วขึ้น
        และตั้งค่า ef_search เพื่อความแม่นยำในการค้นหา (Recall)
        """
        logger.info("Building HNSW index on vector database...")
        with self.conn.cursor() as cur:
            # สร้าง Index แบบ HNSW โดยใช้ Cosine Distance (vector_cosine_ops)
            cur.execute(f"""
                CREATE INDEX IF NOT EXISTS document_chunks_embedding_idx 
                ON document_chunks USING hnsw (embedding vector_cosine_ops) 
                WITH (m = {settings.hnsw_m}, ef_construction = {settings.hnsw_ef_construction})
            """)
            # ปรับจูนพารามิเตอร์ hnsw.ef_search 
            cur.execute(f"SET hnsw.ef_search = {settings.hnsw_ef_search}")
            
        logger.info("HNSW index created and ef_search tuned successfully.")

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, str]]:
        """
        ค้นหาข้อความที่ใกล้เคียงกับคำถามมากที่สุดใน Vector DB
        """
        if not query:
            return []
            
        logger.info(f"Searching vector DB for query: '{query}'")
        # สร้าง embedding สำหรับคำถาม (ใช้ get_embeddings ที่มีอยู่แล้ว)
        query_embedding = self.get_embeddings([query])[0]
        
        results = []
        with self.conn.cursor() as cur:
            # ค้นหาด้วย Cosine Distance (<=>) 
            # และหาความคล้ายคลึงโดยคำนวณ 1 - distance
            cur.execute(f"""
                SELECT chunk_id, text, 1 - (embedding <=> %s::vector) AS similarity
                FROM document_chunks
                ORDER BY embedding <=> %s::vector
                LIMIT %s
            """, (query_embedding, query_embedding, top_k))
            
            for row in cur.fetchall():
                chunk_id, text, similarity = row
                results.append({
                    "chunk_id": chunk_id,
                    "text": text,
                    "similarity": similarity
                })
                
        return results

    def close(self):
        if self.conn:
            self.conn.close()

if __name__ == "__main__":
    # Test (ต้องรัน docker-compose up -d และให้ Postgres พร้อมใช้งานก่อน)
    try:
        client = VectorClient()
        test_chunks = [
            {"chunk_id": "test_001", "text": "HuggingFace is awesome for NLP and embeddings."},
            {"chunk_id": "test_002", "text": "PostgreSQL with pgvector provides scalable similarity search for RAG systems."}
        ]
        client.ingest_chunks(test_chunks)
        client.build_hnsw_index()
        client.close()
    except Exception as e:
        logger.error(f"Test failed: {e}")
