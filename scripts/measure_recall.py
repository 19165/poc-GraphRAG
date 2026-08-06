import logging
from src.vector.pgvector_client import VectorClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def measure_recall():
    """
    [Task 2.4] สคริปต์สำหรับทดสอบความแม่นยำ (Recall@k) ในการค้นหาด้วย Vector
    โดยการจำลอง Query ที่เรารู้คำตอบ (Expected Chunk ID) อยู่แล้ว
    และทดสอบว่า pgvector สามารถดึงข้อมูลที่ตรงกันกลับมาใน k อันดับแรกได้หรือไม่
    """
    try:
        client = VectorClient()
    except Exception as e:
        logger.error(f"Cannot connect to pgvector (Did you run docker-compose up -d pgvector?): {e}")
        return

    # สร้าง Labeled Dataset จำลอง: { "query_text": "expected_chunk_id" }
    # เราจะใช้ test_001 กับ test_002 ที่เรา insert ไปตอนเทส pgvector_client.py 
    labeled_queries = {
        "What database is good for scalable similarity search?": "test_002",
        "Which library is awesome for NLP?": "test_001"
    }

    k = 2  # ค้นหา 2 อันดับแรก
    successful_hits = 0

    logger.info("--- Starting Recall Measurement ---")
    with client.conn.cursor() as cur:
        for query, expected_chunk_id in labeled_queries.items():
            logger.info(f"Query: '{query}' | Expected: {expected_chunk_id}")
            
            # แปลงข้อความ Query เป็น Vector ด้วย BGE-M3
            query_vector = client.get_embeddings([query])[0]
            
            # ค้นหา Top-K ด้วย Cosine Distance (<=>) 
            # (ระยะห่างน้อย = คล้ายกันมาก)
            cur.execute("""
                SELECT chunk_id, embedding <=> %s::vector AS distance
                FROM document_chunks
                ORDER BY distance ASC
                LIMIT %s
            """, (query_vector, k))
            
            results = cur.fetchall()
            retrieved_ids = [row[0] for row in results]
            
            logger.info(f"Retrieved Top-{k} IDs: {retrieved_ids}")
            
            if expected_chunk_id in retrieved_ids:
                logger.info(f"✅ HIT! '{expected_chunk_id}' found in top {k}.")
                successful_hits += 1
            else:
                logger.warning(f"❌ MISS! '{expected_chunk_id}' not found.")

    # คำนวณความแม่นยำรวม (Recall)
    recall_at_k = successful_hits / len(labeled_queries)
    logger.info(f"\n--- Final Result: Recall@{k} = {recall_at_k:.2%} ---")
    
    client.close()

if __name__ == "__main__":
    measure_recall()
