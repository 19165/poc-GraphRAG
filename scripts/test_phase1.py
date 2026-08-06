import logging
import time
from src.extraction.document_processor import DocumentProcessor
from src.extraction.ollama_extractor import OllamaExtractor
from src.graph.neo4j_client import Neo4jClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_pipeline():
    logger.info("--- Step 1: Loading Processed Chunks ---")
    # ใช้ test_cache.json แยกออกมาเพื่อไม่ให้กวน Cache หลักเวลาใช้งานจริง
    doc_processor = DocumentProcessor(data_dir="data/", cache_file="data/test_cache.json")
    
    all_chunks = doc_processor.process_documents()
    
    if not all_chunks:
        logger.warning("No chunks found. Make sure arxiv_ingestion.py has run successfully.")
        return
        
    # ดึงมาเทสแค่ 2 Chunks เพื่อประหยัดเวลาและค่าใช้จ่าย (Proof of Concept)
    test_chunks = all_chunks[:2]
    logger.info(f"Selected {len(test_chunks)} chunks for testing.")

    logger.info("\n--- Step 2: Extracting Graph Data via Ollama ---")
    extractor = OllamaExtractor(model_name="gemma4:cloud")
    
    # Initialize Neo4j Client (ต้องมั่นใจว่า Docker Container รันอยู่)
    try:
        neo4j = Neo4jClient()
    except Exception as e:
        logger.error(f"Failed to connect to Neo4j. Is it running? Error: {e}")
        return
        
    successful_extractions = 0
    
    for chunk in test_chunks:
        logger.info(f"Extracting data from chunk: {chunk.id_}")
        
        start_time = time.time()
        result = extractor.extract_with_retry(chunk.text, max_retries=2)
        end_time = time.time()
        
        if result:
            logger.info(f"Extraction Success in {end_time - start_time:.2f}s!")
            logger.info(f"Entities: {[e.name for e in result.entities]}")
            logger.info(f"Relationships: {[r.relationship_type.value for r in result.relationships]}")
            
            logger.info("\n--- Step 3: Ingesting into Neo4j ---")
            neo4j.ingest_entities_and_relationships(chunk_id=chunk.id_, extraction_result=result.model_dump())
            successful_extractions += 1
        else:
            logger.error("Extraction failed or returned invalid schema after retries.")
            
    neo4j.close()
    logger.info(f"\n--- Pipeline Test Complete: {successful_extractions}/{len(test_chunks)} chunks succeeded ---")

if __name__ == "__main__":
    test_pipeline()
