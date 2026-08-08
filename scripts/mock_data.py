import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.vector.pgvector_client import VectorClient
from src.graph.neo4j_client import Neo4jClient
import logging

logging.basicConfig(level=logging.INFO)

def populate_mock_data():
    v_client = VectorClient()
    n_client = Neo4jClient()
    
    mock_chunk_id = "mock_chunk_001"
    mock_text = "An AI agent is a software program that can interact with its environment, collect data, and use it to perform self-directed tasks to meet predetermined goals. Examples include autonomous trading bots and LLM-based virtual assistants."
    
    # 1. Ingest to Vector DB
    v_client.ingest_chunks([{"chunk_id": mock_chunk_id, "text": mock_text}])
    v_client.build_hnsw_index()
    
    # 2. Ingest to Graph DB
    n_client.ingest_chunk_hierarchy(chunk_id=mock_chunk_id, text=mock_text, level="leaf", parent_ids=[])
    
    mock_extraction = {
        "entities": [
            {"name": "AI agent", "type": "CONCEPT", "description": "A software program that can interact with its environment to perform tasks."},
            {"name": "LLM-based virtual assistants", "type": "SYSTEM", "description": "An example of an AI agent."}
        ],
        "relationships": [
            {"source_entity": "LLM-based virtual assistants", "target_entity": "AI agent", "relationship_type": "IS_A", "description": "LLM virtual assistants are a type of AI agent."}
        ]
    }
    
    n_client.ingest_entities_and_relationships(chunk_id=mock_chunk_id, extraction_result=mock_extraction)
    
    v_client.close()
    n_client.close()
    print("Mock data populated successfully.")

if __name__ == "__main__":
    populate_mock_data()
