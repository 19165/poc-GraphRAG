import logging
import sys
import os
# เพิ่ม Project Root เข้าไปใน PYTHONPATH ให้หา src เจอ
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import List, Dict, Any

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from llama_index.core.schema import NodeRelationship

from src.extraction import fetch_arxiv_papers, DocumentProcessor, OllamaExtractor
from src.graph import Neo4jClient
from src.vector import VectorClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
console = Console()


def run_ingestion_pipeline():
    console.print("[bold blue]Starting Full Ingestion Pipeline (Hierarchical Chunking)[/bold blue]")
    
    # 1. Download Papers
    console.print("\n[bold cyan]--- Step 1: Downloading ArXiv Papers ---[/bold cyan]")
    fetch_arxiv_papers(query='all:"LLM Agent" OR all:"AI Agent"', max_results=3)
    
    # 2. Chunking Documents
    console.print("\n[bold cyan]--- Step 2: Processing and Chunking Documents ---[/bold cyan]")
    doc_processor = DocumentProcessor()
    nodes = doc_processor.process_documents()
    
    if not nodes:
        console.print("[yellow]No new documents to process. Everything is up to date in cache.[/yellow]")
        return
        
    console.print(f"[green]Successfully processed {len(nodes)} hierarchical nodes.[/green]")

    # 3. Setup Clients
    extractor = OllamaExtractor()
    neo4j = Neo4jClient()
    vector_client = VectorClient()
    
    vector_batch = []
    
    console.print("\n[bold cyan]--- Step 3: Graph Storage & Entity Extraction ---[/bold cyan]")
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        transient=False,
    ) as progress:
        task = progress.add_task("[yellow]Processing nodes...", total=len(nodes))
        
        for node in nodes:
            level = node.metadata.get("level", "unknown")
            file_hash = node.metadata.get("file_hash", "")
            progress.update(task, description=f"[yellow]Processing {level} node: {node.id_}...")
            
            # --- 3.1 Store Hierarchy in Graph ---
            parent_ids = []
            if NodeRelationship.PARENT in node.relationships:
                parent_info = node.relationships[NodeRelationship.PARENT]
                # Reconstruct the prefixed parent ID
                parent_id = f"{file_hash}_{parent_info.node_id}"
                parent_ids.append(parent_id)
                
            neo4j.ingest_chunk_hierarchy(chunk_id=node.id_, text=node.text, level=level, parent_ids=parent_ids)
            
            # --- 3.2 Vector Ingestion (Leaf only) ---
            if level == "leaf":
                vector_batch.append({
                    "chunk_id": node.id_,
                    "text": node.text
                })
                
            # --- 3.3 Entity Extraction (Middle only) ---
            if level == "middle":
                result = extractor.extract_with_retry(node.text, max_retries=2)
                if result:
                    neo4j.ingest_entities_and_relationships(chunk_id=node.id_, extraction_result=result.model_dump())
                else:
                    logger.warning(f"Failed to extract entities for middle chunk: {node.id_}")
                
            progress.advance(task)
            
    # 4. Vector DB Ingestion
    console.print("\n[bold cyan]--- Step 4: Vector Database Ingestion ---[/bold cyan]")
    with console.status(f"[bold yellow]Ingesting {len(vector_batch)} leaf chunks into pgvector...[/bold yellow]"):
        vector_client.ingest_chunks(vector_batch)
        
    # 5. Build HNSW Index
    console.print("\n[bold cyan]--- Step 5: Building HNSW Index ---[/bold cyan]")
    with console.status("[bold yellow]Building HNSW Index for fast vector retrieval...[/bold yellow]"):
        vector_client.build_hnsw_index()
        
    neo4j.close()
    vector_client.close()
    
    console.print("\n[bold green]Ingestion Pipeline Completed Successfully! \U0001f389[/bold green]")


if __name__ == "__main__":
    run_ingestion_pipeline()
