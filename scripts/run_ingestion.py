import logging
import time
from typing import List, Dict, Any

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from src.extraction import fetch_arxiv_papers, DocumentProcessor, OllamaExtractor
from src.graph import Neo4jClient
from src.vector import VectorClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
console = Console()


def run_ingestion_pipeline():
    """
    สคริปต์หลักสำหรับการทำ Data Ingestion เต็มรูปแบบ (Phase 1 & 2)
    รับเอกสาร -> Chunking -> สกัด Graph -> Ingest Graph -> Ingest Vector -> สร้าง HNSW Index
    """
    console.print(
        "[bold blue]Starting Full Ingestion Pipeline (Graph + Vector)[/bold blue]"
    )

    # 1. Download Papers
    console.print("\n[bold cyan]--- Step 1: Downloading ArXiv Papers ---[/bold cyan]")
    fetch_arxiv_papers(query='all:"LLM Agent" OR all:"AI Agent"', max_results=10)

    # 2. Chunking Documents
    console.print(
        "\n[bold cyan]--- Step 2: Processing and Chunking Documents ---[/bold cyan]"
    )
    doc_processor = DocumentProcessor()
    chunks = doc_processor.process_documents()

    if not chunks:
        console.print(
            "[yellow]No new chunks to process. Everything is up to date in cache.[/yellow]"
        )
        return

    console.print(f"[green]Successfully processed {len(chunks)} chunks.[/green]")

    # 3. Setup Clients
    extractor = OllamaExtractor()
    neo4j = Neo4jClient()
    vector_client = VectorClient()

    vector_batch = []

    console.print(
        "\n[bold cyan]--- Step 3: LLM Extraction & Graph Ingestion ---[/bold cyan]"
    )
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        transient=False,
    ) as progress:
        task = progress.add_task(
            "[yellow]Extracting entities and relationships...", total=len(chunks)
        )

        for chunk in chunks:
            progress.update(task, description=f"[yellow]Extracting from {chunk.id_}...")

            # เตรียมข้อมูลสำหรับ Vector DB
            vector_batch.append({"chunk_id": chunk.id_, "text": chunk.text})

            # สกัด Graph Data
            result = extractor.extract_with_retry(chunk.text, max_retries=2)
            if result:
                neo4j.ingest_entities_and_relationships(
                    chunk_id=chunk.id_, extraction_result=result.model_dump()
                )
            else:
                logger.warning(f"Failed to extract entities for chunk: {chunk.id_}")

            progress.advance(task)

    # 4. Vector DB Ingestion
    console.print("\n[bold cyan]--- Step 4: Vector Database Ingestion ---[/bold cyan]")
    with console.status(
        "[bold yellow]Ingesting chunks into pgvector and generating embeddings...[/bold yellow]"
    ):
        vector_client.ingest_chunks(vector_batch)

    # 5. Build HNSW Index
    console.print("\n[bold cyan]--- Step 5: Building HNSW Index ---[/bold cyan]")
    with console.status(
        "[bold yellow]Building HNSW Index for fast vector retrieval...[/bold yellow]"
    ):
        vector_client.build_hnsw_index()

    neo4j.close()
    vector_client.close()

    console.print(
        "\n[bold green]Ingestion Pipeline Completed Successfully! \U0001f389[/bold green]"
    )


if __name__ == "__main__":
    run_ingestion_pipeline()
