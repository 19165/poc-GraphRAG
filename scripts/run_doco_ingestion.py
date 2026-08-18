import sys
import asyncio
import argparse
from pathlib import Path
from typing import List, Dict

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn, TimeElapsedColumn, TimeRemainingColumn

from src.config.settings import settings
from src.config.logger import console, logger
from src.config.cache_manager import CacheManager
from src.extraction.llama_parser import LlamaParseDocumentParser
from src.extraction.triple_extractor import TripleExtractor
from src.extraction.schema import ExtractionBatchResult
from src.graph.entity_resolver import EntityResolver
from src.graph.neo4j_manager import Neo4jManager
from src.vector.pgvector_manager import PgVectorManager
from src.vector.embedding_generator import EmbeddingGenerator


async def run_pipeline(
    pdf_path: Path,
    doc_id: str,
    title: str = "",
    skip_extraction: bool = False,
    clear_cache: bool = False,
):
    doc_title = title or pdf_path.stem

    console.print(
        Panel.fit(
            f"[bold magenta]🌸 Knowledge Graph RAG for Enterprise Data[/bold magenta]\n"
            f"[bold cyan]Pipeline:[/bold cyan] DoCo Parsing ➔ Entity Extraction ➔ Resolution ➔ Neo4j & pgvector\n"
            f"[bold yellow]Corpus:[/bold yellow] {pdf_path.name} | [bold yellow]Doc ID:[/bold yellow] {doc_id}",
            border_style="magenta",
            title="🚀 GraphRAG Ingestion Pipeline",
        )
    )

    cache = CacheManager()

    # -------------------------------------------------------------
    # [Step 1/5] PDF Parsing into DoCo Hierarchy
    # -------------------------------------------------------------
    logger.info("[bold cyan][Step 1/5] 📖 Parsing PDF into DoCo Structural Hierarchy...[/bold cyan]")
    doc = None
    if not clear_cache:
        doc = cache.load_parsed_document(doc_id)

    if doc is None:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(f"Parsing [yellow]{pdf_path.name}[/yellow] via LlamaParse / Layout Engine...", total=None)
            parser = LlamaParseDocumentParser(api_key=settings.LLAMA_CLOUD_API_KEY)
            doc = parser.parse_pdf(pdf_path, doc_id=doc_id, title=doc_title)
            progress.update(task, completed=True)

        cache.save_parsed_document(doc)
    else:
        logger.info(f"⚡ [green]Reusing cached DoCo document tree for[/green] [bold]{doc_id}[/bold]")

    all_chunks = doc.get_all_chunks()
    logger.info(
        f"✅ [bold green]DoCo Tree Ready:[/bold green] {len(doc.chapters)} chapters, "
        f"{sum(len(c.sections) for c in doc.chapters)} sections, and {len(all_chunks)} chunks."
    )

    raw_entities = []
    raw_relations = []

    # -------------------------------------------------------------
    # [Step 2/5] Domain Knowledge Extraction (with Incremental Cache)
    # -------------------------------------------------------------
    if not skip_extraction and all_chunks:
        logger.info(
            f"[bold cyan][Step 2/5] 🤖 Extracting Domain Knowledge from {len(all_chunks)} chunks via LLM "
            f"([yellow]{settings.OLLAMA_MODEL}[/yellow]) [Concurrency: {settings.RATE_LIMIT_CONCURRENCY}, Delay: {settings.BATCH_DELAY_SECONDS}s]...[/bold cyan]"
        )

        extraction_cache = {} if clear_cache else cache.load_extraction_cache(doc_id)
        chunks_to_extract = [c for c in all_chunks if c.id not in extraction_cache]

        if extraction_cache:
            logger.info(f"⚡ [green]Found {len(extraction_cache)} chunks already extracted in cache.[/green]")

        if chunks_to_extract:
            logger.info(f"🚀 [cyan]Extracting {len(chunks_to_extract)} new chunks from LLM...[/cyan]")
            extractor = TripleExtractor(
                model_name=settings.OLLAMA_MODEL,
                ollama_host=settings.OLLAMA_HOST,
                ontology_path=settings.ONTOLOGY_PATH,
                rate_limit_concurrency=settings.RATE_LIMIT_CONCURRENCY,
                batch_delay_seconds=settings.BATCH_DELAY_SECONDS,
            )

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(complete_style="magenta", finished_style="green"),
                TaskProgressColumn(),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
                console=console,
            ) as progress:
                extract_task = progress.add_task("🤖 Extracting Triples...", total=len(chunks_to_extract))

                def on_chunk_done(chunk, result: ExtractionBatchResult):
                    cache.save_single_extraction(doc_id, chunk.id, result, extraction_cache)
                    progress.advance(extract_task, 1)

                await extractor.extract_batch(
                    chunks_to_extract,
                    on_chunk_completed=on_chunk_done,
                )

        # Aggregate all cached & newly extracted entities
        for chunk in all_chunks:
            if chunk.id in extraction_cache:
                batch_res = extraction_cache[chunk.id]
                raw_entities.extend(batch_res.entities)
                raw_relations.extend(batch_res.relations)

        logger.info(
            f"✅ [bold green]Extraction Complete:[/bold green] {len(raw_entities)} raw entities, "
            f"{len(raw_relations)} relationships across all {len(all_chunks)} chunks."
        )

    # -------------------------------------------------------------
    # [Step 3/5] Entity Resolution & Canonical Mapping
    # -------------------------------------------------------------
    resolved_entities = []
    resolved_relations = []
    if raw_entities:
        logger.info("[bold cyan][Step 3/5] 🔄 Performing Batch Entity Resolution & Canonical Mapping...[/bold cyan]")
        canonical_data = None if clear_cache else cache.load_canonical_cache(doc_id)

        resolver = EntityResolver(
            model_name=settings.OLLAMA_MODEL,
            ollama_host=settings.OLLAMA_HOST,
            rate_limit_concurrency=settings.RATE_LIMIT_CONCURRENCY,
            batch_delay_seconds=settings.BATCH_DELAY_SECONDS,
        )

        if canonical_data is None:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                TimeElapsedColumn(),
                console=console,
            ) as progress:
                resolve_task = progress.add_task("🔄 Resolving Entity Synonyms & Aliases...", total=None)
                canonical_map, alias_registry = await resolver.build_canonical_mapping(raw_entities)
                progress.update(resolve_task, completed=True)

            cache.save_canonical_cache(doc_id, canonical_map, alias_registry)
        else:
            canonical_map, alias_registry = canonical_data
            logger.info("⚡ [green]Reusing cached canonical mapping table.[/green]")

        resolved_entities, resolved_relations = resolver.resolve_batch(
            raw_entities, raw_relations, canonical_map, alias_registry
        )
        logger.info(
            f"✅ [bold green]Canonicalized Graph:[/bold green] {len(resolved_entities)} unique entities, "
            f"{len(resolved_relations)} relations."
        )

    # -------------------------------------------------------------
    # [Step 4/5] Neo4j Ingestion
    # -------------------------------------------------------------
    logger.info("[bold cyan][Step 4/5] 🌐 Ingesting DoCo Hierarchy & Knowledge Graph into Neo4j...[/bold cyan]")
    neo4j = Neo4jManager(
        uri=settings.NEO4J_URI,
        user=settings.NEO4J_USER,
        password=settings.NEO4J_PASSWORD,
    )
    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            db_task = progress.add_task("🌐 Merging nodes and edges into Neo4j...", total=None)
            await neo4j.init_schema_constraints()
            await neo4j.ingest_doco_document(doc)
            if resolved_entities:
                await neo4j.ingest_resolved_knowledge(resolved_entities, resolved_relations)
            progress.update(db_task, completed=True)

        logger.info("✅ [bold green]Neo4j Graph Ingestion completed successfully![/bold green]")
    except Exception as e:
        logger.error(f"❌ [red]Neo4j Ingestion error (ensure docker compose up -d is running):[/red] {e}")
    finally:
        await neo4j.close()

    # -------------------------------------------------------------
    # [Step 5/5] Embeddings & pgvector Ingestion
    # -------------------------------------------------------------
    logger.info(f"[bold cyan][Step 5/5] 📐 Generating {settings.EMBEDDING_MODEL} Embeddings & Ingesting into pgvector...[/bold cyan]")
    pgvector = PgVectorManager(
        host=settings.POSTGRES_HOST,
        port=settings.POSTGRES_PORT,
        database=settings.POSTGRES_DB,
        user=settings.POSTGRES_USER,
        password=settings.POSTGRES_PASSWORD,
    )
    embedder = EmbeddingGenerator(
        model_name=settings.EMBEDDING_MODEL,
        ollama_host=settings.OLLAMA_HOST,
        rate_limit_concurrency=settings.RATE_LIMIT_CONCURRENCY,
        batch_delay_seconds=0.1,
    )

    try:
        await pgvector.init_db(vector_dim=1024)

        embeddings_cache = {} if clear_cache else cache.load_embeddings_cache(doc_id)
        missing_chunks = [c for c in all_chunks if c.id not in embeddings_cache]

        if missing_chunks:
            logger.info(f"🚀 [cyan]Generating embeddings for {len(missing_chunks)} chunks...[/cyan]")
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(complete_style="cyan", finished_style="green"),
                TaskProgressColumn(),
                TimeElapsedColumn(),
                console=console,
            ) as progress:
                emb_task = progress.add_task("📐 Embedding Vectors...", total=len(missing_chunks))
                texts = [c.content for c in missing_chunks]
                new_embeddings = await embedder.generate_embeddings_batch(texts)
                for c, emb in zip(missing_chunks, new_embeddings):
                    embeddings_cache[c.id] = emb
                    progress.advance(emb_task, 1)

            cache.save_embeddings_cache(doc_id, embeddings_cache)

        # Assemble full list of embeddings aligned with all_chunks
        full_embeddings = [embeddings_cache[c.id] for c in all_chunks]
        await pgvector.insert_chunks(all_chunks, full_embeddings)
        logger.info(f"✅ [bold green]Ingested {len(all_chunks)} vector embeddings into pgvector![/bold green]")
    except Exception as e:
        logger.error(f"❌ [red]pgvector Ingestion error (ensure PostgreSQL container is running):[/red] {e}")
    finally:
        await pgvector.close()

    # -------------------------------------------------------------
    # Summary Table
    # -------------------------------------------------------------
    table = Table(title="🎉 Ingestion Pipeline Execution Summary", border_style="green")
    table.add_column("Component", style="cyan", justify="left")
    table.add_column("Metric / Count", style="bold yellow", justify="right")
    table.add_column("Storage Target", style="magenta", justify="left")

    table.add_row("Document Chapters", str(len(doc.chapters)), "Neo4j (:Chapter)")
    table.add_row("Document Sections", str(sum(len(c.sections) for c in doc.chapters)), "Neo4j (:Section)")
    table.add_row("Text Chunks", str(len(all_chunks)), "Neo4j (:Chunk) & pgvector")
    table.add_row("Unique Entities", str(len(resolved_entities)), "Neo4j (:Entity)")
    table.add_row("Knowledge Relations", str(len(resolved_relations)), "Neo4j (Domain Edges)")
    table.add_row("Dense Vectors (1024-dim)", str(len(all_chunks)), "PostgreSQL (pgvector)")

    console.print()
    console.print(table)
    console.print(Panel("[bold green]✨ All phases completed with granular disk caching enabled![/bold green]", border_style="green"))


def main():
    parser = argparse.ArgumentParser(description="Run DoCo & Knowledge Graph Ingestion Pipeline with Caching & Rich Logging")
    parser.add_argument("--pdf-path", type=str, default="data/Chapter 6.pdf", help="Path to PDF textbook")
    parser.add_argument("--doc-id", type=str, default="chapter_6", help="Unique document identifier")
    parser.add_argument("--title", type=str, default="Chapter 6", help="Document Title")
    parser.add_argument("--skip-extraction", action="store_true", help="Skip LLM triple extraction (parse & vector only)")
    parser.add_argument("--clear-cache", action="store_true", help="Force re-run and ignore existing disk cache")

    args = parser.parse_args()
    pdf_file = Path(args.pdf_path)
    if not pdf_file.exists():
        console.print(f"[bold red]Error: PDF file does not exist at:[/bold red] {pdf_file}")
        sys.exit(1)

    asyncio.run(
        run_pipeline(
            pdf_path=pdf_file,
            doc_id=args.doc_id,
            title=args.title,
            skip_extraction=args.skip_extraction,
            clear_cache=args.clear_cache,
        )
    )


if __name__ == "__main__":
    main()
