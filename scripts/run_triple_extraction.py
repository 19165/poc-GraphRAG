import os

# Force offline mode for Hugging Face before any other packages are imported
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import sys
import argparse
import json
import asyncio
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

# Avoid UnicodeEncodeError on Windows terminals
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from src.graph.graph_store import GraphStore
from src.graph.entity_resolver import EntityResolver
from src.extraction.triple_extractor import TripleExtractor
from src.extraction.parser import parse_markdown_to_sections

EXCLUDED_SECTIONS = {
    "Contents",
    "Cards",
    "Character Gallery",
    "Game Discography",
    "Song Discography",
}


async def extract_worker(
    extractor: TripleExtractor,
    content: str,
    source_ref: str,
    semaphore: asyncio.Semaphore,
):
    """Worker task that respects the concurrency limit semaphore."""
    async with semaphore:
        print(f"[Processing] Running LLM extraction on: {source_ref}...")
        results = await extractor.extract_triples(content)
        return source_ref, results


async def run_chunk_level_extraction(
    extractor: TripleExtractor,
    graph_store: GraphStore,
    chunks_file: Path,
    limit: int,
    semaphore: asyncio.Semaphore,
):
    if not chunks_file.exists():
        print(
            f"Error: {chunks_file} does not exist. Please run ingestion first using scripts/run_ingestion.py"
        )
        sys.exit(1)

    chunks = []
    with open(chunks_file, "r", encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))

    print(f"Loaded {len(chunks)} chunks.")
    process_limit = min(limit, len(chunks))

    tasks = []
    for i in range(process_limit):
        chunk = chunks[i]
        content = chunk["content"]
        source_file = chunk["metadata"].get("source_file", "unknown")
        chunk_idx = chunk["metadata"].get("chunk_index", i)
        source_ref = f"{source_file}#chunk_{chunk_idx}"

        # Spawn concurrent tasks
        task = extract_worker(extractor, content, source_ref, semaphore)
        tasks.append(task)

    print(
        f"Dispatched {len(tasks)} parallel chunk-level extraction requests to Ollama..."
    )
    all_results = await asyncio.gather(*tasks)

    # Commit sequentially to the synchronous GraphStore
    print("\nSaving extracted triples to GraphStore...")
    for source_ref, results in all_results:
        relations_added = extractor.add_to_graph_store(
            results, graph_store, source_reference=source_ref
        )
        print(
            f"  - [{source_ref}] -> Extracted: {len(results.get('nodes', []))} nodes, {len(results.get('relations', []))} relations. Added: {relations_added}"
        )


async def run_section_level_extraction(
    extractor: TripleExtractor,
    graph_store: GraphStore,
    raw_dir: Path,
    limit: int,
    semaphore: asyncio.Semaphore,
):
    markdown_files = sorted(list(raw_dir.glob("*.md")))
    if not markdown_files:
        print(
            f"Error: No raw extracted markdown files found in {raw_dir}. Please run ingestion first."
        )
        sys.exit(1)

    process_limit = min(limit, len(markdown_files))
    tasks = []

    for i in range(process_limit):
        file_path = markdown_files[i]
        frontmatter, sections = parse_markdown_to_sections(
            file_path, excluded_sections=EXCLUDED_SECTIONS
        )

        for sec_idx, sec in enumerate(sections):
            header_path = sec["header_path"]
            text_body = sec["text"]

            header_str = " -> ".join(header_path.values())
            source_ref = f"{file_path.name}#{header_str}"

            task = extract_worker(extractor, text_body, source_ref, semaphore)
            tasks.append(task)

    print(
        f"Dispatched {len(tasks)} parallel section-level extraction requests to Ollama..."
    )
    all_results = await asyncio.gather(*tasks)

    # Commit sequentially to the synchronous GraphStore
    print("\nSaving extracted triples to GraphStore...")
    for source_ref, results in all_results:
        relations_added = extractor.add_to_graph_store(
            results, graph_store, source_reference=source_ref
        )
        print(
            f"  - [{source_ref}] -> Extracted: {len(results.get('nodes', []))} nodes, {len(results.get('relations', []))} relations. Added: {relations_added}"
        )


async def main():
    parser = argparse.ArgumentParser(
        description="Run parallel LLM-based Knowledge Graph extraction."
    )
    parser.add_argument(
        "--level",
        choices=["chunk", "section"],
        default="chunk",
        help="Run extraction on chunk-level (smaller split texts) or section-level (logical markdown headers).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Limit the number of chunks/files processed to conserve resources during testing (default: 5).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=5,
        help="Maximum concurrent parallel requests to Ollama (default: 5).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemma4:cloud",
        help="Ollama model name (default: gemma4:cloud).",
    )
    args = parser.parse_args()

    # Paths
    processed_dir = PROJECT_ROOT / "notebooks" / "data" / "processed"
    raw_data_dir = PROJECT_ROOT / "notebooks" / "data" / "raw_extracted"
    chunks_file = processed_dir / "chunks.jsonl"
    graph_file = processed_dir / "knowledge_graph.json"

    # Initialize components
    extractor = TripleExtractor(model_name=args.model)
    graph_store = GraphStore(persist_path=str(graph_file))
    semaphore = asyncio.Semaphore(args.concurrency)

    print("Checking Ollama server connectivity...")
    # Synchronously check using raw client for quick check
    import ollama as sync_ollama

    try:
        sync_ollama.Client(host=extractor.host).list()
        print("Ollama server connected successfully!")
    except Exception as e:
        print(
            f"Error: Could not connect to Ollama server at {extractor.host}. Ensure Ollama is running."
        )
        print("Details:", e)
        sys.exit(1)

    print(
        f"\n--- Async KG Extraction Initiated ({args.level.upper()} level, max parallel: {args.concurrency}) ---"
    )
    if args.level == "chunk":
        await run_chunk_level_extraction(
            extractor, graph_store, chunks_file, args.limit, semaphore
        )
    else:
        await run_section_level_extraction(
            extractor, graph_store, raw_data_dir, args.limit, semaphore
        )

    # Run Entity Resolution / Normalization
    print("\n--- Running Entity Resolution / Normalization ---")
    resolver = EntityResolver(graph_store.graph)
    merges_done = await resolver.resolve_entities_hybrid(model_name=args.model)
    print(f"Completed entity resolution. Merged {merges_done} duplicate nodes.")

    if merges_done > 0:
        resolver.annotate_chunks_metadata(str(chunks_file))

    # Save results
    print("\n--- Saving Knowledge Graph ---")
    graph_store.save()
    print(
        f"Saved {graph_store.graph.number_of_nodes()} nodes and {graph_store.graph.number_of_edges()} edges to {graph_file.resolve()}"
    )

    # Print summary of extracted graph
    print("\n=== Graph Summary ===")
    print(f"Total Nodes: {graph_store.graph.number_of_nodes()}")
    print(f"Total Relations: {graph_store.graph.number_of_edges()}")

    print("\nSample Nodes:")
    for node, attrs in list(graph_store.graph.nodes(data=True))[:10]:
        print(f"  - {node}: type={attrs.get('type')}")

    print("\nSample Relations:")
    for u, v, key, data in list(graph_store.graph.edges(keys=True, data=True))[:10]:
        print(f"  - [{u}] --({key})--> [{v}]")


if __name__ == "__main__":
    asyncio.run(main())
