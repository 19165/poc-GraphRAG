import sys
import argparse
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

import asyncio
from src.graph.graph_store import GraphStore
from src.graph.entity_resolver import EntityResolver


async def main():
    parser = argparse.ArgumentParser(
        description="Run offline Knowledge Graph Entity Resolution and Normalization."
    )
    parser.add_argument(
        "--graph-file",
        type=str,
        default=str(
            PROJECT_ROOT / "notebooks" / "data" / "processed" / "knowledge_graph.json"
        ),
        help="Path to the knowledge_graph.json file (default: processed/knowledge_graph.json).",
    )
    parser.add_argument(
        "--chunks-file",
        type=str,
        default=str(PROJECT_ROOT / "notebooks" / "data" / "processed" / "chunks.jsonl"),
        help="Path to the chunks.jsonl file to annotate (default: processed/chunks.jsonl).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemma4:cloud",
        help="Ollama model name for verification (default: gemma4:cloud).",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="http://localhost:11434",
        help="Ollama API host URL (default: http://localhost:11434).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.82,
        help="Hybrid similarity threshold for blocking (default: 0.82).",
    )
    args = parser.parse_args()

    graph_path = Path(args.graph_file)
    chunks_path = Path(args.chunks_file)

    if not graph_path.exists():
        print(f"Error: Knowledge Graph file not found at {graph_path.resolve()}")
        sys.exit(1)

    print(f"Loading Knowledge Graph from {graph_path.resolve()}...")
    graph_store = GraphStore(persist_path=str(graph_path))

    initial_nodes = graph_store.graph.number_of_nodes()
    initial_edges = graph_store.graph.number_of_edges()
    print(f"Initial Graph Summary: {initial_nodes} nodes, {initial_edges} edges.")

    print("\n--- Running Hybrid Entity Resolution ---")
    resolver = EntityResolver(graph_store.graph)

    merges_done = await resolver.resolve_entities_hybrid(
        model_name=args.model, host=args.host, threshold=args.threshold
    )

    # Save graph if any merges performed
    if merges_done > 0:
        print(f"\nCompleted entity resolution. Merged {merges_done} duplicate nodes.")
        print("\n--- Saving Normalized Knowledge Graph ---")
        graph_store.save()
        final_nodes = graph_store.graph.number_of_nodes()
        final_edges = graph_store.graph.number_of_edges()
        print(
            f"Normalized Graph Saved: {final_nodes} nodes, {final_edges} edges (Reduced {initial_nodes - final_nodes} duplicate nodes)."
        )
    else:
        print("\nNo duplicates found or all already resolved in cache.")

    # Always annotate/update chunks file metadata to align with graph
    if chunks_path.exists():
        print("\n--- Running Vector Chunk Metadata Annotation ---")
        resolver.annotate_chunks_metadata(str(chunks_path))
    else:
        print(
            f"\nWarning: Chunks file not found at {chunks_path.resolve()}. Skipping metadata annotation."
        )


if __name__ == "__main__":
    asyncio.run(main())
