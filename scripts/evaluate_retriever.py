import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import time
import asyncio
from typing import List, Dict, Any
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from src.routing.intent_router import IntentRouter
from src.retrieval.graph_retriever import GraphRetriever
from src.retrieval.vector_retriever import VectorRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.graph.neo4j_manager import Neo4jManager
from src.vector.pgvector_manager import PgVectorManager
from src.vector.embedding_generator import EmbeddingGenerator
from src.config.settings import settings

console = Console()


async def run_evaluation(dataset_path: Path):
    console.print(Panel(
        "[bold magenta]📊 Hybrid GraphRAG Retriever Evaluation Benchmark[/bold magenta]\n"
        "[dim]Benchmarking Intent Routing, Graph Subgraph Traversal, and pgvector (BGE-M3 1024-dim)[/dim]",
        border_style="magenta"
    ))

    if not dataset_path.exists():
        console.print(f"[red]❌ Golden dataset not found at: {dataset_path}[/red]")
        return

    with open(dataset_path, "r", encoding="utf-8") as f:
        test_cases: List[Dict[str, Any]] = json.load(f)

    # Initialize components
    router = IntentRouter(
        model_name=settings.OLLAMA_MODEL,
        ollama_host=settings.OLLAMA_HOST,
    )
    neo4j = Neo4jManager(
        uri=settings.NEO4J_URI,
        user=settings.NEO4J_USER,
        password=settings.NEO4J_PASSWORD,
    )
    pgvector = PgVectorManager(
        host=settings.POSTGRES_HOST,
        port=settings.POSTGRES_PORT,
        database=settings.POSTGRES_DB,
        user=settings.POSTGRES_USER,
        password=settings.POSTGRES_PASSWORD,
    )
    embedder = EmbeddingGenerator(model_name=settings.EMBEDDING_MODEL)
    graph_retriever = GraphRetriever(neo4j)
    vec_retriever = VectorRetriever(pgvector, embedder)

    hybrid_retriever = HybridRetriever(
        router=router,
        graph_retriever=graph_retriever,
        vector_retriever=vec_retriever,
        pgvector_manager=pgvector,
    )

    results_table = Table(title="Golden Test Case Evaluation Breakdown", border_style="cyan", show_lines=True)
    results_table.add_column("ID / Category", style="cyan", width=16)
    results_table.add_column("Query", style="white", width=36)
    results_table.add_column("Intent (Pred / Exp)", style="yellow", width=18)
    results_table.add_column("Chunk Hit @ 5", style="green", width=14)
    results_table.add_column("Graph Facts", style="magenta", width=12)
    results_table.add_column("Latency", style="cyan", justify="right", width=10)

    total_cases = len(test_cases)
    intent_correct = 0
    chunk_hits = 0
    total_evaluable_chunks = 0
    total_latencies = []
    ragas_samples = []

    for tc in test_cases:
        qid = tc["id"]
        category = tc.get("category", "General")
        query = tc["user_input"]
        expected_intent = tc["expected_intent"]
        expected_chunks = set(tc.get("ground_truth_chunks", []))

        start_t = time.perf_counter()
        ctx = await hybrid_retriever.retrieve(query=query, top_k=5)
        elapsed_ms = (time.perf_counter() - start_t) * 1000
        total_latencies.append(elapsed_ms)

        pred_intent = ctx.routing.intent.value
        # Intent Match Evaluation
        is_intent_match = (pred_intent == expected_intent) or (pred_intent == "HYBRID" and expected_intent in ["GRAPH", "VECTOR"])
        if is_intent_match:
            intent_correct += 1

        # Chunk Hit Evaluation
        retrieved_chunk_ids = {c.chunk_id for c in ctx.chunks}
        matched_chunks = expected_chunks.intersection(retrieved_chunk_ids)

        if expected_chunks:
            total_evaluable_chunks += 1
            has_hit = len(matched_chunks) > 0
            if has_hit:
                chunk_hits += 1
            chunk_status = f"[bold green]HIT ({len(matched_chunks)}/{len(expected_chunks)})[/bold green]" if has_hit else "[bold red]MISS[/bold red]"
        else:
            chunk_status = "[dim]N/A (OOS)[/dim]"

        facts_count = f"{len(ctx.graph_facts)} facts"

        intent_display = f"{pred_intent}\n([dim]exp: {expected_intent}[/dim])"
        if not is_intent_match:
            intent_display = f"[red]{pred_intent}[/red]\n([dim]exp: {expected_intent}[/dim])"

        results_table.add_row(
            f"[bold]{qid}[/bold]\n[dim]{category}[/dim]",
            query,
            intent_display,
            chunk_status,
            facts_count,
            f"{elapsed_ms:.1f} ms",
        )

        # Prepare Ragas Sample
        retrieved_texts = [f"[Chunk {c.chunk_id}]: {c.content}" for c in ctx.chunks]
        if ctx.graph_facts:
            facts_text = "Graph Relationships:\n" + "\n".join([f"- ({f.source_entity}) -[{f.relation_type}]-> ({f.target_entity})" for f in ctx.graph_facts])
            retrieved_texts.append(facts_text)

        ragas_samples.append({
            "user_input": query,
            "retrieved_contexts": retrieved_texts,
            "reference": tc.get("reference", ""),
            "reference_contexts": tc.get("reference_contexts", []),
        })

    console.print(results_table)

    # Summary Benchmark Card
    intent_acc = (intent_correct / total_cases) * 100
    chunk_hit_rate = (chunk_hits / total_evaluable_chunks * 100) if total_evaluable_chunks > 0 else 100.0
    avg_latency = sum(total_latencies) / len(total_latencies)

    summary_table = Table(title="🏆 Overall Retriever Performance Benchmark", border_style="green")
    summary_table.add_column("Benchmark Metric", style="white")
    summary_table.add_column("Score / Result", style="bold green", justify="right")
    summary_table.add_row("Total Test Cases", str(total_cases))
    summary_table.add_row("Intent Routing Accuracy", f"{intent_acc:.1f}%")
    summary_table.add_row("Provenance Chunk Hit Rate @ 5", f"{chunk_hit_rate:.1f}%")
    summary_table.add_row("Average Retrieval Latency", f"{avg_latency:.1f} ms")
    console.print(summary_table)

    # Save Ragas Evaluation Dataset
    eval_export_path = Path("data/ragas_evaluation_samples.json")
    with open(eval_export_path, "w", encoding="utf-8") as f:
        json.dump(ragas_samples, f, ensure_ascii=False, indent=2)
    console.print(f"💾 [cyan]Saved {len(ragas_samples)} Ragas evaluation samples to: {eval_export_path}[/cyan]")

    await neo4j.close()
    await pgvector.close()


if __name__ == "__main__":
    asyncio.run(run_evaluation(Path("data/golden_retrieval_dataset.json")))
