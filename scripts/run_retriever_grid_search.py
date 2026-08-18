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
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.hybrid_retriever import HybridRetriever, RetrievalHyperparameters
from src.graph.neo4j_manager import Neo4jManager
from src.vector.pgvector_manager import PgVectorManager
from src.vector.embedding_generator import EmbeddingGenerator
from src.config.settings import settings

console = Console()


async def run_hyperparameter_grid_search(dataset_path: Path):
    console.print(Panel(
        "[bold magenta]🔬 Automated Retrieval Hyperparameter Optimization & Grid Search[/bold magenta]\n"
        "[dim]Sweeping ef_search, cosine_threshold, next_chunk expansion, and Cross-Encoder Re-ranking[/dim]",
        border_style="magenta"
    ))

    with open(dataset_path, "r", encoding="utf-8") as f:
        golden_dataset: List[Dict[str, Any]] = json.load(f)

    # 1. Initialize Single Shared Instances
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
    reranker = CrossEncoderReranker(model_name="BAAI/bge-reranker-large")

    hybrid_retriever = HybridRetriever(
        router=router,
        graph_retriever=graph_retriever,
        vector_retriever=vec_retriever,
        pgvector_manager=pgvector,
        reranker=reranker,
    )

    # 2. Define Experiment Configurations Matrix
    experiments: List[Dict[str, Any]] = [
        # Baseline: No Reranker, default ef_search, low threshold
        {
            "name": "Exp-1 [Baseline: No Reranker, ef=40]",
            "params": RetrievalHyperparameters(
                ef_search=40,
                cosine_threshold=0.35,
                expand_next_chunk=False,
                enable_reranker=False,
                top_k_candidates=5,
                final_top_k=5,
            ),
        },
        # Experiment 2: Increased ef_search=100 + Next Chunk Expansion
        {
            "name": "Exp-2 [ef=100 + Next Chunk Exp]",
            "params": RetrievalHyperparameters(
                ef_search=100,
                cosine_threshold=0.40,
                expand_next_chunk=True,
                enable_reranker=False,
                top_k_candidates=10,
                final_top_k=5,
            ),
        },
        # Experiment 3: Strict Cosine Threshold (0.50) + ef=100
        {
            "name": "Exp-3 [Strict Threshold 0.50 + ef=100]",
            "params": RetrievalHyperparameters(
                ef_search=100,
                cosine_threshold=0.50,
                expand_next_chunk=True,
                enable_reranker=False,
                top_k_candidates=10,
                final_top_k=5,
            ),
        },
        # Experiment 4: Cross-Encoder Re-ranker Enabled (bge-reranker-large)
        {
            "name": "Exp-4 [Cross-Encoder Re-ranker + ef=100]",
            "params": RetrievalHyperparameters(
                ef_search=100,
                cosine_threshold=0.40,
                expand_next_chunk=True,
                enable_reranker=True,
                top_k_candidates=12,
                final_top_k=5,
            ),
        },
        # Experiment 5: Production Optimized (ef=150 + High Graph Conf + Re-ranker)
        {
            "name": "Exp-5 [Production Max: ef=150 + Reranker + Conf 0.85]",
            "params": RetrievalHyperparameters(
                ef_search=150,
                cosine_threshold=0.45,
                min_graph_confidence=0.85,
                expand_next_chunk=True,
                enable_reranker=True,
                top_k_candidates=15,
                final_top_k=5,
            ),
        },
    ]

    leaderboard_results = []
    console.print(f"🚀 [cyan]Evaluating {len(experiments)} Experiment Configurations over {len(golden_dataset)} Golden Queries...[/cyan]\n")

    for exp_idx, exp in enumerate(experiments, start=1):
        exp_name = exp["name"]
        cfg: RetrievalHyperparameters = exp["params"]
        console.print(f"▶️ Running [bold yellow]{exp_name}[/bold yellow]...")

        hit_count = 0
        total_evaluable = 0
        reciprocal_ranks = []
        latencies = []
        facts_collected = []

        for tc in golden_dataset:
            if tc.get("expected_intent") == "OUT_OF_SCOPE":
                continue

            query = tc["user_input"]
            expected_chunks = set(tc.get("ground_truth_chunks", []))
            total_evaluable += 1

            start_t = time.perf_counter()
            ctx = await hybrid_retriever.retrieve(query=query, params=cfg)
            elapsed_ms = (time.perf_counter() - start_t) * 1000
            latencies.append(elapsed_ms)
            facts_collected.append(len(ctx.graph_facts))

            # Evaluate Hit and Reciprocal Rank
            retrieved_ids = [c.chunk_id for c in ctx.chunks]
            matched_first_rank = None
            for r_idx, cid in enumerate(retrieved_ids, start=1):
                if cid in expected_chunks:
                    matched_first_rank = r_idx
                    break

            if matched_first_rank is not None:
                hit_count += 1
                reciprocal_ranks.append(1.0 / matched_first_rank)
            else:
                reciprocal_ranks.append(0.0)

        hit_rate = (hit_count / total_evaluable * 100) if total_evaluable > 0 else 0.0
        mrr = (sum(reciprocal_ranks) / len(reciprocal_ranks)) if reciprocal_ranks else 0.0
        avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
        avg_facts = sum(facts_collected) / len(facts_collected) if facts_collected else 0.0

        leaderboard_results.append({
            "name": exp_name,
            "params": cfg.model_dump(),
            "hit_rate": hit_rate,
            "mrr": mrr,
            "avg_latency_ms": avg_lat,
            "avg_facts": avg_facts,
        })

    # 3. Present Leaderboard Matrix Table
    leaderboard_table = Table(
        title="🏆 Retrieval Optimization Leaderboard Matrix",
        border_style="green",
        show_lines=True,
    )
    leaderboard_table.add_column("Rank / Experiment", style="cyan", width=36)
    leaderboard_table.add_column("Hit Rate @ 5", style="bold green", justify="right", width=14)
    leaderboard_table.add_column("MRR", style="bold yellow", justify="right", width=10)
    leaderboard_table.add_column("Avg Facts", style="magenta", justify="right", width=12)
    leaderboard_table.add_column("Avg Latency", style="white", justify="right", width=14)

    # Sort leaderboard by MRR descending, then Hit Rate descending
    leaderboard_results.sort(key=lambda x: (x["mrr"], x["hit_rate"], -x["avg_latency_ms"]), reverse=True)

    for rank_idx, res in enumerate(leaderboard_results, start=1):
        medal = "🥇 " if rank_idx == 1 else ("🥈 " if rank_idx == 2 else ("🥉 " if rank_idx == 3 else f"{rank_idx}. "))
        leaderboard_table.add_row(
            f"{medal}[bold]{res['name']}[/bold]",
            f"{res['hit_rate']:.1f}%",
            f"{res['mrr']:.4f}",
            f"{res['avg_facts']:.1f}",
            f"{res['avg_latency_ms']:.1f} ms",
        )

    console.print(leaderboard_table)

    # 4. Save Winning Configuration
    best_config = leaderboard_results[0]
    out_config_path = Path("src/config/optimized_retrieval_config.json")
    with open(out_config_path, "w", encoding="utf-8") as f:
        json.dump(best_config, f, indent=2, ensure_ascii=False)

    console.print(Panel(
        f"[bold green]🎉 Best Pareto Optimal Configuration Saved to:[/bold green] [cyan]{out_config_path}[/cyan]\n"
        f"• Winning Model: [bold yellow]{best_config['name']}[/bold yellow]\n"
        f"• Hit Rate @ 5: [bold green]{best_config['hit_rate']:.1f}%[/bold green] | MRR: [bold yellow]{best_config['mrr']:.4f}[/bold yellow] | Avg Latency: {best_config['avg_latency_ms']:.1f} ms",
        border_style="green",
    ))

    await neo4j.close()
    await pgvector.close()


if __name__ == "__main__":
    asyncio.run(run_hyperparameter_grid_search(Path("data/golden_retrieval_dataset.json")))
