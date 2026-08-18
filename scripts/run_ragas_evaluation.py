import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# LangChain 0.4+ / Ragas 0.4.3 Compatibility Shim
try:
    import langchain_google_vertexai
    sys.modules["langchain_community.chat_models.vertexai"] = langchain_google_vertexai
except Exception:
    pass

import json
import time
import asyncio
from typing import List, Dict, Any
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from datasets import Dataset

from ragas import evaluate
from ragas.metrics import context_precision, context_recall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings

from src.routing.intent_router import IntentRouter
from src.retrieval.graph_retriever import GraphRetriever
from src.retrieval.vector_retriever import VectorRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.graph.neo4j_manager import Neo4jManager
from src.vector.pgvector_manager import PgVectorManager
from src.vector.embedding_generator import EmbeddingGenerator
from src.config.settings import settings

console = Console()


async def run_ragas_evaluation(dataset_path: Path):
    console.print(Panel(
        "[bold magenta]🚀 Ragas & Golden Dataset Hybrid Retrieval Evaluation[/bold magenta]\n"
        "[dim]Evaluating Context Precision & Context Recall on Knowledge Graph + pgvector[/dim]",
        border_style="magenta"
    ))

    with open(dataset_path, "r", encoding="utf-8") as f:
        test_cases: List[Dict[str, Any]] = json.load(f)

    # 1. Initialize Hybrid Retriever Components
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

    eval_data = {
        "question": [],
        "contexts": [],
        "ground_truth": [],
    }

    console.print(f"🔍 [cyan]Retrieving contexts for {len(test_cases)} Golden Queries...[/cyan]")

    for tc in test_cases:
        # Skip OUT_OF_SCOPE for context recall/precision
        if tc.get("expected_intent") == "OUT_OF_SCOPE":
            continue

        q = tc["user_input"]
        ctx = await hybrid_retriever.retrieve(query=q, top_k=4)

        retrieved_texts = []
        for c in ctx.chunks:
            retrieved_texts.append(f"[{c.chapter_title} - Page {c.page_number}]: {c.content}")
        if ctx.graph_facts:
            facts_block = "Structured Graph Facts:\n" + "\n".join([f"- ({f.source_entity}) -[{f.relation_type}]-> ({f.target_entity})" for f in ctx.graph_facts[:10]])
            retrieved_texts.append(facts_block)

        eval_data["question"].append(q)
        eval_data["contexts"].append(retrieved_texts)
        eval_data["ground_truth"].append(tc.get("reference", ""))

    ragas_dataset = Dataset.from_dict(eval_data)
    console.print(f"✅ Prepared Ragas Dataset with [bold green]{len(ragas_dataset)}[/bold green] evaluation samples.")

    # 2. Configure Ragas Evaluator with Local LLM & Local Embeddings
    console.print(f"⚙️ [cyan]Configuring Ragas with Ollama ({settings.OLLAMA_MODEL}) & BGE-M3...[/cyan]")
    eval_llm = LangchainLLMWrapper(ChatOllama(model=settings.OLLAMA_MODEL, base_url=settings.OLLAMA_HOST, temperature=0.0))
    eval_embeddings = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL))

    context_precision.llm = eval_llm
    context_recall.llm = eval_llm
    context_recall.embeddings = eval_embeddings

    console.print("⏳ [cyan]Running Ragas Evaluation (context_precision & context_recall)...[/cyan]")
    start_eval_t = time.perf_counter()

    results = evaluate(
        dataset=ragas_dataset,
        metrics=[context_precision, context_recall],
        llm=eval_llm,
        embeddings=eval_embeddings,
    )

    eval_duration = time.perf_counter() - start_eval_t
    console.print(f"✨ Ragas evaluation completed in [bold green]{eval_duration:.1f}s[/bold green]!\n")

    # 3. Present Detailed Scores Table
    df = results.to_pandas()
    score_table = Table(title="📈 Ragas Retrieval Evaluation Scores", border_style="cyan", show_lines=True)
    score_table.add_column("Query", style="white", width=42)
    score_table.add_column("Context Precision", style="bold green", justify="right", width=18)
    score_table.add_column("Context Recall", style="bold yellow", justify="right", width=18)

    for _, row in df.iterrows():
        cp = row.get("context_precision", 0.0)
        cr = row.get("context_recall", 0.0)
        score_table.add_row(
            str(row.get("question", row.get("user_input", "")))[:40] + "...",
            f"{float(cp):.4f}" if cp is not None else "N/A",
            f"{float(cr):.4f}" if cr is not None else "N/A",
        )

    console.print(score_table)

    # 4. Summary Card
    avg_precision = df["context_precision"].mean() if "context_precision" in df else 0.0
    avg_recall = df["context_recall"].mean() if "context_recall" in df else 0.0

    summary = Table(title="🏆 Overall Ragas Retrieval Benchmark Card", border_style="green")
    summary.add_column("Metric", style="white")
    summary.add_column("Score", style="bold green", justify="right")
    summary.add_row("Ragas Context Precision (Avg)", f"{avg_precision * 100:.2f}%")
    summary.add_row("Ragas Context Recall (Avg)", f"{avg_recall * 100:.2f}%")
    summary.add_row("Evaluated Queries", str(len(df)))
    console.print(summary)

    await neo4j.close()
    await pgvector.close()


if __name__ == "__main__":
    asyncio.run(run_ragas_evaluation(Path("data/golden_retrieval_dataset.json")))
