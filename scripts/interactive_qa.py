import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os
# Silence Hugging Face symlink warnings on Windows
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import asyncio
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown
from rich.prompt import Prompt

from src.routing.intent_router import IntentRouter
from src.retrieval.graph_retriever import GraphRetriever
from src.retrieval.vector_retriever import VectorRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.hybrid_retriever import HybridRetriever, RetrievalHyperparameters
from src.generation.citation_verifier import CitationVerifier
from src.generation.answer_synthesizer import AnswerSynthesizer
from src.generation.schema import SynthesizedAnswer, VerificationStatus
from src.graph.neo4j_manager import Neo4jManager
from src.vector.pgvector_manager import PgVectorManager
from src.vector.embedding_generator import EmbeddingGenerator
from src.config.settings import settings

console = Console()


def print_banner():
    banner_text = (
        "[bold magenta]🌸 Lily Enterprise GraphRAG Interactive QA[/bold magenta]\n"
        "[dim]Powered by LangChain LCEL, Neo4j Knowledge Graph, pgvector (BGE-M3 1024-dim), & BGE-Reranker[/dim]\n"
        "[italic cyan]Type 'exit', 'quit', or 'q' to leave the session.[/italic cyan]"
    )
    console.print(Panel(banner_text, border_style="magenta", expand=False))


def display_synthesized_answer(resp: SynthesizedAnswer):
    # 1. Routing & Performance Header
    intent_color = "green" if resp.intent_used == "VECTOR" else ("magenta" if resp.intent_used == "GRAPH" else "yellow")
    faith_color = "bold green" if resp.faithfulness_score >= 0.85 else ("yellow" if resp.faithfulness_score >= 0.5 else "bold red")

    console.print(
        f"\n🧭 [dim]Route:[/dim] [{intent_color}]{resp.intent_used}[/{intent_color}] | "
        f"🛡️ [dim]Faithfulness:[/dim] [{faith_color}]{resp.faithfulness_score * 100:.1f}%[/{faith_color}] | "
        f"⚡ [dim]Latency:[/dim] [cyan]{resp.execution_time_ms:.1f} ms[/cyan]\n"
    )

    # 2. Knowledge Graph Evidence Triples
    if resp.graph_evidence:
        facts_table = Table(title="🌐 Knowledge Graph Evidence Links", border_style="cyan", show_lines=False)
        facts_table.add_column("#", style="dim", width=4)
        facts_table.add_column("Semantic Relationship Triple", style="bold cyan")
        for idx, fact_str in enumerate(resp.graph_evidence[:6], start=1):
            facts_table.add_row(str(idx), fact_str)
        console.print(facts_table)
        console.print()

    # 3. Synthesized Markdown Answer
    console.print(Panel(
        Markdown(resp.answer),
        title="[bold green]🤖 Synthesized Answer[/bold green]",
        border_style="green",
    ))

    # 4. Verified Citation Cards
    if resp.citations:
        cit_table = Table(title="📚 Verified Document Citations & Grounding", border_style="yellow", show_lines=True)
        cit_table.add_column("Tag", style="bold magenta", width=6)
        cit_table.add_column("Location & Chunk", style="cyan", width=32)
        cit_table.add_column("Exact Quoted Excerpt", style="white")
        cit_table.add_column("Status", width=16)

        for cit in resp.citations:
            status_badge = (
                "[bold green]🟢 VERIFIED[/bold green]"
                if cit.status == VerificationStatus.VERIFIED
                else (
                    "[bold yellow]🟡 PARAPHRASED[/bold yellow]"
                    if cit.status == VerificationStatus.PARTIALLY_VERIFIED
                    else "[bold red]🔴 FLAGGED[/bold red]"
                )
            )
            location = f"{cit.chapter_title}\n[dim]Chunk: {cit.chunk_id} (Page {cit.page_number})[/dim]"
            quote_text = f"\"{cit.quote[:110]}...\"" if len(cit.quote) > 110 else f"\"{cit.quote}\""

            cit_table.add_row(
                f"[{cit.citation_id}]",
                location,
                quote_text,
                status_badge,
            )
        console.print(cit_table)

    console.print("\n" + "─" * 78 + "\n")


async def main():
    print_banner()

    console.print("[bold cyan]⏳ Pre-initializing Knowledge Graph, Vector Store, & AI Models...[/bold cyan]\n")

    # Step 1: Neo4j Database Connection
    with console.status("🌐 Connecting to Neo4j Knowledge Graph..."):
        neo4j = Neo4jManager(
            uri=settings.NEO4J_URI,
            user=settings.NEO4J_USER,
            password=settings.NEO4J_PASSWORD,
        )
        await neo4j.connect()
    console.print(" [bold green]✓[/bold green] [white]Neo4j Graph Database Connected (bolt://localhost:7687)[/white]")

    # Step 2: PostgreSQL pgvector Connection
    with console.status("📐 Connecting to PostgreSQL pgvector Store..."):
        pgvector = PgVectorManager(
            host=settings.POSTGRES_HOST,
            port=settings.POSTGRES_PORT,
            database=settings.POSTGRES_DB,
            user=settings.POSTGRES_USER,
            password=settings.POSTGRES_PASSWORD,
        )
        await pgvector.connect()
    console.print(" [bold green]✓[/bold green] [white]PostgreSQL pgvector Connected (localhost:5432 / graphrag_db)[/white]")

    # Step 3: Preload BAAI/bge-m3 Embedding Model
    with console.status("🧠 Preloading Hugging Face Embedding Model (BAAI/bge-m3 1024-dim)..."):
        embedder = EmbeddingGenerator(model_name=settings.EMBEDDING_MODEL)
        await asyncio.to_thread(embedder.preload)
    console.print(" [bold green]✓[/bold green] [white]Hugging Face BGE-M3 Embedding Model Loaded into RAM[/white]")

    # Step 4: Preload BAAI/bge-reranker-large Cross-Encoder
    with console.status("🎯 Preloading Cross-Encoder Re-ranker (BAAI/bge-reranker-large)..."):
        reranker = CrossEncoderReranker(model_name="BAAI/bge-reranker-large")
        await asyncio.to_thread(reranker.preload)
    console.print(" [bold green]✓[/bold green] [white]Cross-Encoder Re-ranker Model Loaded into RAM[/white]")

    # Step 5: Router & Synthesizer Assembly
    with console.status("🤖 Initializing LangChain LCEL Intent Router & Synthesizer..."):
        router = IntentRouter(model_name=settings.OLLAMA_MODEL, ollama_host=settings.OLLAMA_HOST)
        graph_retriever = GraphRetriever(neo4j)
        vec_retriever = VectorRetriever(pgvector, embedder)

        params = RetrievalHyperparameters(
            ef_search=150,
            cosine_threshold=0.40,
            min_graph_confidence=0.85,
            expand_next_chunk=True,
            enable_reranker=True,
            top_k_candidates=15,
            final_top_k=5,
        )
        hybrid_retriever = HybridRetriever(
            router=router,
            graph_retriever=graph_retriever,
            vector_retriever=vec_retriever,
            pgvector_manager=pgvector,
            reranker=reranker,
            default_params=params,
        )

        verifier = CitationVerifier(fuzzy_match_threshold=0.70)
        synthesizer = AnswerSynthesizer(
            retriever=hybrid_retriever,
            model_name=settings.OLLAMA_MODEL,
            ollama_host=settings.OLLAMA_HOST,
            verifier=verifier,
        )
    console.print(" [bold green]✓[/bold green] [white]LangChain LCEL Chains & Two-Stage Verifier Initialized[/white]\n")

    console.print(Panel(
        "[bold green]✨ All AI Models & Knowledge Stores are 100% Warmed-up and Ready![/bold green]",
        border_style="green",
    ))

    # Suggested demo questions
    demo_questions = [
        "What models and prompt-based methods does Retrieval-Augmented Generation use?",
        "How is Retrieval-Augmented Generation connected to Intelligent Agents?",
        "What is the definition of a dense vector and dense retriever?",
    ]

    console.print("\n[dim]Suggested demo questions (type 1, 2, or 3 for quick test):[/dim]")
    for idx, dq in enumerate(demo_questions, start=1):
        console.print(f" [cyan]{idx}.[/cyan] [dim]{dq}[/dim]")
    console.print()

    while True:
        try:
            user_query = Prompt.ask("[bold magenta]💬 Ask Question[/bold magenta]").strip()
            if not user_query:
                continue
            if user_query.lower() in ["exit", "quit", "q"]:
                console.print("\n👋 [bold cyan]Thank you for using Lily GraphRAG! Goodbye![/bold cyan]\n")
                break

            # Handle quick numeric selection
            if user_query in ["1", "2", "3"]:
                user_query = demo_questions[int(user_query) - 1]
                console.print(f"[dim]Selected demo query:[/dim] [italic]{user_query}[/italic]")

            with console.status("[bold cyan]🌸 Lily is retrieving knowledge and synthesizing answer...[/bold cyan]"):
                response = await synthesizer.answer_question(user_query)

            display_synthesized_answer(response)

        except (KeyboardInterrupt, EOFError):
            console.print("\n\n👋 [bold cyan]Session closed.[/bold cyan]")
            break
        except Exception as e:
            console.print(f"\n[red]❌ Error generating answer:[/red] {e}\n")

    await neo4j.close()
    await pgvector.close()


if __name__ == "__main__":
    asyncio.run(main())
