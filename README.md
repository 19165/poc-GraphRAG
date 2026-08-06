# Knowledge Graph RAG for Enterprise Data

A production-grade, hybrid Retrieval-Augmented Generation (RAG) system that combines the semantic search capabilities of a Vector Database (pgvector) with the structured relationship traversal of a Knowledge Graph (Neo4j). This project is designed to eliminate LLM hallucinations using strict citation verification and dynamic query routing.

## 🌟 Key Features

- **Hybrid Retrieval System**: Seamlessly integrates **PostgreSQL + pgvector** for unstructured text matching and **Neo4j** for complex, multi-hop relationship querying.
- **Smart Query Router**: Uses a lightweight LLM router to dynamically route user questions to the Vector path, the Graph path, or both, based on intent.
- **Strict Citation Verification**: Enforces strict `[chunk_id]` citations on every generated claim. The `AnswerBuilder` automatically strips any hallucinated citations that do not exist in the retrieved context.
- **Cost & Budgeting Mechanism**: Employs MD5 hashing for document caching, ensuring that duplicate files are skipped during the expensive LLM entity extraction phase.
- **Modular & Clean Architecture**: Built strictly following Single Responsibility Principles (SRP), using clear configuration files (`pydantic`), and explicit module APIs (`__init__.py`).
- **Interactive CLI**: A beautiful, interactive command-line interface built with `rich`, featuring live spinners, formatted markdown outputs, and structured panels.

## 🏗️ System Architecture

The project is structured into four completed functional phases:

1. **Extraction (Phase 1)**: Ingests documents (e.g., ArXiv PDFs), chunks them using `llama-index`, and uses a strict Pydantic-validated LLM pipeline to extract `Entities` and `Relationships`.
2. **Indexing (Phase 2)**: Stores entities and relationships into **Neo4j** using idempotent `MERGE` queries, and stores text embeddings into **pgvector** with HNSW indexing for fast recall. *Both databases share the same `chunk_id` for perfect alignment.*
3. **Routing & Retrieval (Phase 3)**: Intercepts user queries and determines the optimal retrieval path (Graph vs. Vector) to maximize accuracy and minimize latency.
4. **Grounded Generation (Phase 4)**: Merges contexts from both databases into a single, cohesive prompt. The LLM generates the final answer with enforced citations.

## 🛠️ Technology Stack

- **Python 3.12+** (Managed with `uv`)
- **LLM Engine**: Ollama (Default: `gemma4:cloud`)
- **Knowledge Graph**: Neo4j
- **Vector Database**: PostgreSQL with `pgvector`
- **Embeddings**: Sentence-Transformers (`BAAI/bge-m3`)
- **Frameworks**: `llama-index`, `pydantic`, `rich`, `tenacity`

## 🚀 Getting Started

### Prerequisites
1. Install [Ollama](https://ollama.ai/) and pull your preferred model (e.g., `ollama run gemma4:cloud`).
2. Have Docker and Docker Compose installed for Neo4j and PostgreSQL.
3. Install [uv](https://github.com/astral-sh/uv) for fast Python dependency management.

### Installation

1. **Clone the repository:**
   ```bash
   git clone <repository_url>
   cd knowledge-graph-rag-for-enterprise-data
   ```

2. **Start the databases:**
   Ensure your `docker-compose.yml` is running to spin up Neo4j and PostgreSQL.
   ```bash
   docker-compose up -d
   ```

3. **Install dependencies:**
   ```bash
   uv sync
   ```

### Running the Application

1. **Ingest Data (Phase 1 & 2):**
   Run the full ingestion pipeline to fetch papers, extract knowledge, and populate both Neo4j and pgvector:
   ```bash
   uv run python scripts/run_ingestion.py
   ```

2. **Start the Interactive CLI (Phase 3 & 4):**
   ```bash
   uv run python main.py
   ```

Type your question into the prompt. The system will automatically route your query, retrieve the context, and generate a grounded, cited answer. Type `exit` or `quit` to stop.

## 📂 Project Structure

```text
src/
├── config/             # Centralized settings and ontology definitions
├── extraction/         # Document ingestion, chunking, and LLM entity extraction
├── graph/              # Neo4j client and idempotent graph insertion logic
├── retrieval/          # Graph and Vector retrieval abstraction layers
├── routing/            # LLM-based query router and Cypher templates
└── vector/             # pgvector client, HNSW indexing, and embedding logic
main.py                 # Interactive Rich CLI application
```

## 📜 License
This project is proprietary and built for enterprise data exploration.
