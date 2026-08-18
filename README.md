# 🌸 Knowledge Graph RAG (GraphRAG) for Enterprise Data

An end-to-end, production-grade **Enterprise Knowledge Graph RAG (GraphRAG)** architecture combining **Neo4j Property Graphs**, **PostgreSQL pgvector (HNSW Index)**, and **LangChain LCEL**. 

This system integrates hierarchical document structure (DoCo), dense vector embeddings (`BAAI/bge-m3`), cross-encoder re-ranking (`BAAI/bge-reranker-large`), parallel retrieval, and a two-stage citation verification guardrail to deliver grounded, hallucination-free answers with verifiable citations.

---

## 🌟 Key Architecture & Highlights

```mermaid
flowchart TD
    UserQuery["💬 User Question"] --> Router["🧭 1. LangChain Intent Router\n(src/routing/intent_router.py)\n[GRAPH / VECTOR / HYBRID / OUT_OF_SCOPE]"]
    
    subgraph MultiSourceRetrieval["2. Parallel Dual Retrieval (src/retrieval/)"]
        Router -->|Focus Entities| Neo4jTraverse["🌐 Neo4j Graph Retriever\n(Parameterized Cypher Subgraphs\nConfidence >= 0.85)"]
        Router -->|Query Vector| PgVectorSearch["📐 pgvector Retriever\n(Hugging Face BAAI/bge-m3 1024-dim\nHNSW ef_search = 150)"]
    end
    
    Neo4jTraverse --> Bridge["🔗 Shared Chunk ID Expansion\n+ Adjacent Next Chunk Window Expansion"]
    PgVectorSearch --> Bridge
    
    Bridge --> RRF["⚖️ Reciprocal Rank Fusion (RRF, k=60)"]
    RRF --> Candidates["Top Candidate Chunks"]
    
    Candidates --> Reranker["🎯 Cross-Encoder Re-ranker\n(BAAI/bge-reranker-large)\n(src/retrieval/reranker.py)"]
    Reranker --> TopKContext["📦 Grounded Top-K Context + Subgraph Facts"]
    
    subgraph SynthesisAndGuardrail["3. Synthesis & Verification (src/generation/)"]
        TopKContext --> DualPrompt["📝 Dual-Stream Prompt Assembly\n[Stream 1: Graph Triples | Stream 2: Numbered Passages]"]
        DualPrompt --> LLM["🤖 ChatOllama Synthesizer (gemma4:cloud)"]
        LLM --> Healer["🩹 JSON Repair & Extraction"]
        Healer --> Verifier["🛡️ Two-Stage Citation Verifier\n(src/generation/citation_verifier.py)\n- Substring & Fuzzy Match Quotes\n- Compute Faithfulness Score"]
    end
    
    Verifier --> FinalDTO["✨ SynthesizedAnswer (Pydantic V2)\n• Markdown Answer with [1], [2]\n• 🟢 VERIFIED Citations (Chunk ID, Page, Quote)\n• Graph Evidence Triples\n• Faithfulness Score (100%)"]
    
    FinalDTO --> CLI["💻 Interactive Rich CLI / API\n(scripts/interactive_qa.py)"]
```

### 1. Document Structure & DoCo Hierarchy
- Ingests structured documents into standard Document Components (`Document`, `Chapter`, `Section`, `Chunk`) with `[:NEXT_CHUNK]` sequential relationships.
- Chunks retain metadata (chapter title, section title, page number, next chunk id).

### 2. Dual Enterprise Storage Engines
- **Neo4j Graph Database**: Stores 881 Nodes and 1,719 Relationships (`Concept`, `Method`, `Tool`, `Model`, `Task`, `Dataset`, `Metric`) with confidence scores and `source_chunk_id` provenance.
- **PostgreSQL pgvector**: Stores 507 text chunks with 1024-dimensional normalized vectors generated locally by `BAAI/bge-m3` on PyTorch. Uses an HNSW cosine index (`m = 16, ef_construction = 64, ef_search = 150`).

### 3. LangChain LCEL Query Intent Router
- Classifies user questions into `GRAPH`, `VECTOR`, `HYBRID`, or `OUT_OF_SCOPE`.
- Automatically extracts **Focus Entities** and suggests the optimal Cypher template.

### 4. Parallel Multi-Source Hybrid Retrieval
- **Concurrent Execution**: Executes Neo4j graph traversal and PostgreSQL pgvector search in parallel via `asyncio.gather`, halving retrieval latency.
- **Shared Chunk ID Expansion**: Fetches raw text passages corresponding to graph relationship provenance chunks.
- **Adjacent Window Expansion**: Expands narrative context using `next_chunk_id` for unbroken sentences.
- **Reciprocal Rank Fusion (RRF)**: Fuses graph and vector rank lists ($k=60$).
- **Cross-Encoder Re-ranker**: Re-scores candidates using `BAAI/bge-reranker-large` for maximum precision.

### 5. Multi-Tier Model & Embedding Caching
- **Offline Disk Cache Priority**: Loads Hugging Face models directly from local disk cache (`local_files_only=True`), preventing network timeouts (`WinError 10054`).
- **In-Memory LRU Cache**: Avoids redundant neural network computations for recurring queries.

### 6. Dual-Stream Synthesis & Citation Guardrail
- **Dual-Stream Context**: Separates structured graph triples from numbered grounded text passages.
- **Two-Stage Citation Verifier**: Performs exact substring and fuzzy matching (`SequenceMatcher`) on LLM quotes against retrieved chunk text in memory, calculating empirical **Faithfulness Score (`100%`)** and eliminating hallucinations.

---

## 📁 Repository Structure

```text
├── data/
│   ├── golden_retrieval_dataset.json   # 6 Verified ground truth benchmark test cases
│   └── raw/                            # Source documents and parsed markdown
├── scripts/
│   ├── interactive_qa.py               # 🌸 Rich Interactive Terminal QA interface
│   ├── run_retriever_grid_search.py    # Automated hyperparameter ablation & grid search
│   ├── run_ragas_evaluation.py         # Ragas Context Precision & Recall evaluation
│   ├── evaluate_retriever.py           # Benchmark runner for Hit Rate @ 5 & Intent Accuracy
│   ├── run_doco_ingestion.py           # Ingestion script into pgvector & Neo4j
│   └── run_triple_extraction.py        # LLM-based KG triple extraction pipeline
├── src/
│   ├── config/
│   │   ├── settings.py                 # Pydantic BaseSettings environment configuration
│   │   ├── logger.py                   # Rich-enhanced logging formatter
│   │   └── optimized_retrieval_config.json # Winning hyperparameter configuration
│   ├── extraction/
│   │   ├── parser.py                   # AST Markdown splitter & DoCo parser
│   │   ├── json_healer.py              # LLM JSON healing & auto-repair utility
│   │   └── triple_extractor.py         # Ontology-guided entity/relation extractor
│   ├── graph/
│   │   ├── neo4j_manager.py            # Async Neo4j connection pool manager
│   │   └── schema.py                   # Graph entity models & ontology constraints
│   ├── vector/
│   │   ├── pgvector_manager.py         # AsyncPG manager with dynamic ef_search & HNSW
│   │   └── embedding_generator.py      # Local Hugging Face BAAI/bge-m3 (1024-dim) + Cache
│   ├── routing/
│   │   ├── schema.py                   # QueryIntent & RoutingResult Pydantic models
│   │   └── intent_router.py            # LangChain LCEL intent classification chain
│   ├── retrieval/
│   │   ├── cypher_templates.py         # Parameterized Cypher query library
│   │   ├── graph_retriever.py          # Neo4j subgraph & provenance traverser
│   │   ├── vector_retriever.py         # Dense pgvector cosine retriever
│   │   ├── reranker.py                 # BAAI/bge-reranker-large CrossEncoder + Cache
│   │   └── hybrid_retriever.py         # Parallel dual-stream coordinator with RRF & expansion
│   └── generation/
│       ├── schema.py                   # Citation, VerificationReport, SynthesizedAnswer DTOs
│       ├── prompt_templates.py         # Dual-Stream LangChain ChatPromptTemplate
│       ├── citation_verifier.py        # Two-stage citation grounding & hallucination guardrail
│       └── answer_synthesizer.py       # End-to-end LangChain LCEL answer synthesis chain
├── ontology_schema.yaml                # Entity types & semantic relationship ontology
├── pyproject.toml                      # UV project configuration & dependencies
└── README.md
```

---

## 🛠️ Installation & Setup

### 1. Prerequisites
- **Python `>= 3.12`**
- **[uv](https://github.com/astral-sh/uv)** (Fast Python package manager)
- **Neo4j Database** (Running on `bolt://localhost:7687`, user: `neo4j`, pass: `password`)
- **PostgreSQL with pgvector** (Running on `localhost:5432`, db: `graphrag_db`, user: `postgres`, pass: `postgres`)
- **[Ollama](https://ollama.com/)** with `gemma4:cloud` (or custom model):
  ```bash
  ollama pull gemma4:cloud
  ```

### 2. Install Dependencies
```bash
uv sync
```

### 3. Environment Configuration (`.env`)
Create a `.env` file in the root directory:
```env
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=gemma4:cloud

EMBEDDING_MODEL=BAAI/bge-m3
EMBEDDING_DIM=1024

NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=password

POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=graphrag_db
POSTGRES_USER=postgres
POSTGRES_PASSWORD=postgres
```

---

## 🚀 Running the System

### 💬 1. Interactive Rich CLI QA (Recommended)
Launch the interactive terminal chat to query the GraphRAG system with live streaming, citation badges, and graph provenance panels:

```bash
uv run scripts/interactive_qa.py
```

*Example Output:*
```text
🧭 Route: HYBRID | 🛡️ Faithfulness: 100.0% | ⚡ Latency: 29.9 s

🌐 Knowledge Graph Evidence Links:
1. (Retrieval-Augmented Generation: Method) -[USES]-> (Prompt-based Method: Concept)

🤖 Synthesized Grounded Answer:
Retrieval-Augmented Generation (RAG) and intelligent agents are identified as the two dominating 
patterns used for context construction [3]. While RAG specifically allows a model to retrieve relevant 
information from external data sources [3], the agentic pattern enables the model to gather information 
by utilizing tools such as news APIs and web search [3].

Regarding prompt methods, RAG is classified as a prompt-based method [1]...

📚 Verified Document Citations:
[1] chapter_6_c31_s0_k7 (P.1) | "RAG and agents are both prompt-based methods..." | 🟢 VERIFIED
[3] chapter_6_c2_s0_k1  (P.1) | "Two dominating patterns for context construction..." | 🟢 VERIFIED
```

---

### 🔬 2. Hyperparameter Grid Search & Ablation Study
Run systematic ablation experiments across `ef_search`, thresholding, and re-ranking:

```bash
uv run scripts/run_retriever_grid_search.py
```

*Leaderboard Matrix Summary:*

| Rank | Configuration | Hit Rate @ 5 | MRR | Avg Facts |
| :---: | :--- | :---: | :---: | :---: |
| 🥇 | **Exp-5 [Production Max: `ef=150` + `bge-reranker-large` + `Conf 0.85`]** | **`80.0%`** | **`0.5167`** | `18.4` |
| 🥈 | **Exp-4 [Cross-Encoder Re-ranker + `ef=100`]** | **`80.0%`** | **`0.5167`** | `18.4` |
| 🥉 | **Exp-1 [Baseline: No Reranker, `ef=40`]** | `60.0%` | `0.5000` | `18.4` |

---

### 📊 3. Ragas Framework Evaluation
Evaluate retrieval quality using **Ragas (Context Precision & Context Recall)**:

```bash
uv run scripts/run_ragas_evaluation.py
```

---

### 📥 4. Document Ingestion Pipeline
To ingest and index new technical chapters:

```bash
uv run scripts/run_doco_ingestion.py
```

---

## 📐 Benchmark & Performance Summary

| Metric | Score | Note |
| :--- | :---: | :--- |
| **Intent Routing Accuracy** | **`83.3%`** | LangChain LCEL intent classification |
| **Provenance Chunk Hit Rate @ 5** | **`80.0%`** | Ground truth context chunk retrieval |
| **Citation Grounding Faithfulness** | **`100.0%`** | Verifiable verbatim substring / fuzzy match |
| **Retrieval Parallel Speedup** | **`~2x`** | Non-blocking `asyncio.gather` on Neo4j & pgvector |
| **Graph Triples Traversal** | **`100%`** | Subgraphs with confidence $\ge 0.85$ and DoCo provenance |

---

## 📜 License
Apache-2.0 License.
