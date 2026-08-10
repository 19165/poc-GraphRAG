# Knowledge Graph RAG (GraphRAG) for Enterprise Data

A Proof of Concept (PoC) pipeline that combines **Vector Retrieval (Chroma DB)** with a **Knowledge Graph (NetworkX)** to build a GraphRAG system for structured and unstructured enterprise search. This project uses character, unit, and lore data from `project-imas.wiki` as the enterprise-like test domain.

---

## 🌟 Key Features

* **AST-Based Markdown Parsing & Chunking**: Preserves structural markdown hierarchies (headers) during chunking using a custom parser.
* **Local Embeddings**: Uses BAAI's `bge-m3` model via HuggingFace for dense vector indexing.
* **Ontology-Constrained LLM Extraction**: Extracts nodes and relationships using Ollama (e.g. `gemma4:cloud`) under a strict YAML ontology schema.
* **Auto-Healing & Format Fallback**: Standardizes LLM outputs to handle key mismatches (e.g., fallback for `"relations"` vs `"relationships"`) and formats.
* **Hybrid Entity Resolution & Caching**:
  * **Type-Filtered Blocking**: Avoids $O(N^2)$ LLM matches by restricting candidates to identical entity types.
  * **Hybrid Similarity**: Groups candidate duplicates using a weighted score combining dense vectors (`bge-m3`) and string distance (Jaro-Winkler), with lexical segment checks for Idol names to prevent false merges.
  * **Graph-Enriched Prompting**: Resolves ambiguous cases via LLM by supplying properties and 1-Hop Graph Neighborhood context (out-edges and in-edges).
  * **Caching Mapping Store**: Saves resolved mappings in `alias_map.json` to skip Ollama calls on subsequent runs.
  * **Canonical Vector Annotation**: Annotates vector chunks metadata with canonical entity links to align retrieval contexts.
* **UTF-8 Resilient Console Output**: Configured stdout for Windows environments to safely print special unicode characters (like `☆` in unit names).

---

## 📁 Repository Structure

```text
├── data/                         # Intermediate and extracted files
├── notebooks/                    # POC and evaluation notebooks
│   ├── data/
│   │   ├── raw_extracted/        # Scraped raw markdown files
│   │   ├── processed/            # Chunks, knowledge graph, and alias_map.json cache
│   │   └── chroma_db/            # Chroma Vector database directory
│   ├── chunk_analysis.ipynb
│   ├── markdown_chunking_poc.ipynb
│   └── vector_and_eval_poc.ipynb
├── scripts/                      # Execution pipeline scripts
│   ├── run_ingestion.py          # Scraping, parsing, and vector indexing
│   ├── run_triple_extraction.py  # LLM-based KG triples extraction
│   └── run_normalization.py      # Offline entity resolution/merging
├── src/                          # Modular core source code
│   ├── extraction/
│   │   ├── parser.py             # AST Markdown splitter
│   │   ├── triple_extractor.py   # Ollama connection and prompt handling
│   │   └── web_extractor.py      # Web scraper using DrissionPage
│   ├── graph/
│   │   ├── graph_store.py        # NetworkX multi-directed graph wrappers
│   │   └── entity_resolver.py    # Name segment matching & node merging logic
│   └── vector/
│       └── vector_store_manager.py # Chroma DB wrapper
├── ontology_schema.yaml          # Strict definition of entities & relationships
└── pyproject.toml                # UV Project dependencies
```

---

## 🛠️ Prerequisites & Installation

### 1. Requirements
* Python `>= 3.12`
* [uv](https://github.com/astral-sh/uv) (recommended package manager)
* [Ollama](https://ollama.com/) running locally or hosted

### 2. Dependency Installation
Since this project uses `uv`, you can run scripts directly using `uv run` and it will automatically handle virtualenvs, or install dependencies:
```bash
uv pip install langchain langchain-chroma langchain-huggingface langchain-community networkx pyyaml ollama drissionpage
```

### 3. Setup Ollama Model
Ensure Ollama is running and has the model pulled:
```bash
ollama pull gemma4:cloud  # Or your custom model specified in extraction arguments
```

---

## 🚀 How to Run the Pipeline

### Step 1: Ingestion & Vector Indexing
Scrapes wiki pages for the default list of characters, splits them structurally, and indexes them into Chroma DB:
```bash
uv run scripts/run_ingestion.py --tasks extract,parse,index
```

### Step 2: Knowledge Graph Triple Extraction
Extracts entity nodes and relationships from raw text sections using Ollama. (Use `--limit` to control resources during tests):
```bash
# Process 3 characters' sections sequentially with concurrency of 5 requests
uv run scripts/run_triple_extraction.py --level section --limit 3 --concurrency 5
```

### Step 3: Hybrid Entity Resolution & Vector Annotation
Runs the hybrid blocking clustering and LLM verification to resolve name aliases, merges duplicates, caches results in `alias_map.json`, and annotates `chunks.jsonl` vector chunk metadata with canonical entity links:
```bash
# Runs resolution with BAAI/bge-m3 embeddings blocking and gemma4:cloud verification
uv run scripts/run_normalization.py --threshold 0.82 --model gemma4:cloud
```

---

## 📊 Knowledge Graph Schema (Ontology)

Defined in [`ontology_schema.yaml`](ontology_schema.yaml):

* **Entity Types**:
  * `Idol`: Properties include `age`, `height`, `weight`, `birthday`, `blood_type`, `handedness`, `three_sizes`.
  * `Unit`: Represents group units (e.g. `ALSTROEMERIA`, `Straylight`).
  * `VoiceActor`: The actress voicing the character (e.g. `Honoka Kuroki`).
  * `Hobby`: Interests (e.g. `Shopping`, `Nails`).
  * `Hometown`: Birthplace (e.g. `Toyama`).
* **Relations**:
  * `MEMBER_OF_UNIT` (`Idol` $\rightarrow$ `Unit`)
  * `VOICED_BY` (`Idol` $\rightarrow$ `VoiceActor`)
  * `TWIN_SISTER_OF` (`Idol` $\rightarrow$ `Idol`)
  * `HAS_HOBBY` (`Idol` $\rightarrow$ `Hobby`)
  * `BORN_IN` (`Idol` $\rightarrow$ `Hometown`)
