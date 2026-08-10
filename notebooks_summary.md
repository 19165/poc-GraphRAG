# Jupyter Notebooks Structure Analysis

## Notebook: chunk_analysis.ipynb

Total cells: 17

- **Markdown Headers**: # Chunk Analysis & Visualization
- **Markdown Headers**: ### Step 1: Import Dependencies & Configure Visualization Theme
  - **Code Cell 1**:
    - *Imports*: import os, import json, import pandas as pd, import numpy as np, import matplotlib.pyplot as plt, import seaborn as sns, import tiktoken, from pathlib import Path
    - *Code snippet*:
    ```python
import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
    # ... [truncated]
    ```
- **Markdown Headers**: ### Step 2: Load Chunk Data and Compute Length Metrics
  - **Code Cell 2**:
    - *Code snippet*:
    ```python
notebook_dir = Path(os.getcwd())
chunks_path = notebook_dir / "data" / "processed" / "chunks.jsonl"
output_img_dir = notebook_dir / "images"
output_img_dir.mkdir(parents=True, exist_ok=True)
chunks = []
    # ... [truncated]
    ```
- **Markdown Headers**: ### Step 3: Compute Descriptive Statistics
  - **Code Cell 3**:
    - *Code snippet*:
    ```python
length_metrics = ["char_length", "word_length", "token_length"]
stats_df = df[length_metrics].describe(percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
print("=== Chunk Size Descriptive Statistics ===")
print(stats_df)
total_chunks = len(df)
    # ... [truncated]
    ```
- **Markdown Headers**: ### Step 4: Visualize Chunk Length Distributions
  - **Code Cell 4**:
    - *Code snippet*:
    ```python
fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=False)
sns.histplot(df["char_length"], kde=True, color="royalblue", ax=axes[0])
axes[0].set_title("Character Length Distribution")
axes[0].set_xlabel("Number of Characters")
axes[0].set_ylabel("Count")
    # ... [truncated]
    ```
- **Markdown Headers**: ### Step 5: Visualize Outliers and Statistics with Box Plots
  - **Code Cell 5**:
    - *Code snippet*:
    ```python
plt.figure(figsize=(10, 4))
sns.boxplot(x=df["token_length"], color="lightcoral", flierprops={"markerfacecolor":"red", "markeredgecolor":"red"})
plt.title("Box Plot of Chunk Token Lengths")
plt.xlabel("Token Count")
plt.axvline(x=df["token_length"].mean(), color="blue", linestyle="--", label=f'Mean ({df["token_length"].mean():.1f})')
    # ... [truncated]
    ```
- **Markdown Headers**: ### Step 6: Chunks Per Document Distribution
  - **Code Cell 6**:
    - *Code snippet*:
    ```python
chunks_per_doc_df = chunks_per_doc.reset_index(name="chunk_count").sort_values(by="chunk_count", ascending=False)
plt.figure(figsize=(12, 6))
sns.barplot(x="chunk_count", y="source_file", data=chunks_per_doc_df.head(20), hue="source_file", legend=False, palette="viridis")
plt.title("Top 20 Source Files by Chunk Count")
plt.xlabel("Number of Chunks")
    # ... [truncated]
    ```
- **Markdown Headers**: ### Step 7: Metadata Coverage Analysis
  - **Code Cell 7**:
    - *Code snippet*:
    ```python
metadata_fields = ["url", "extracted_at", "source", "Header_1", "Header_2"]
presence_ratio = df[metadata_fields].notnull().mean() * 100
presence_df = pd.DataFrame({
    "Field": metadata_fields,
    "Presence Percentage (%)": presence_ratio.values
    # ... [truncated]
    ```
- **Markdown Headers**: ### Step 8: Generate Summary Report
  - **Code Cell 8**:
    - *Code snippet*:
    ```python
summary_md_path = notebook_dir / "data" / "processed" / "chunk_summary.md"
md_content = f"""# Chunk Analysis Summary Report
Generated on: {pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")}
Source JSONL: `{chunks_path.name}`
- **Total Chunks**: {total_chunks}
    # ... [truncated]
    ```
## Notebook: markdown_chunking_poc.ipynb

Total cells: 11

- **Markdown Headers**: # Proof of Concept (POC): Markdown Document Chunking with LangChain & Custom AST Parser / ### Pipeline Steps:
- **Markdown Headers**: ### Step 1: Import Dependencies
  - **Code Cell 1**:
    - *Imports*: import os, import re, import sys, import yaml, import json, import pandas as pd, from typing import List, Dict, Any, from pathlib import Path, from langchain_text_splitters import RecursiveCharacterTextSplitter, from src.extraction.parser import parse_markdown_to_sections
    - *Code snippet*:
    ```python
import os
import re
import sys
import yaml
import json
    # ... [truncated]
    ```
- **Markdown Headers**: ### Step 2: Define Configuration and Constants
  - **Code Cell 2**:
    - *Code snippet*:
    ```python
RAW_DATA_DIR = PROJECT_ROOT / "notebooks" / "data" / "raw_extracted"
PROCESSED_DATA_DIR = PROJECT_ROOT / "notebooks" / "data" / "processed"
OUTPUT_FILE = PROCESSED_DATA_DIR / "chunks.jsonl"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
    # ... [truncated]
    ```
- **Markdown Headers**: ### Step 3: Run the AST-Based Preprocessing & Chunking Pipeline
  - **Code Cell 3**:
    - *Code snippet*:
    ```python
text_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
all_chunks = []
markdown_files = sorted(list(RAW_DATA_DIR.glob("*.md")))
print(f"Processing {len(markdown_files)} markdown files...")
for file_path in markdown_files:
    # ... [truncated]
    ```
- **Markdown Headers**: ### Step 4: Save Output as JSON Lines (JSONL)
  - **Code Cell 4**:
    - *Code snippet*:
    ```python
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for chunk in all_chunks:
        f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
print(f"Successfully wrote {len(all_chunks)} chunks to {OUTPUT_FILE.resolve()}")
    ```
- **Markdown Headers**: ### Step 5: Pipeline Statistics and Validation
  - **Code Cell 5**:
    - *Code snippet*:
    ```python
if all_chunks:
    df_meta = pd.DataFrame([c["metadata"] for c in all_chunks])
    print("=== Chunk Distribution per File ===")
    print(df_meta["source_file"].value_counts().to_string())
    lens = [len(c["content"]) for c in all_chunks]
    # ... [truncated]
    ```
## Notebook: tavily_extraction_poc.ipynb

Total cells: 11

- **Markdown Headers**: # Tavily Extract API Proof of Concept (POC) / ### Features demonstrated:
- **Markdown Headers**: ## Step 1: Install Dependencies
  - **Code Cell 1**:
    - *Code snippet*:
    ```python
%pip install tavily-python python-dotenv pyyaml
    ```
- **Markdown Headers**: ## Step 2: Configure API Key and Environment Variables
  - **Code Cell 2**:
    - *Imports*: import os, from dotenv import load_dotenv
    - *Code snippet*:
    ```python
import os
from dotenv import load_dotenv
load_dotenv(dotenv_path="../.env")
tavily_api_key = os.getenv("TAVILY_API_KEY")
if not tavily_api_key or "tvly-" not in tavily_api_key:
    # ... [truncated]
    ```
- **Markdown Headers**: ## Step 3: Define Extraction Helper Functions
  - **Code Cell 3**:
    - *Imports*: import datetime, from pathlib import Path, import yaml, from tavily import TavilyClient
    - *Code snippet*:
    ```python
import datetime
from pathlib import Path
import yaml
from tavily import TavilyClient
def extract_urls(urls, depth="basic"):
    # ... [truncated]
    ```
- **Markdown Headers**: ## Step 4: Run Extraction on Target URL
  - **Code Cell 4**:
    - *Code snippet*:
    ```python
target_url = "https://project-imas.wiki/"
result = extract_urls(target_url, depth="basic")
if result:
    print("🎉 Extraction completed successfully!")
    saved = save_to_markdown(result)
    # ... [truncated]
    ```
- **Markdown Headers**: ## Step 5: Demo Batch Extraction
  - **Code Cell 5**:
    - *Code snippet*:
    ```python
batch_urls = [
    "https://project-imas.wiki/",
    "https://en.wikipedia.org/wiki/Knowledge_graph"
]
batch_result = extract_urls(batch_urls, depth="basic")
    # ... [truncated]
    ```
## Notebook: vector_and_eval_poc.ipynb

Total cells: 13

- **Markdown Headers**: # Proof of Concept (POC): Embedding, Vector Storage & Retrieval Evaluation / ### Pipeline Steps:
- **Markdown Headers**: ### Step 1: Import Dependencies
  - **Code Cell 1**:
    - *Imports*: import os, import re, import yaml, import json, import time, import pandas as pd, import numpy as np, from pathlib import Path, from typing import List, Dict, Any, from langchain_community.embeddings import HuggingFaceEmbeddings, from langchain_chroma import Chroma, from langchain_core.documents import Document, import ollama
    - *Code snippet*:
    ```python
import os
import re
import yaml
import json
import time
    # ... [truncated]
    ```
- **Markdown Headers**: ### Step 2: Define Configuration and Constants
  - **Code Cell 2**:
    - *Code snippet*:
    ```python
if Path.cwd().name == "notebooks":
    PROJECT_ROOT = Path("..")
else:
    PROJECT_ROOT = Path(".")
INPUT_CHUNKS_FILE = PROJECT_ROOT / "notebooks" / "data" / "processed" / "chunks.jsonl"
    # ... [truncated]
    ```
- **Markdown Headers**: ### Step 3: Load Chunked Data
  - **Code Cell 3**:
    - *Code snippet*:
    ```python
chunks = []
if not INPUT_CHUNKS_FILE.exists():
    raise FileNotFoundError(f"Chunks file not found at {INPUT_CHUNKS_FILE.resolve()}. Please run the markdown_chunking_poc notebook first.")
with open(INPUT_CHUNKS_FILE, "r", encoding="utf-8") as f:
    for idx, line in enumerate(f):
    # ... [truncated]
    ```
- **Markdown Headers**: ### Step 4: Synthetic Q&A Generation
  - **Code Cell 4**:
    - *Code snippet*:
    ```python
chunks_by_file = {}
for c in chunks:
    src = c["metadata"]["source_file"]
    chunks_by_file.setdefault(src, []).append(c)
sampled_chunks = []
    # ... [truncated]
    ```
- **Markdown Headers**: ### Step 5: Index Document Chunks into Chroma DB
  - **Code Cell 5**:
    - *Imports*:     import shutil
    - *Code snippet*:
    ```python
embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
documents = []
for c in chunks:
    documents.append(Document(
        page_content=c["content"],
    # ... [truncated]
    ```
- **Markdown Headers**: ### Step 6: Run Retrieval Evaluation
  - **Code Cell 6**:
    - *Code snippet*:
    ```python
results = []
top_k = 3
print(f"Running retrieval evaluation on {len(eval_dataset)} questions (K={top_k})...\n")
for eval_item in eval_dataset:
    qid = eval_item["question_id"]
    # ... [truncated]
    ```