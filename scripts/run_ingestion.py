import os

# Force offline mode for Hugging Face before any other packages are imported
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import sys
import argparse
import json
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.extraction.web_extractor import extract_urls
from src.extraction.parser import parse_markdown_to_sections
from src.vector.vector_store_manager import VectorStoreManager

# Load dotenv if available
try:
    from dotenv import load_dotenv

    load_dotenv(dotenv_path=PROJECT_ROOT / ".env")
except ImportError:
    pass

# Default character list from Shiny Colors units (to expand the data easily)
DEFAULT_CHARACTERS = [
    "Mano Sakuragi",
    "Hiori Kazano",
    "Meguru Hachimiya",
    "Kiriko Yukoku",
    "Mamimi Tanaka",
    "Kogane Tsukioka",
    "Sakuya Shirase",
    "Yuika Mitsumine",
    "Chiyoko Sonoda",
    "Rinze Morino",
    "Kaho Komiya",
    "Natsuha Arisugawa",
    "Juri Saijo",
    "Tenka Osaki",
    "Chiyuki Kuwayama",
    "Amana Osaki",
    "Fuyuko Mayuzumi",
    "Asahi Serizawa",
    "Mei Izumi",
    "Toru Asakura",
    "Madoka Higuchi",
    "Koito Fukumaru",
    "Hinana Ichikawa",
    "Nichika Nanakusa",
    "Mikoto Aketa",
    "Hana Suzuki",
    "Luca Ikaruga",
    "Haruki Ikuta",
]


EXCLUDED_SECTIONS = {
    "Contents",
    "Cards",
    "Character Gallery",
    "Game Discography",
    "Song Discography",
}


def main():
    parser = argparse.ArgumentParser(
        description="Run the extraction, parsing, and vector database indexing pipeline."
    )
    parser.add_argument(
        "--characters",
        type=str,
        help="Comma-separated list of character names to ingest. If omitted, uses default list.",
    )
    parser.add_argument(
        "--clear-db",
        action="store_true",
        help="Clear existing Vector Database before indexing.",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default="extract,parse,index",
        help="Comma-separated list of pipeline tasks to run: extract, parse, index (default: extract,parse,index)",
    )
    args = parser.parse_args()

    # Parse selected tasks
    tasks = [t.strip().lower() for t in args.tasks.split(",") if t.strip()]
    valid_tasks = {"extract", "parse", "index"}
    invalid_tasks = set(tasks) - valid_tasks
    if invalid_tasks:
        print(
            f"Error: Invalid tasks specified: {invalid_tasks}. Valid tasks are: {valid_tasks}"
        )
        sys.exit(1)

    raw_data_dir = PROJECT_ROOT / "notebooks" / "data" / "raw_extracted"
    processed_dir = PROJECT_ROOT / "notebooks" / "data" / "processed"
    chunks_file = processed_dir / "chunks.jsonl"
    chroma_db_dir = PROJECT_ROOT / "notebooks" / "data" / "chroma_db"

    # Step 1: Extract
    if "extract" in tasks:
        # Determine character names
        if args.characters:
            character_names = [
                name.strip() for name in args.characters.split(",") if name.strip()
            ]
        else:
            character_names = DEFAULT_CHARACTERS
            print(
                f"No characters specified. Using default list ({len(character_names)} characters)."
            )

        urls = []
        for name in character_names:
            formatted_name = name.replace(" ", "_")
            url = f"https://project-imas.wiki/{formatted_name}"
            urls.append(url)

        print("\n--- Step 1: Extracting Content from URLs ---")
        raw_data_dir.mkdir(parents=True, exist_ok=True)
        extracted_files = extract_urls(
            urls, output_dir=str(raw_data_dir), depth="basic"
        )
        print(f"Extracted {len(extracted_files)} files.")
    else:
        print("\n--- Step 1: Extracting skipped ---")

    # Step 2: Parse and Chunk
    all_chunks = []
    if "parse" in tasks:
        print("\n--- Step 2: Parsing Markdown and Generating Chunks ---")
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

        markdown_files = sorted(list(raw_data_dir.glob("*.md")))
        print(f"Parsing {len(markdown_files)} markdown files in {raw_data_dir}...")

        for file_path in markdown_files:
            frontmatter, sections = parse_markdown_to_sections(
                file_path, excluded_sections=EXCLUDED_SECTIONS
            )

            section_count = 0
            for sec in sections:
                header_path = sec["header_path"]
                text_body = sec["text"]

                sub_chunks = text_splitter.split_text(text_body)
                for chunk_idx, chunk_text in enumerate(sub_chunks):
                    chunk_metadata = {
                        "source_file": file_path.name,
                        **frontmatter,
                        **header_path,
                        "chunk_index": chunk_idx,
                    }
                    all_chunks.append(
                        {"content": chunk_text.strip(), "metadata": chunk_metadata}
                    )
                section_count += 1

            print(
                f"  - Parsed {file_path.name}: {section_count} sections processed (Cumulative chunks: {len(all_chunks)})"
            )

        # Save chunks to jsonl
        processed_dir.mkdir(parents=True, exist_ok=True)
        with open(chunks_file, "w", encoding="utf-8") as f:
            for chunk in all_chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

        print(f"Saved total of {len(all_chunks)} chunks to {chunks_file.resolve()}")
    else:
        print("\n--- Step 2: Parsing skipped ---")

    # Step 3: Vector DB Indexing
    if "index" in tasks:
        print("\n--- Step 3: Indexing Chunks to Vector DB ---")

        # Load from file if skipped Step 2
        if not all_chunks:
            if not chunks_file.exists():
                print(f"Error: {chunks_file} does not exist. Run parsing task first.")
                sys.exit(1)
            print(f"Loading existing chunks from {chunks_file}...")
            with open(chunks_file, "r", encoding="utf-8") as f:
                for line in f:
                    all_chunks.append(json.loads(line))

        if args.clear_db and chroma_db_dir.exists():
            print("Clearing existing Vector DB directory for a fresh rebuild...")
            import shutil

            try:
                shutil.rmtree(chroma_db_dir)
            except Exception as e:
                print(f"Warning: Could not clear Vector DB directory: {e}")

        # Initialize VectorStoreManager and run indexing
        v_manager = VectorStoreManager(db_dir=str(chroma_db_dir))

        # We inject a unique chunk_id to match vector_and_eval_poc workflow
        indexed_chunks = []
        for idx, c in enumerate(all_chunks):
            # Ensure chunk_id exists
            chunk_id = f"chunk_{idx}"
            if "metadata" not in c:
                c["metadata"] = {}
            c["metadata"]["chunk_id"] = chunk_id
            indexed_chunks.append(c)

        v_manager.index_chunks(indexed_chunks, clear_existing=False)
        print("\nIngestion and Vector Indexing complete!")
    else:
        print("\n--- Step 3: Indexing skipped ---")


if __name__ == "__main__":
    main()
