import os
# Force offline mode for Hugging Face to avoid connection closed errors on Windows
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from pathlib import Path
from typing import List, Dict, Any
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

class VectorStoreManager:
    """
    VectorStoreManager handles document embedding indexing and retrieval using Chroma DB.
    It encapsulates the configuration and provides simplified interfaces to:
    1. Initialize the vector store using HuggingFace BAAI/bge-m3 embeddings.
    2. Index/upsert document chunks with metadata.
    3. Perform similarity searches.
    """
    def __init__(self, db_dir: str, embedding_model_name: str = "BAAI/bge-m3"):
        """
        Initializes the VectorStoreManager.
        
        Args:
            db_dir (str): The persistent directory path for Chroma DB.
            embedding_model_name (str): Hugging Face model name for embeddings.
        """
        self.db_dir = Path(db_dir)
        self.embedding_model_name = embedding_model_name
        
        # Initialize local embeddings
        print(f"Loading embedding model: {self.embedding_model_name}...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.embedding_model_name,
            model_kwargs={"local_files_only": True}
        )
        
        # Initialize Chroma DB
        self.vector_store = None
        self._load_vector_store()
        
    def _load_vector_store(self):
        """Loads or creates the Chroma vector store."""
        self.db_dir.parent.mkdir(parents=True, exist_ok=True)
        self.vector_store = Chroma(
            persist_directory=str(self.db_dir.resolve()),
            embedding_function=self.embeddings
        )
        print(f"Chroma DB loaded from/initialized at: {self.db_dir.resolve()}")
        
    def index_chunks(self, chunks: List[Dict[str, Any]], clear_existing: bool = False) -> None:
        """
        Converts chunk dicts to LangChain Document objects and indexes them in Chroma.
        
        Args:
            chunks (list of dicts): Chunks containing 'content' and 'metadata'.
            clear_existing (bool): If True, deletes existing DB directory before indexing.
        """
        if clear_existing:
            print("Clearing existing vector store directory for a fresh rebuild...")
            self.vector_store = None
            if self.db_dir.exists():
                import shutil
                shutil.rmtree(self.db_dir)
            self._load_vector_store()
            
        documents = []
        for c in chunks:
            documents.append(Document(
                page_content=c["content"],
                metadata=c["metadata"]
            ))
            
        if documents:
            print(f"Indexing {len(documents)} document chunks into Chroma DB...")
            self.vector_store.add_documents(documents)
            print("Successfully indexed chunks!")
        else:
            print("No chunks provided to index.")
            
    def similarity_search(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        """
        Queries the vector database for similar document chunks.
        
        Args:
            query (str): The search query.
            k (int): Number of top results to retrieve.
            
        Returns:
            list of dicts: List of matched documents with metadata and content.
        """
        results = self.vector_store.similarity_search_with_score(query, k=k)
        formatted_results = []
        
        for doc, score in results:
            formatted_results.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": float(score)  # Lower is more similar (L2 distance in Chroma)
            })
            
        return formatted_results
