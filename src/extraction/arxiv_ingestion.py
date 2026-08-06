import arxiv
import os
import logging
from typing import List

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def fetch_arxiv_papers(query: str, max_results: int = 5, output_dir: str = "data/") -> List[str]:
    """
    Fetches arXiv papers based on a search query and downloads the PDFs to a local directory for caching.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    client = arxiv.Client()
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending
    )
    
    downloaded_files = []
    
    for result in client.results(search):
        filename = f"{result.get_short_id()}.pdf"
        pdf_path = os.path.join(output_dir, filename)
        
        if not os.path.exists(pdf_path):
            logger.info(f"Downloading: {result.title} -> {pdf_path}")
            try:
                import urllib.request
                urllib.request.urlretrieve(result.pdf_url, pdf_path)
            except Exception as e:
                logger.error(f"Failed to download {result.title}: {e}")
        else:
            logger.info(f"Cache hit: {pdf_path} already exists. Skipping download.")
            
        downloaded_files.append(pdf_path)
        
    return downloaded_files

if __name__ == "__main__":
    # Test the ingestion by downloading 5 recent AI Agent papers
    fetch_arxiv_papers(query='all:"LLM Agent" OR all:"AI Agent"', max_results=5)
