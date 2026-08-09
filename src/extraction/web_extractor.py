import os
import datetime
from pathlib import Path
import yaml
from tavily import TavilyClient
from DrissionPage import ChromiumPage, ChromiumOptions
import html2text

def clean_url_to_filename(url: str) -> str:
    """Converts a URL to a safe, clean filename."""
    safe_name = url.replace("https://", "").replace("http://", "").replace("/", "_").replace(".", "_").replace("?", "_").replace(":", "_")
    return safe_name[:100] + ".md"

def extract_with_drission_page(url: str) -> str:
    """
    Fetches the HTML of a URL using DrissionPage (bypassing Cloudflare)
    and converts it to clean Markdown using html2text.
    """
    print(f"[Fallback] Fetching with DrissionPage (headful/browser mode): {url}")
    co = ChromiumOptions()
    # Using headful mode is highly recommended for bypassing strict Cloudflare Turnstile pages
    co.headless(False) 
    
    page = None
    try:
        page = ChromiumPage(co)
        page.get(url)
        
        # Wait a few seconds for Cloudflare challenge to solve and page to fully load
        page.wait(3, 5)
        
        # Retrieve the page source HTML
        html_content = page.html
        
        # Check if we got the Cloudflare block page instead of the actual content
        if "Just a moment..." in page.title or "security verification" in html_content.lower():
            print("Warning: Cloudflare challenge is still present. Try waiting longer or interacting with the page.")
            return ""
            
        # Convert HTML to clean Markdown
        converter = html2text.HTML2Text()
        converter.ignore_links = False
        converter.ignore_images = True
        converter.ignore_emphasis = False
        converter.body_width = 0 # Disable line wrapping
        
        markdown_text = converter.handle(html_content)
        return markdown_text
        
    except Exception as e:
        print(f"Error during DrissionPage extraction for {url}: {e}")
        return ""
    finally:
        if page:
            page.quit()

def extract_urls(urls, output_dir="data/raw_extracted", depth="basic"):
    """
    Ingests a list of URLs by running Tavily Extract API, and falls back to
    DrissionPage + html2text for any URLs where Tavily was blocked by Cloudflare (raw_content is None).
    """
    if isinstance(urls, str):
        urls = [urls]
        
    tavily_api_key = os.getenv("TAVILY_API_KEY")
    client = None
    if tavily_api_key and "tvly-" in tavily_api_key:
        client = TavilyClient(api_key=tavily_api_key)
    
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    saved_files = []
    
    for url in urls:
        raw_content = None
        source_method = "tavily_extract_api"
        
        # 1. Attempt extraction via Tavily
        if client:
            print(f"Requesting extraction via Tavily: {url}")
            try:
                tavily_res = client.extract(urls=[url], extract_depth=depth)
                results = tavily_res.get("results", [])
                if results and results[0].get("raw_content"):
                    raw_content = results[0].get("raw_content")
                    print("Successfully extracted via Tavily.")
            except Exception as e:
                print(f"Tavily extract failed for {url}: {e}")
        
        # 2. Fall back to DrissionPage if Tavily returned nothing or failed
        if not raw_content:
            raw_content = extract_with_drission_page(url)
            source_method = "drission_page_fallback"
            
        if not raw_content:
            print(f"Failed to extract content for {url} using both methods.")
            continue
            
        # 3. Save to Markdown with YAML frontmatter
        filename = clean_url_to_filename(url)
        file_path = out_path / filename
        
        metadata = {
            "url": url,
            "extracted_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "source": source_method
        }
        
        frontmatter = yaml.dump(metadata, sort_keys=False)
        full_text = f"---\n{frontmatter}---\n\n{raw_content}"
        
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(full_text)
            
        print(f"Saved clean content: {file_path.resolve()}\n")
        saved_files.append(str(file_path.resolve()))
        
    return saved_files
