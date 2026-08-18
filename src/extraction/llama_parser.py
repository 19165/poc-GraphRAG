import hashlib
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional
import pypdf
try:
    import pymupdf
except ImportError:
    pymupdf = None

from src.extraction.schema import DoCoChunk, DoCoSection, DoCoChapter, DoCoDocument
from src.config.logger import logger


class BaseDocumentParser(ABC):
    """Abstract Base Class for Document Parsers adhering to Open/Closed Principle."""

    @abstractmethod
    def parse_pdf(self, pdf_path: Path, doc_id: str, title: Optional[str] = None) -> DoCoDocument:
        """Parses a PDF file into a structured DoCoDocument tree."""
        pass


class LlamaParseDocumentParser(BaseDocumentParser):
    """
    Parser for PDF Textbooks using LlamaParse Cloud API with local PyMuPDF fallback.
    Extracts hierarchical DoCo structure (Document -> Chapter -> Section -> Chunk).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ):
        self.api_key = api_key
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def parse_pdf(self, pdf_path: Path, doc_id: str, title: Optional[str] = None) -> DoCoDocument:
        """
        Parses a PDF into DoCoDocument. Tries LlamaParse first if API key is set,
        otherwise uses local layout parsing.
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found at: {pdf_path}")

        doc_title = title or pdf_path.stem.replace("_", " ").replace("-", " ").title()

        # Check if LlamaParse is available and key is configured
        if self.api_key and not self.api_key.startswith("llx-xxxx"):
            try:
                return self._parse_with_llamaparse(pdf_path, doc_id, doc_title)
            except Exception as e:
                logger.warning(f"⚠️ [LlamaParse] Cloud parsing failed: {e}. Falling back to local layout parser...")

        return self._parse_with_local(pdf_path, doc_id, doc_title)

    def _parse_with_llamaparse(self, pdf_path: Path, doc_id: str, doc_title: str) -> DoCoDocument:
        """Parses PDF via LlamaParse SDK."""
        from llama_parse import LlamaParse

        parser = LlamaParse(
            api_key=self.api_key,
            result_type="markdown",
            verbose=True,
            language="en",
        )
        documents = parser.load_data(str(pdf_path))
        markdown_text = "\n\n".join([doc.text for doc in documents])
        return self._markdown_to_doco(markdown_text, doc_id, doc_title)

    def _parse_with_local(self, pdf_path: Path, doc_id: str, doc_title: str) -> DoCoDocument:
        """Local layout parser using PyMuPDF / pypdf to extract pages and build markdown."""
        markdown_pages = []
        
        if pymupdf:
            doc = pymupdf.open(str(pdf_path))
            for page_idx, page in enumerate(doc):
                text = page.get_text("text")
                markdown_pages.append(f"<!-- Page {page_idx + 1} -->\n" + text)
        else:
            reader = pypdf.PdfReader(str(pdf_path))
            for page_idx, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                markdown_pages.append(f"<!-- Page {page_idx + 1} -->\n" + text)

        full_text = "\n\n".join(markdown_pages)
        return self._markdown_to_doco(full_text, doc_id, doc_title)

    def _markdown_to_doco(self, markdown_text: str, doc_id: str, doc_title: str) -> DoCoDocument:
        """Converts Markdown text with headings (#, ##, ###) into structured DoCoDocument."""
        lines = markdown_text.splitlines()
        
        chapters: List[DoCoChapter] = []
        current_chapter: Optional[DoCoChapter] = None
        current_section: Optional[DoCoSection] = None
        current_page = 1
        current_text_buffer: List[str] = []

        def flush_buffer_to_chunks(section: DoCoSection, chapter_id: str, chap_title: str):
            if not current_text_buffer:
                return
            combined_text = "\n".join(current_text_buffer).strip()
            current_text_buffer.clear()
            if not combined_text:
                return

            paragraphs = re.split(r"\n\s*\n", combined_text)
            for p_idx, para in enumerate(paragraphs):
                para_clean = para.strip()
                if not para_clean or len(para_clean) < 20:
                    continue

                chunk_idx = len(section.chunks)
                chunk_id = f"{section.id}_k{chunk_idx}"
                content_hash = hashlib.sha256(para_clean.encode("utf-8")).hexdigest()[:16]
                token_count = len(para_clean.split())

                chunk = DoCoChunk(
                    id=chunk_id,
                    document_id=doc_id,
                    chapter_id=chapter_id,
                    section_id=section.id,
                    chapter_title=chap_title,
                    section_title=section.title,
                    page_number=current_page,
                    content=para_clean,
                    token_count=token_count,
                    content_hash=content_hash,
                )
                section.chunks.append(chunk)

        chapter_counter = 0
        section_counter = 0

        for line in lines:
            # Check page comments
            page_match = re.match(r"<!--\s*Page\s+(\d+)\s*-->", line, re.IGNORECASE)
            if page_match:
                current_page = int(page_match.group(1))
                continue

            # Heading 1 -> Chapter
            if line.startswith("# ") and not line.startswith("## "):
                chap_title = line[2:].strip()
                chapter_counter += 1
                section_counter = 0

                if current_section and current_chapter:
                    flush_buffer_to_chunks(current_section, current_chapter.id, current_chapter.title)

                chap_id = f"{doc_id}_c{chapter_counter}"
                current_chapter = DoCoChapter(
                    id=chap_id,
                    document_id=doc_id,
                    chapter_number=chapter_counter,
                    title=chap_title,
                    sections=[],
                )
                chapters.append(current_chapter)

                # Create default intro section for chapter
                sec_id = f"{chap_id}_s0"
                current_section = DoCoSection(
                    id=sec_id,
                    chapter_id=chap_id,
                    title=f"Introduction to {chap_title}",
                    section_number="0",
                    level=1,
                    chunks=[],
                )
                current_chapter.sections.append(current_section)
                continue

            # Heading 2 or 3 -> Section
            if line.startswith("## ") or line.startswith("### "):
                level = 2 if line.startswith("## ") else 3
                sec_title = line.lstrip("#").strip()
                section_counter += 1

                if not current_chapter:
                    chapter_counter += 1
                    chap_id = f"{doc_id}_c{chapter_counter}"
                    current_chapter = DoCoChapter(
                        id=chap_id,
                        document_id=doc_id,
                        chapter_number=chapter_counter,
                        title=doc_title,
                        sections=[],
                    )
                    chapters.append(current_chapter)

                if current_section:
                    flush_buffer_to_chunks(current_section, current_chapter.id, current_chapter.title)

                sec_id = f"{current_chapter.id}_s{section_counter}"
                current_section = DoCoSection(
                    id=sec_id,
                    chapter_id=current_chapter.id,
                    title=sec_title,
                    section_number=str(section_counter),
                    level=level,
                    chunks=[],
                )
                current_chapter.sections.append(current_section)
                continue

            # Regular text line
            current_text_buffer.append(line)

        # Flush final buffer
        if current_chapter and current_section:
            flush_buffer_to_chunks(current_section, current_chapter.id, current_chapter.title)
        elif not chapters and current_text_buffer:
            # Fallback if no markdown headers were found in the document
            chapter_counter = 1
            chap_id = f"{doc_id}_c1"
            sec_id = f"{chap_id}_s1"
            sec = DoCoSection(id=sec_id, chapter_id=chap_id, title="Main Content", level=1, chunks=[])
            chap = DoCoChapter(id=chap_id, document_id=doc_id, chapter_number=1, title=doc_title, sections=[sec])
            chapters.append(chap)
            flush_buffer_to_chunks(sec, chap_id, doc_title)

        doc = DoCoDocument(
            id=doc_id,
            title=doc_title,
            chapters=chapters,
        )

        # Link sequential chunks (NEXT_CHUNK)
        all_chunks = doc.get_all_chunks()
        for idx in range(len(all_chunks) - 1):
            all_chunks[idx].next_chunk_id = all_chunks[idx + 1].id

        return doc
