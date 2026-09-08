import os
import time
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

# Load credentials from .env file immediately
load_dotenv()

from google import genai
from google.genai import types
from google.genai.errors import APIError

from chunker import DocumentChunker, TextChunk
from pdf_extractor import PDFExtractor, ExtractedDocument

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("DocuSummarizer")

# Suppress verbose HTTP client and internal SDK AFC warnings
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("google_genai").setLevel(logging.ERROR)
logging.getLogger("google_genai.models").setLevel(logging.ERROR)


@dataclass
class DocumentSummary:
    document_name: str
    document_type: str
    total_pages: int
    total_chunks: int
    summary_text: str
    chunk_citations: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class DocumentSummarizer:
    """Production-grade document summarization engine supporting structured and narrative syntheses."""

    DEFAULT_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    MAX_RETRIES: int = 4
    RETRY_BASE_DELAY_SEC: float = 2.0
    CHUNK_PACING_DELAY_SEC: float = 1.0

    PROMPT_INVOICE = """You are an expert financial auditor. Analyze the following invoice/receipt document carefully.
Do not include conversational greetings or introductory preamble. Begin directly with the Markdown breakdown.

Provide a clear, structured Markdown breakdown with the following sections:
- **Invoice Overview**: Document title, date, invoice number, PO number, customer ID, vendor, and billed party.
- **Line Items**: A Markdown table with columns: `Description`, `Amount`.
- **Financial Totals**: Subtotal, taxes, discounts, and Final Total Due.
- **Payment Terms & Notes**: Due dates, check details, and special instructions.

Document Content:
{text}
"""

    PROMPT_RESUME = """You are an executive talent recruiter. Analyze the following resume/CV document carefully.
Do not include conversational greetings or introductory preamble. Begin directly with the Markdown breakdown.

Provide a clear, structured Markdown profile with the following sections:
- **Candidate Overview**: Name, contact details, links (GitHub/LinkedIn).
- **Education & Credentials**: Degrees, institutions, graduation dates, and GPA/honors.
- **Core Competencies**: Technical skills, programming languages, platforms, and tools.
- **Projects & Experience**: Key roles, organizations, timelines, and measurable achievements.

Document Content:
{text}
"""

    PROMPT_CHUNK_MAP = """Analyze this section of an academic or technical document.
Source Pages: {start_page} to {end_page}

Provide a dense, high-signal summary of the key mechanisms, design choices, trade-offs, and empirical findings described in this excerpt.
Avoid introductory filler. Cite page numbers where relevant.

Content Excerpt:
{text}
"""

    PROMPT_CHUNK_REDUCE = """You are a research scientist synthesizing an academic paper or technical textbook.
Below are intermediate summaries extracted across different page ranges of the document '{document_name}'.

Synthesize these section summaries into a comprehensive technical brief with the following structure:
1. **Executive Summary**: High-level problem statement and primary contributions.
2. **Key Architectural Concepts & Mechanisms**: Core design decisions, system components, and operating assumptions.
3. **Performance & Key Results**: Benchmark findings, operational advantages, or design trade-offs.
4. **Key Section References**: Summarize page-level progression using the provided page citations.

Intermediate Summaries:
{intermediate_summaries}
"""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY must be provided via argument, .env file, or environment variable.")
        self.client = genai.Client(api_key=key)
        self.model = model or self.DEFAULT_MODEL

    def _call_gemini_with_retry(self, prompt: str) -> str:
        """Executes a Gemini generation call with exponential backoff on rate limits."""
        delay = self.RETRY_BASE_DELAY_SEC
        last_exception: Optional[Exception] = None

        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.2,
                        max_output_tokens=2048,
                    ),
                )
                if response.text:
                    return response.text.strip()
                return ""
            except APIError as e:
                last_exception = e
                logger.warning("Gemini API Error (attempt %d/%d): %s. Retrying in %.1fs...", attempt, self.MAX_RETRIES, e, delay)
                time.sleep(delay)
                delay *= 2
            except Exception as e:
                last_exception = e
                logger.warning("Unexpected error during LLM generation (attempt %d/%d): %s. Retrying in %.1fs...", attempt, self.MAX_RETRIES, e, delay)
                time.sleep(delay)
                delay *= 2

        raise RuntimeError(f"Failed LLM generation after {self.MAX_RETRIES} attempts. Last error: {last_exception}")

    def _classify_document_intent(self, first_chunk_text: str, total_chunks: int) -> str:
        """Determines semantic document type from text patterns and chunk characteristics."""
        lower_sample = first_chunk_text[:1200].lower()

        if total_chunks == 1:
            if any(term in lower_sample for term in ["invoice", "subtotal", "tax exempt", "purchase order", "amount due", "bill to"]):
                return "invoice"
            if any(term in lower_sample for term in ["education", "experience", "gpa", "skills", "curriculum vitae", "resume"]):
                return "resume"

        return "narrative_paper"

    def summarize_document(self, extracted_doc: ExtractedDocument, chunks: List[TextChunk]) -> DocumentSummary:
        """Coordinates adaptive summarization workflows based on document layout and token depth."""
        if not chunks:
            return DocumentSummary(
                document_name=extracted_doc.file_name,
                document_type="empty",
                total_pages=extracted_doc.extracted_pages_count,
                total_chunks=0,
                summary_text="Document contained no extractable text.",
            )

        doc_name = extracted_doc.file_name
        doc_type = self._classify_document_intent(chunks[0].text, len(chunks))
        logger.info("Summarizing '%s' (Type: %s, Chunks: %d)...", doc_name, doc_type, len(chunks))

        # Workflow 1: Atomic Structured Extraction (Invoices / Receipts)
        if doc_type == "invoice":
            prompt = self.PROMPT_INVOICE.format(text=chunks[0].text)
            summary_text = self._call_gemini_with_retry(prompt)
            return DocumentSummary(
                document_name=doc_name,
                document_type=doc_type,
                total_pages=extracted_doc.extracted_pages_count,
                total_chunks=len(chunks),
                summary_text=summary_text,
                chunk_citations=[{"chunk_id": 1, "pages": f"{chunks[0].start_page}-{chunks[0].end_page}"}],
            )

        # Workflow 2: Atomic Structured Extraction (Resumes / Profiles)
        if doc_type == "resume":
            prompt = self.PROMPT_RESUME.format(text=chunks[0].text)
            summary_text = self._call_gemini_with_retry(prompt)
            return DocumentSummary(
                document_name=doc_name,
                document_type=doc_type,
                total_pages=extracted_doc.extracted_pages_count,
                total_chunks=len(chunks),
                summary_text=summary_text,
                chunk_citations=[{"chunk_id": 1, "pages": f"{chunks[0].start_page}-{chunks[0].end_page}"}],
            )

        # Workflow 3: Map-Reduce Semantic Synthesis (Textbooks / Research Papers)
        intermediate_summaries: List[str] = []
        chunk_citations: List[Dict[str, Any]] = []

        for idx, chunk in enumerate(chunks, start=1):
            logger.info("Processing chunk %d/%d (Pages %d-%d)...", idx, len(chunks), chunk.start_page, chunk.end_page)
            map_prompt = self.PROMPT_CHUNK_MAP.format(
                start_page=chunk.start_page,
                end_page=chunk.end_page,
                text=chunk.text,
            )
            chunk_summary = self._call_gemini_with_retry(map_prompt)
            intermediate_summaries.append(f"### Section Summary [Pages {chunk.start_page}-{chunk.end_page}]:\n{chunk_summary}")
            chunk_citations.append({
                "chunk_id": chunk.chunk_id,
                "pages": f"{chunk.start_page}-{chunk.end_page}",
                "tokens": chunk.token_count,
            })
            time.sleep(self.CHUNK_PACING_DELAY_SEC)

        logger.info("Executing reduce synthesis across %d chunk summaries...", len(intermediate_summaries))
        reduce_prompt = self.PROMPT_CHUNK_REDUCE.format(
            document_name=doc_name,
            intermediate_summaries="\n\n".join(intermediate_summaries),
        )
        final_summary = self._call_gemini_with_retry(reduce_prompt)

        return DocumentSummary(
            document_name=doc_name,
            document_type=doc_type,
            total_pages=extracted_doc.extracted_pages_count,
            total_chunks=len(chunks),
            summary_text=final_summary,
            chunk_citations=chunk_citations,
        )


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        target_path = sys.argv[1]
        try:
            # Step 1: Extract Document
            page_limit = 3 if "textbook" in target_path.lower() else None
            extracted = PDFExtractor.extract(target_path, max_pages=page_limit)

            # Step 2: Chunk Document
            chunks = DocumentChunker.chunk_document(extracted, max_tokens=500, overlap_tokens=80)

            # Step 3: Summarize Document
            summarizer = DocumentSummarizer()
            summary = summarizer.summarize_document(extracted, chunks)

            print("\n" + "=" * 80)
            print(f"DOCUMENT SUMMARY: {summary.document_name}")
            print(f"Classification: {summary.document_type.upper()} | Pages: {summary.total_pages} | Chunks: {summary.total_chunks}")
            print("=" * 80 + "\n")
            print(summary.summary_text)
            print("\n" + "=" * 80)
            print("PAGE CITATIONS TRACKED:")
            for cit in summary.chunk_citations:
                print(f" - Chunk #{cit['chunk_id']}: Pages {cit['pages']}")
            print("=" * 80)

        except Exception as err:
            logger.error("Summarization pipeline failed: %s", err)
    else:
        print("Usage: python summarizer.py <path_to_pdf>")