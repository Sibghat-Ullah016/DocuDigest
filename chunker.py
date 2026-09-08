import re
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("DocuChunker")


@dataclass
class TextChunk:
    chunk_id: int
    text: str
    token_count: int
    char_count: int
    start_page: int
    end_page: int
    document_name: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SemanticUnit:
    page_number: int
    text: str
    token_count: int


class DocumentChunker:
    """Production-grade semantic text chunker with unit-level page tracking and adaptive token boundaries."""

    DEFAULT_MAX_TOKENS: int = 1000
    DEFAULT_OVERLAP_TOKENS: int = 150

    @classmethod
    def estimate_tokens(cls, text: str) -> int:
        """
        Calculates token count using standard whitespace and punctuation boundaries.
        Significantly more accurate than raw character length division.
        """
        if not text:
            return 0
        tokens = re.findall(r"\w+|[^\w\s]", text, re.UNICODE)
        return max(1, len(tokens))

    @classmethod
    def _parse_pages_from_xml(cls, full_text: str) -> List[Dict[str, Any]]:
        """Parses extracted document string containing <page number="X">...</page> tags."""
        page_pattern = re.compile(r'<page number="(\d+)">\n?(.*?)\n?</page>', re.DOTALL)
        matches = page_pattern.findall(full_text)

        parsed_pages: List[Dict[str, Any]] = []
        if matches:
            for page_num_str, page_content in matches:
                content = page_content.strip()
                if content:
                    parsed_pages.append({
                        "page_number": int(page_num_str),
                        "content": content
                    })
        else:
            # Fallback if text lacked page wrappers
            cleaned = full_text.strip()
            if cleaned:
                parsed_pages.append({
                    "page_number": 1,
                    "content": cleaned
                })

        return parsed_pages

    @classmethod
    def _split_into_semantic_units(cls, page_number: int, text: str, max_unit_tokens: int = 250) -> List[SemanticUnit]:
        """
        Recursively splits text into paragraphs and sentences.
        Preserves the source page number on every unit.
        """
        raw_paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        units: List[SemanticUnit] = []

        for p in raw_paragraphs:
            p_tokens = cls.estimate_tokens(p)
            if p_tokens <= max_unit_tokens:
                units.append(SemanticUnit(page_number=page_number, text=p, token_count=p_tokens))
            else:
                # Sub-split long paragraphs by sentence boundaries
                sentences = re.split(r"(?<=[.?!])\s+", p)
                for s in sentences:
                    s_clean = s.strip()
                    if not s_clean:
                        continue
                    s_tokens = cls.estimate_tokens(s_clean)
                    if s_tokens <= max_unit_tokens:
                        units.append(SemanticUnit(page_number=page_number, text=s_clean, token_count=s_tokens))
                    else:
                        # Fallback for massive unbroken strings
                        words = s_clean.split()
                        buffer: List[str] = []
                        for w in words:
                            buffer.append(w)
                            if len(buffer) >= max_unit_tokens:
                                piece = " ".join(buffer)
                                units.append(SemanticUnit(page_number=page_number, text=piece, token_count=cls.estimate_tokens(piece)))
                                buffer = []
                        if buffer:
                            piece = " ".join(buffer)
                            units.append(SemanticUnit(page_number=page_number, text=piece, token_count=cls.estimate_tokens(piece)))

        return units

    @classmethod
    def chunk_document(
        cls,
        extracted_doc: Any,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
    ) -> List[TextChunk]:
        """
        Converts an ExtractedDocument into citation-ready TextChunks.
        - Preserves short/tabular formats (Invoices, Resumes) as single atomic chunks without markup artifacts.
        - Employs rolling semantic windowing with exact page attribution for long texts.
        """
        full_text = getattr(extracted_doc, "full_text", "")
        doc_name = getattr(extracted_doc, "file_name", "document.pdf")
        total_pages = getattr(extracted_doc, "extracted_pages_count", 1)

        if not full_text.strip():
            logger.warning("Empty document text received for '%s'.", doc_name)
            return []

        pages = cls._parse_pages_from_xml(full_text)
        if not pages:
            return []

        # Reconstruct clean text without XML page wrappers
        clean_full_text = "\n\n".join([p["content"] for p in pages])
        total_estimated_tokens = cls.estimate_tokens(clean_full_text)

        # Strategy 1: Atomic Chunking for short documents (Invoices, Resumes, Single Sheets)
        if total_pages <= 2 and total_estimated_tokens <= int(max_tokens * 1.5):
            logger.info("Preserving '%s' as single atomic chunk (%d tokens).", doc_name, total_estimated_tokens)
            return [
                TextChunk(
                    chunk_id=1,
                    text=clean_full_text,
                    token_count=total_estimated_tokens,
                    char_count=len(clean_full_text),
                    start_page=pages[0]["page_number"],
                    end_page=pages[-1]["page_number"],
                    document_name=doc_name,
                    metadata={"document_type": "atomic_short"},
                )
            ]

        # Collect all semantic units with source page tracking
        all_units: List[SemanticUnit] = []
        for p in pages:
            all_units.extend(cls._split_into_semantic_units(p["page_number"], p["content"]))

        if not all_units:
            return []

        # Strategy 2: Sliding Window with Accurate Page Citations
        chunks: List[TextChunk] = []
        current_units: List[SemanticUnit] = []
        current_token_count = 0
        chunk_counter = 1

        for unit in all_units:
            if current_token_count + unit.token_count > max_tokens and current_units:
                # Flush active chunk
                chunk_text = "\n\n".join([u.text for u in current_units])
                chunks.append(
                    TextChunk(
                        chunk_id=chunk_counter,
                        text=chunk_text,
                        token_count=current_token_count,
                        char_count=len(chunk_text),
                        start_page=current_units[0].page_number,
                        end_page=current_units[-1].page_number,
                        document_name=doc_name,
                        metadata={"document_type": "sliding_window"},
                    )
                )
                chunk_counter += 1

                # Calculate overlap units from tail
                overlap_units: List[SemanticUnit] = []
                accumulated_overlap = 0
                for u in reversed(current_units):
                    if accumulated_overlap + u.token_count <= overlap_tokens:
                        overlap_units.insert(0, u)
                        accumulated_overlap += u.token_count
                    else:
                        break

                current_units = overlap_units + [unit]
                current_token_count = accumulated_overlap + unit.token_count
            else:
                current_units.append(unit)
                current_token_count += unit.token_count

        # Flush final remaining units
        if current_units:
            chunk_text = "\n\n".join([u.text for u in current_units])
            chunks.append(
                TextChunk(
                    chunk_id=chunk_counter,
                    text=chunk_text,
                    token_count=current_token_count,
                    char_count=len(chunk_text),
                    start_page=current_units[0].page_number,
                    end_page=current_units[-1].page_number,
                    document_name=doc_name,
                    metadata={"document_type": "sliding_window"},
                )
            )

        logger.info("Generated %d semantic chunks for '%s'.", len(chunks), doc_name)
        return chunks


if __name__ == "__main__":
    import sys
    from pdf_extractor import PDFExtractor

    if len(sys.argv) > 1:
        target_path = sys.argv[1]
        try:
            extracted = PDFExtractor.extract(target_path, max_pages=3 if "textbook" in target_path.lower() else None)
            doc_chunks = DocumentChunker.chunk_document(extracted, max_tokens=500, overlap_tokens=80)

            print(f"\nDocument: {extracted.file_name}")
            print(f"Total Pages Processed: {extracted.extracted_pages_count}")
            print(f"Total Chunks Generated: {len(doc_chunks)}\n")

            for c in doc_chunks:
                print(f"--- [Chunk #{c.chunk_id} | Pages {c.start_page}-{c.end_page} | ~{c.token_count} Tokens | Type: {c.metadata.get('document_type')}] ---")
                preview = c.text[:180].replace("\n", " ")
                print(f"Text Preview: {preview}...\n")
        except Exception as err:
            logger.error("Chunking verification failed: %s", err)
    else:
        print("Usage: python chunker.py <path_to_pdf>")