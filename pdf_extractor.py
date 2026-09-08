import os
import re
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
import pymupdf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("PDFExtractor")


@dataclass
class ExtractedPage:
    page_number: int  # 1-indexed
    cleaned_text: str
    character_count: int
    is_scanned_or_empty: bool


@dataclass
class ExtractedDocument:
    file_path: str
    file_name: str
    total_pages: int
    extracted_pages_count: int
    scanned_pages_count: int
    metadata: Dict[str, Any]
    pages: List[ExtractedPage] = field(default_factory=list)
    full_text: str = ""
    is_fully_scanned: bool = False


@dataclass
class TextBlock:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str


@dataclass
class WordBox:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str


class PDFExtractor:
    """Enterprise-grade PDF ingestion engine with document-adaptive layout parsing."""

    PAGE_SCANNED_THRESHOLD_CHARS: int = 40
    HEADER_SCAN_BUFFER_BYTES: int = 1024
    PDF_MAGIC_BYTES: bytes = b"%PDF-"

    @classmethod
    def _clean_extracted_text(cls, text: str) -> str:
        """
        Cleans and sanitizes raw text:
        - Resolves genuine hyphenation breaks.
        - Decomposes typographic ligatures.
        - Strips zero-width and non-printable control characters.
        - Preserves semantic line indents while collapsing wide internal gutters.
        """
        if not text:
            return ""

        # Remove zero-width spaces, null bytes, and non-printable control chars (keep \n, \t)
        cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200d\ufeff]", "", text)

        # Normalize line endings
        cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

        # Decompose typographic ligatures
        cleaned = (
            cleaned.replace("ﬁ", "fi")
            .replace("ﬂ", "fl")
            .replace("ﬀ", "ff")
            .replace("ﬃ", "ffi")
            .replace("ﬄ", "ffl")
        )

        # Resolve genuine hyphenated word breaks at line ends
        cleaned = re.sub(r"([a-zA-Z]{2,})-\n\s*([a-zA-Z]{2,})", r"\1\2", cleaned)

        # Process lines: preserve leading indentations (max 4), collapse internal wide whitespace
        processed_lines: List[str] = []
        for line in cleaned.split("\n"):
            r_stripped = line.rstrip()
            if not r_stripped.strip():
                processed_lines.append("")
                continue

            leading_spaces = len(r_stripped) - len(r_stripped.lstrip())
            capped_leading = min(leading_spaces, 4) * " "
            content = r_stripped.lstrip()

            # Pure ASCII replacement: collapse 3+ whitespace to exactly 2 ASCII spaces (0x20 0x20)
            normalized_content = re.sub(r"(?<=\S)[ \t]{3,}(?=\S)", "  ", content)
            processed_lines.append(capped_leading + normalized_content)

        cleaned = "\n".join(processed_lines)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    @classmethod
    def _extract_page_content(cls, page: pymupdf.Page) -> str:
        """
        Adaptively extracts page content:
        - Dense Multi-Paragraph Academic Papers: Uses Vertical Multi-Column Segregation.
        - Invoices, Receipts, Resumes, and Forms: Uses Row-Preserving Natural Reading Alignment.
        """
        raw_blocks: Any = page.get_text("blocks")
        text_blocks: List[TextBlock] = []

        if isinstance(raw_blocks, list):
            for b in raw_blocks:
                if isinstance(b, (list, tuple)) and len(b) >= 7 and int(b[6]) == 0:
                    content = str(b[4]).strip()
                    if content:
                        text_blocks.append(
                            TextBlock(
                                x0=float(b[0]),
                                y0=float(b[1]),
                                x1=float(b[2]),
                                y1=float(b[3]),
                                text=content,
                            )
                        )

        if not text_blocks:
            return ""

        page_width = float(page.rect.width)
        mid_x = page_width / 2.0

        # Segregate blocks based on horizontal positioning
        left_blocks = [b for b in text_blocks if b.x1 <= (mid_x + 25.0)]
        right_blocks = [b for b in text_blocks if b.x0 >= (mid_x - 25.0)]

        # Determine if this page represents an Academic Multi-Column Paper
        def calculate_narrative_density(blocks: List[TextBlock]) -> Tuple[int, int]:
            word_count = sum(len(b.text.split()) for b in blocks)
            multiline_blocks = sum(1 for b in blocks if len(b.text.split("\n")) >= 4)
            return word_count, multiline_blocks

        left_words, left_paragraphs = calculate_narrative_density(left_blocks)
        right_words, right_paragraphs = calculate_narrative_density(right_blocks)

        is_academic_dual_column = (
            len(left_blocks) >= 2
            and len(right_blocks) >= 2
            and left_words > 120
            and right_words > 120
            and left_paragraphs >= 2
            and right_paragraphs >= 2
        )

        def format_narrative_block(b: TextBlock) -> str:
            lines = [ln.strip() for ln in b.text.split("\n") if ln.strip()]
            unwrapped: List[str] = []
            for ln in lines:
                is_bullet = bool(re.match(r"^([•\-\*]|\d+[\.\)])\s+", ln))
                if unwrapped and not is_bullet and not unwrapped[-1].endswith(":") and len(unwrapped[-1]) > 35:
                    unwrapped[-1] += f" {ln}"
                else:
                    unwrapped.append(ln)
            return "\n".join(unwrapped)

        if is_academic_dual_column:
            # Multi-column paper: Top Spanning -> Column 1 -> Column 2 -> Bottom Spanning
            spanning_blocks = [b for b in text_blocks if b.x0 < (mid_x - 25.0) and b.x1 > (mid_x + 25.0)]
            col_min_y = min([b.y0 for b in (left_blocks + right_blocks)], default=0.0)

            top_spanning = [b for b in spanning_blocks if b.y0 < (col_min_y + 100.0)]
            bottom_spanning = [b for b in spanning_blocks if b not in top_spanning]

            top_spanning.sort(key=lambda b: b.y0)
            left_blocks.sort(key=lambda b: b.y0)
            right_blocks.sort(key=lambda b: b.y0)
            bottom_spanning.sort(key=lambda b: b.y0)

            ordered = top_spanning + left_blocks + right_blocks + bottom_spanning
            formatted_chunks = [formatted for b in ordered if (formatted := format_narrative_block(b))]
            return "\n\n".join(formatted_chunks)
        else:
            # Extract raw words with coordinates safely
            raw_words: Any = page.get_text("words")
            word_list: List[WordBox] = []

            if isinstance(raw_words, list):
                for w in raw_words:
                    if isinstance(w, (list, tuple)) and len(w) >= 5:
                        w_text = str(w[4]).strip()
                        if w_text:
                            word_list.append(
                                WordBox(
                                    x0=float(w[0]),
                                    y0=float(w[1]),
                                    x1=float(w[2]),
                                    y1=float(w[3]),
                                    text=w_text,
                                )
                            )

            if not word_list:
                text_blocks.sort(key=lambda b: (round(b.y0 / 4.0) * 4.0, b.x0))
                return "\n\n".join([b.text.strip() for b in text_blocks if b.text.strip()])

            # Sort words top-to-bottom by vertical bands, then left-to-right
            word_list.sort(key=lambda wb: (round(wb.y0 / 3.0) * 3.0, wb.x0))

            lines: List[str] = []
            current_y: Optional[float] = None
            current_line_tokens: List[Tuple[float, str]] = []

            for wb in word_list:
                if current_y is None or abs(wb.y0 - current_y) <= 3.5:
                    current_line_tokens.append((wb.x0, wb.text))
                    if current_y is None:
                        current_y = wb.y0
                else:
                    # Flush previous row
                    current_line_tokens.sort(key=lambda t: t[0])
                    row_str = ""
                    last_x = None
                    for x, token in current_line_tokens:
                        if last_x is not None and (x - last_x) > 12.0:
                            row_str += "    " + token
                        elif last_x is not None:
                            row_str += " " + token
                        else:
                            row_str = token
                        last_x = x + (len(token) * 5.0)

                    if row_str.strip():
                        lines.append(row_str)

                    current_line_tokens = [(wb.x0, wb.text)]
                    current_y = wb.y0

            if current_line_tokens:
                current_line_tokens.sort(key=lambda t: t[0])
                row_str = ""
                last_x = None
                for x, token in current_line_tokens:
                    if last_x is not None and (x - last_x) > 12.0:
                        row_str += "    " + token
                    elif last_x is not None:
                        row_str += " " + token
                    else:
                        row_str = token
                    last_x = x + (len(token) * 5.0)

                if row_str.strip():
                    lines.append(row_str)

            return "\n".join(lines)

    @classmethod
    def _validate_file(cls, file_path: str) -> None:
        """Validates file existence, non-zero size, and PDF magic bytes."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Target PDF not found: {file_path}")

        file_size = os.path.getsize(file_path)
        if file_size == 0:
            raise ValueError(f"Target file is 0 bytes (empty file): {file_path}")

        with open(file_path, "rb") as f:
            header_sample = f.read(cls.HEADER_SCAN_BUFFER_BYTES)
            if cls.PDF_MAGIC_BYTES not in header_sample:
                raise ValueError(
                    f"Invalid PDF header in '{os.path.basename(file_path)}'. "
                    f"Identifier %PDF- missing in first {cls.HEADER_SCAN_BUFFER_BYTES} bytes."
                )

    @classmethod
    def extract(cls, file_path: str, max_pages: Optional[int] = None) -> ExtractedDocument:
        """Parses a PDF document with strict resource cleanup and adaptive layout extraction."""
        cls._validate_file(file_path)
        file_name = os.path.basename(file_path)

        try:
            doc = pymupdf.open(file_path)
        except Exception as err:
            raise RuntimeError(f"Failed to open PDF document '{file_name}': {err}") from err

        try:
            if doc.is_encrypted:
                if not doc.authenticate(""):
                    raise PermissionError(f"PDF '{file_name}' is password-protected and requires credentials.")
                logger.info("PDF '%s' decrypted successfully with default credentials.", file_name)

            total_pages = doc.page_count
            if total_pages == 0:
                raise ValueError(f"PDF '{file_name}' contains zero pages.")

            pages_to_process = min(total_pages, max_pages) if (max_pages and max_pages > 0) else total_pages

            raw_meta = doc.metadata or {}
            metadata = {
                "title": str(raw_meta.get("title")).strip() if raw_meta.get("title") else None,
                "author": str(raw_meta.get("author")).strip() if raw_meta.get("author") else None,
                "creator": str(raw_meta.get("creator")).strip() if raw_meta.get("creator") else None,
                "producer": str(raw_meta.get("producer")).strip() if raw_meta.get("producer") else None,
            }

            pages_list: List[ExtractedPage] = []
            document_text_blocks: List[str] = []
            scanned_pages_counter = 0

            for idx in range(pages_to_process):
                page_num = idx + 1
                page = doc.load_page(idx)

                raw_page_text = ""
                try:
                    raw_page_text = cls._extract_page_content(page)
                except Exception as page_err:
                    logger.warning("Failed text extraction on page %d of '%s': %s", page_num, file_name, page_err)
                    raw_page_text = ""

                cleaned = cls._clean_extracted_text(raw_page_text)
                char_count = len(cleaned)

                # Robust scanned document heuristic
                has_images = len(page.get_images()) > 0
                is_scanned = (char_count < cls.PAGE_SCANNED_THRESHOLD_CHARS) or (char_count < 100 and has_images)

                if is_scanned:
                    scanned_pages_counter += 1

                if cleaned:
                    document_text_blocks.append(f'<page number="{page_num}">\n{cleaned}\n</page>')

                pages_list.append(
                    ExtractedPage(
                        page_number=page_num,
                        cleaned_text=cleaned,
                        character_count=char_count,
                        is_scanned_or_empty=is_scanned,
                    )
                )

            full_document_text = "\n\n".join(document_text_blocks).strip()
            is_fully_scanned = scanned_pages_counter == pages_to_process

            return ExtractedDocument(
                file_path=file_path,
                file_name=file_name,
                total_pages=total_pages,
                extracted_pages_count=pages_to_process,
                scanned_pages_count=scanned_pages_counter,
                metadata=metadata,
                pages=pages_list,
                full_text=full_document_text,
                is_fully_scanned=is_fully_scanned,
            )
        finally:
            doc.close()


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        target_path = sys.argv[1]
        limit = 3 if "textbook" in target_path.lower() else None

        try:
            extracted = PDFExtractor.extract(target_path, max_pages=limit)
            print(f"File:                  {extracted.file_name}")
            print(f"Total Pages in PDF:    {extracted.total_pages}")
            print(f"Extracted Pages:       {extracted.extracted_pages_count}")
            print(f"Scanned Pages:         {extracted.scanned_pages_count}/{extracted.extracted_pages_count}")
            print(f"Fully Scanned:         {extracted.is_fully_scanned}")
            print(f"Metadata:              {extracted.metadata}")
            print(f"Total Extracted Chars: {len(extracted.full_text)}")
            print("\nCleaned Extracted Text Output:\n")
            print(extracted.full_text)
        except Exception as e:
            logger.error("Extraction failed: %s", e)
    else:
        print("Usage: python pdf_extractor.py <path_to_pdf>")