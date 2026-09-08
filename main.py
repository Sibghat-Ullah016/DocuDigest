import os
import sys
import json
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Optional

from pdf_extractor import PDFExtractor
from chunker import DocumentChunker
from summarizer import DocumentSummarizer, DocumentSummary

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("DocuDigestCLI")


class DocuDigestPipeline:
    """End-to-end orchestrator connecting PDF extraction, semantic chunking, and LLM summarization."""

    def __init__(self, output_dir: str = "outputs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.summarizer = DocumentSummarizer()

    def process_file(
        self,
        file_path: str,
        export_format: str = "markdown",
        max_pages: Optional[int] = None,
    ) -> Optional[DocumentSummary]:
        """Runs a single PDF through the complete ingestion and summarization lifecycle."""
        path = Path(file_path)
        if not path.is_file() or path.suffix.lower() != ".pdf":
            logger.error("Invalid file path or not a PDF: %s", file_path)
            return None

        logger.info("==================================================")
        logger.info("Ingesting target document: %s", path.name)
        logger.info("==================================================")

        try:
            # 1. Extraction Phase
            extracted_doc = PDFExtractor.extract(str(path), max_pages=max_pages)
            logger.info("Extracted %d pages (Scanned: %s)", extracted_doc.extracted_pages_count, extracted_doc.is_fully_scanned)

            # 2. Semantic Chunking Phase
            chunks = DocumentChunker.chunk_document(extracted_doc, max_tokens=500, overlap_tokens=80)
            logger.info("Constructed %d chunks with citation references", len(chunks))

            # 3. Summarization Phase
            summary = self.summarizer.summarize_document(extracted_doc, chunks)

            # 4. Export Artifacts
            self._export_result(summary, export_format)
            return summary

        except Exception as e:
            logger.error("Processing failed for '%s': %s", path.name, e)
            return None

    def _export_result(self, summary: DocumentSummary, export_format: str) -> None:
        """Persists the processed summary to the target output directory."""
        stem = Path(summary.document_name).stem
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if export_format in ["markdown", "both"]:
            md_path = self.output_dir / f"{stem}_summary_{timestamp}.md"
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(f"# Document Summary: {summary.document_name}\n\n")
                f.write(f"**Classification:** {summary.document_type.upper()}  \n")
                f.write(f"**Total Pages Analyzed:** {summary.total_pages}  \n")
                f.write(f"**Total Chunks:** {summary.total_chunks}  \n\n")
                f.write("---\n\n")
                f.write(summary.summary_text)
                f.write("\n\n---\n\n")
                f.write("### Tracked Page Citations\n")
                for cit in summary.chunk_citations:
                    tokens_info = f" (~{cit['tokens']} tokens)" if "tokens" in cit else ""
                    f.write(f"* **Chunk #{cit['chunk_id']}**: Pages {cit['pages']}{tokens_info}\n")
            logger.info("Saved Markdown summary to: %s", md_path)

        if export_format in ["json", "both"]:
            json_path = self.output_dir / f"{stem}_summary_{timestamp}.json"
            export_payload = {
                "document_name": summary.document_name,
                "document_type": summary.document_type,
                "total_pages": summary.total_pages,
                "total_chunks": summary.total_chunks,
                "summary": summary.summary_text,
                "citations": summary.chunk_citations,
                "exported_at": datetime.now().isoformat(),
            }
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(export_payload, f, indent=2)
            logger.info("Saved JSON summary to: %s", json_path)


def main():
    parser = argparse.ArgumentParser(
        description="DocuDigest: Production-Grade PDF Layout Ingestion and Adaptive Summarization Engine"
    )
    parser.add_argument(
        "target",
        help="Path to a target PDF file or a directory containing multiple PDFs.",
    )
    parser.add_argument(
        "-f",
        "--format",
        choices=["markdown", "json", "both"],
        default="markdown",
        help="Export format for the generated summaries (default: markdown).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default="outputs",
        help="Directory where output summaries will be saved (default: outputs).",
    )
    parser.add_argument(
        "-p",
        "--max-pages",
        type=int,
        default=None,
        help="Optional ceiling for the maximum number of pages to process per document.",
    )

    args = parser.parse_args()
    target_path = Path(args.target)

    if not target_path.exists():
        logger.error("Target path does not exist: %s", args.target)
        sys.exit(1)

    pipeline = DocuDigestPipeline(output_dir=args.output_dir)

    # Resolve single file vs directory batch mode
    if target_path.is_file():
        summary = pipeline.process_file(
            file_path=str(target_path),
            export_format=args.format,
            max_pages=args.max_pages,
        )
        if summary:
            print("\n" + "=" * 80)
            print(f"SUMMARY COMPLETE: {summary.document_name}")
            print("=" * 80)
            print(summary.summary_text[:500] + "\n\n[... full content saved to disk ...]")
            print("=" * 80 + "\n")
    elif target_path.is_dir():
        pdf_files = list(target_path.glob("*.pdf"))
        if not pdf_files:
            logger.warning("No PDF files discovered in directory: %s", target_path)
            sys.exit(0)

        logger.info("Found %d PDF document(s) to process.", len(pdf_files))
        for pdf_path in pdf_files:
            # Set default limits for textbook/large documents in batch mode
            pages_ceiling = 3 if "textbook" in pdf_path.name.lower() and not args.max_pages else args.max_pages
            pipeline.process_file(
                file_path=str(pdf_path),
                export_format=args.format,
                max_pages=pages_ceiling,
            )


if __name__ == "__main__":
    main()