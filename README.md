# DocuDigest

A layout-aware PDF ingestion and adaptive summarization CLI built with Python, PyMuPDF, and the Google Gemini API. DocuDigest handles conflicting document geometries—preserving tabular rows for invoices/resumes while segregating dual-column academic papers—and exports citation-tracked Markdown and JSON briefs.

---

## Pipeline Flow

```text
PDF Input (Single File or Directory)
  -> PDF Validation & Adaptive Layout Extraction (pdf_extractor.py)
       - Dual-column academic papers: Top Spanning -> Left Col -> Right Col -> Bottom Spanning
       - Invoices, resumes, forms: Coordinate-sorted row alignment with horizontal gutters
  -> Unit-Level Sliding-Window Chunker (chunker.py)
       - Short docs (<= 2 pages): Preserved as a single atomic chunk
       - Long docs: Paragraph/sentence semantic units with rolling overlap & page tracking
  -> Adaptive Gemini Summarizer (summarizer.py)
       - Invoice mode: Structured financial audit + Markdown line-item table
       - Resume mode: Candidate overview, education, competencies, and experience
       - Narrative paper mode: Map-Reduce synthesis with exponential backoff retries
  -> Timestamped Export (main.py)
       - Markdown (.md) with tracked page citations and/or structured JSON (.json)
```

---

## Key Engineering Features

- **Adaptive Geometry Extraction (`pdf_extractor.py`):** Validates `%PDF-` magic headers, handles empty/encrypted PDFs cleanly, decomposes typographic ligatures, rejoins hyphenated line breaks, and switches automatically between dual-column segregation and coordinate-preserving row reconstruction.
- **Scanned-Page Detection:** Flags image-only or near-empty pages (`< 40` characters, or `< 100` characters with embedded images) instead of silently passing garbage text downstream.
- **Citation-Preserving Chunking (`chunker.py`):** Wraps pages in `<page number="X">` markers, splits text recursively into paragraph/sentence semantic units, keeps short documents atomic, and uses overlapping windows (`500` tokens, `80`-token overlap in `main.py`) with exact `start_page`–`end_page` metadata on long documents.
- **Resilient Multi-Mode LLM Synthesis (`summarizer.py`):** Routes documents into `invoice`, `resume`, or Map-Reduce `narrative_paper` workflows using `google-genai` with `4x` exponential-backoff retries (`2s` base delay) and `1s` chunk pacing.
- **Dual Artifact Export (`main.py`):** Writes timestamped `.md` and `.json` files containing classification metadata, full summary text, and per-chunk page citations.

---

## Project Structure

```text
DocuDigest/
├── sample_pdfs/          # Synthetic sample invoices, resumes, and a technical PDF
├── pdf_extractor.py      # Magic-byte validation, text cleaning, adaptive layout parser
├── chunker.py            # Atomic + sliding-window semantic chunker with page citations
├── summarizer.py         # Multi-mode Gemini API synthesizer with retry backoff
├── config.py             # Environment variable loader and validation
├── main.py               # CLI entrypoint (single file and batch directory modes)
├── requirements.txt      # Pinned Python dependencies
├── .env.example          # Environment variable template
├── LICENSE               # MIT License
└── README.md
```

---

## Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/Sibghat-Ullah016/DocuDigest.git
cd DocuDigest
```

### 2. Create a virtual environment and install dependencies

```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env` and set your Google Gemini API key:

```bash
cp .env.example .env
```

```env
GEMINI_API_KEY=your_gemini_api_key_here
# Optional: override the default model (defaults to gemini-3.5-flash-lite)
# GEMINI_MODEL=gemini-2.5-flash
```

---

## CLI Usage

All flags below are verified directly against `main.py`:

```bash
# Summarize a single PDF to Markdown (default format: markdown, output dir: outputs/)
python main.py sample_pdfs/invoice.pdf

# Summarize a resume and export both Markdown and JSON
python main.py sample_pdfs/resume.pdf --format both

# Limit page depth on a long PDF and customize output directory
python main.py sample_pdfs/textbook.pdf --format both --max-pages 3 --output-dir outputs

# Batch-process every PDF in a directory
python main.py sample_pdfs/ --format both
```

*(Note: In directory batch mode, files with `textbook` in the filename default to a 3-page ceiling unless `--max-pages` is explicitly passed.)*

You can also run individual pipeline stages standalone for debugging:

```bash
python pdf_extractor.py sample_pdfs/invoice.pdf
python chunker.py sample_pdfs/textbook.pdf
python summarizer.py sample_pdfs/resume.pdf
```

---

## Honest Limitations

- **No OCR for Scanned PDFs:** Scanned or image-only pages are detected and flagged (`is_scanned_or_empty`), but optical character recognition (e.g., Tesseract or multimodal PDF ingestion) is not yet integrated.
- **2-Column Heuristic Ceiling:** Multi-column segregation uses a page-midpoint split (`mid_x ± 25 pt`); 3-column layouts or asymmetric sidebars fall back to word-coordinate row sorting.
- **Heuristic Intent Classification:** Document routing (`invoice`, `resume`, `narrative_paper`) uses keyword matching on single-chunk documents; multi-chunk invoices or resumes default to the Map-Reduce narrative workflow.
- **Approximate Token Counting:** Chunk sizes are estimated via regex word/punctuation boundaries rather than the model's exact tokenizer API.
- **Test Coverage:** Module-level CLI self-checks exist, but an automated `pytest` unit test suite is not yet implemented.

---

## License

This project is licensed under the [MIT License](LICENSE).
