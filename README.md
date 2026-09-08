# DocuDigest 📄🔍

DocuDigest is a production-grade PDF ingestion and adaptive summarization engine built with Python, PyMuPDF, and the Google Gemini API. It intelligently handles diverse, structurally conflicting document layouts—such as invoices, candidate resumes, and multi-column academic papers—without context loss or column interleaving.

---

## Key Features

- **Spatial & Layout-Aware Extraction:**
  - Preserves tabular row alignments for invoices and forms.
  - Automatically identifies dense academic narratives to prevent dual-column reading flow interleaving.
- **Adaptive Semantic Chunking:**
  - Preserves short documents (invoices, resumes) as single atomic chunks.
  - Generates rolling sliding-window segments with source page citations (`Pages X-Y`) for long books and research papers.
- **Multi-Mode LLM Synthesis:**
  - **Invoices:** Structured financial audits with line-item Markdown tables.
  - **Resumes:** Candidate technical competency profiles and experience timelines.
  - **Textbooks & Papers:** Multi-chunk Map-Reduce technical briefs with page references.
- **Dual Export Pipeline:** Automatically saves artifacts as both human-readable Markdown (`.md`) and machine-actionable JSON (`.json`).

---

## Project Structure

```text
DocuDigest/
├── sample_pdfs/          # Test documents (invoices, resumes, papers)
├── outputs/              # Generated markdown and json summaries
├── pdf_extractor.py      # Spatial & column-aware geometric extraction
├── chunker.py            # Unit-level semantic sliding-window chunker
├── summarizer.py         # Multi-mode Gemini API summarization engine
├── main.py               # End-to-end CLI orchestrator
├── requirements.txt      # Project dependencies
├── .env.example          # Environment variable template
└── README.md

Getting Started
1. Clone & Set Up Environment
Bash
git clone [https://github.com/](https://github.com/)<your-username>/DocuDigest.git
cd DocuDigest
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate
pip install -r requirements.txt
2. Configure Environment Variables
Copy the example environment file and add your Google Gemini API key:

Bash
cp .env.example .env
Edit .env:

Code snippet
GEMINI_API_KEY=your_actual_gemini_api_key
Usage
Process a Single File
Bash
python main.py sample_pdfs/invoice.pdf
Process with Page Limit and Export Options
Bash
python main.py sample_pdfs/textbook.pdf --format both --max-pages 3
Batch Process an Entire Directory
Bash
python main.py sample_pdfs/ --format both

---

### Step 5: Git Initialize & Push Commands

Terminal par apne project folder ke andar yeh commands sequentially execute karein:

```powershell
# 1. Git initialize karein
git init

# 2. Files stage karein
git add .

# 3. Check karein ke .env stage nahi hui (must be green/red without .env)
git status

# 4. First commit karein
git commit -m "feat: complete production-grade pdf ingestion and summarization engine"

# 5. Branch rename karein
git branch -M main

# 6. GitHub remote link karein (GitHub par new repository banane ke baad URL yahan paste karein)
git remote add origin https://github.com/<your-username>/DocuDigest.git

# 7. Push to GitHub
git push -u origin main