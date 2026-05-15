# Legal Document AI Pipeline
**Pearson Specter Litt — AI Engineer Assessment**

A document understanding, grounded drafting, and improvement-from-edits
system for legal document processing.

## What it does
- Ingests messy legal documents (PDF, scanned, TXT)
- Extracts text and structured fields (parties, dates, case numbers)
- Retrieves relevant evidence using vector search (ChromaDB)
- Generates grounded Case Fact Summaries with evidence citations
- Learns from operator edits to improve future drafts

## Setup

### Requirements
- Python 3.10+
- Git Bash or Linux terminal

### Install
```bash
git clone <your-repo-url>
cd legal-doc-ai
python -m venv venv
source venv/Scripts/activate  # Windows
pip install -r requirements.txt
```

### Environment
Create a `.env` file:

GROQ_API_KEY=your_groq_key_here

Get a free key at https://console.groq.com

### System dependencies (for PDF OCR)
- Windows: Install Tesseract from https://github.com/UB-Mannheim/tesseract/wiki
- Ubuntu: `sudo apt install tesseract-ocr poppler-utils`

## Usage

### CLI
```bash
python main.py sample_docs/case_001.txt
```

### API
```bash
uvicorn api:app --reload --port 8000
```
Endpoints:
- `POST /upload` — upload and process a document
- `POST /draft` — generate a grounded draft
- `POST /edit` — submit operator edit and learn
- `GET /patterns` — view learned patterns

### UI
```bash
# Terminal 1
uvicorn api:app --reload --port 8000

# Terminal 2
streamlit run app.py
```

## Architecture

## Sample Output
The system generates Case Fact Summaries with:
1. Document Overview (type, parties, jurisdiction)
2. Key Facts & Timeline
3. Legal Issues Identified
4. Monetary Amounts / Damages
5. Missing or Unclear Information

Every claim is grounded in retrieved evidence passages using [Evidence N] notation.

## Tradeoffs & Assumptions
- Used Groq (free tier) instead of paid APIs — same quality, no cost
- ChromaDB with simple offline embeddings — no internet needed for retrieval
- Simulated operator edits in CLI demo — real edits via UI or API
- Supports TXT and PDF — scanned PDFs need Tesseract installed
- Patterns are global across documents — could be scoped per document type

## Evaluation
Running `python main.py sample_docs/case_001.txt` demonstrates:
- Document processing with 97% confidence
- 2 chunks indexed and retrieved
- Grounded draft with evidence citations
- Pattern learned from operator edit