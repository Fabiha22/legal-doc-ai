import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
MODEL = "llama-3.1-8b-instant"

UPLOAD_DIR = "uploads"
EXTRACTED_DIR = "extracted"
DRAFTS_DIR = "drafts"
EDITS_DIR = "edits"
CHROMA_DIR = "data/chroma"
PATTERNS_FILE = "data/patterns.json"

CHUNK_SIZE = 600
CHUNK_OVERLAP = 100
TOP_K_RETRIEVAL = 5

DRAFT_TYPE = "case_fact_summary"