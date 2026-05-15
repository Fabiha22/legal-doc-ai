import shutil
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config import UPLOAD_DIR
from document_processor import process_document
from retrieval import index_document, retrieve
from draft_generator import generate_draft
from improvement_loop import process_edit_and_learn, load_patterns
import os

app = FastAPI(title="Legal Doc AI — Pearson Specter Litt")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_docs_cache: dict = {}


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    dest = Path(UPLOAD_DIR) / file.filename
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    doc = process_document(str(dest))
    index_document(doc)
    _docs_cache[doc.doc_id] = doc

    return {
        "doc_id": doc.doc_id,
        "filename": doc.filename,
        "confidence": doc.confidence,
        "structured_fields": doc.structured_fields
    }


@app.post("/draft")
async def create_draft(doc_ids: list[str], query: str = None):
    docs = [_docs_cache[did] for did in doc_ids if did in _docs_cache]
    if not docs:
        raise HTTPException(404, "No documents found for given IDs")
    draft = generate_draft(docs, custom_query=query)
    return {
        "draft_id": draft.draft_id,
        "content": draft.content,
        "evidence_count": len(draft.evidence)
    }


class EditRequest(BaseModel):
    draft_id: str
    original: str
    edited: str


@app.post("/edit")
async def submit_edit(req: EditRequest):
    pattern = process_edit_and_learn(req.draft_id, req.original, req.edited)
    return {"learned": pattern.instruction if pattern else None}


@app.get("/patterns")
async def get_patterns():
    return load_patterns()


@app.get("/health")
async def health():
    return {"status": "ok"}