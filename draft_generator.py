import uuid
import json
import os
from pathlib import Path
from typing import Optional
from groq import Groq

from config import GROQ_API_KEY, MODEL, DRAFTS_DIR, PATTERNS_FILE
from models import Draft
from retrieval import retrieve

_client = Groq(api_key=GROQ_API_KEY)


def load_learned_patterns() -> list[str]:
    if not Path(PATTERNS_FILE).exists():
        return []
    try:
        with open(PATTERNS_FILE) as f:
            patterns = json.load(f)
        return [p["instruction"] for p in patterns]
    except Exception:
        return []


def build_prompt(docs, evidence_chunks, patterns):
    fields_summary = ""
    for doc in docs:
        fields_summary += f"\nDocument: {doc.filename}\n"
        for k, v in doc.structured_fields.items():
            fields_summary += f"  {k}: {v}\n"

    evidence_text = ""
    for i, chunk in enumerate(evidence_chunks, 1):
        evidence_text += f"\n[Evidence {i}] (doc: {chunk.doc_id}, score: {chunk.score})\n{chunk.text}\n"

    patterns_text = ""
    if patterns:
        patterns_text = "\nLearned preferences from prior operator edits:\n"
        for i, p in enumerate(patterns, 1):
            patterns_text += f"{i}. {p}\n"

    return f"""You are a legal document analyst at Pearson Specter Litt.
Produce a grounded Case Fact Summary using ONLY the evidence passages below.

Rules:
- ONLY use information from the EVIDENCE PASSAGES.
- Cite every claim using [Evidence N].
- If something is missing, say "Not found in provided documents."
- Use clear section headers.
{patterns_text}

=== STRUCTURED FIELDS ===
{fields_summary}

=== EVIDENCE PASSAGES ===
{evidence_text}

Generate a Case Fact Summary with:
1. Document Overview (type, parties, jurisdiction)
2. Key Facts & Timeline
3. Legal Issues Identified
4. Monetary Amounts / Damages (if any)
5. Missing or Unclear Information"""


def generate_draft(docs: list, custom_query: Optional[str] = None) -> Draft:
    os.makedirs(DRAFTS_DIR, exist_ok=True)

    doc_ids = [d.doc_id for d in docs]
    query = custom_query or "Summarize key facts, parties, dates, and legal issues."

    evidence_chunks = retrieve(query, doc_ids=doc_ids)
    patterns = load_learned_patterns()
    prompt = build_prompt(docs, evidence_chunks, patterns)

    response = _client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a legal document analyst. Always ground your answers in the provided evidence."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        max_tokens=1500,
    )

    draft_content = response.choices[0].message.content

    draft = Draft(
        draft_id=str(uuid.uuid4())[:8],
        doc_ids=doc_ids,
        draft_type="case_fact_summary",
        content=draft_content,
        evidence=evidence_chunks,
    )

    out_path = Path(DRAFTS_DIR) / f"{draft.draft_id}.json"
    with open(out_path, "w") as f:
        json.dump(draft.model_dump(), f, indent=2, default=str)

    print(f"[generator] Draft saved → {out_path}")
    return draft