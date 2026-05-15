import sys
import shutil
from pathlib import Path

from config import UPLOAD_DIR
from document_processor import process_document
from retrieval import index_document
from draft_generator import generate_draft
from improvement_loop import process_edit_and_learn
import os


def run_pipeline(pdf_path: str):
    os.makedirs(UPLOAD_DIR, exist_ok=True)

    dest = Path(UPLOAD_DIR) / Path(pdf_path).name
    shutil.copy(pdf_path, dest)

    print("\n=== STEP 1: Document Processing ===")
    doc = process_document(str(dest))
    print(f"Extracted {len(doc.raw_text)} chars, confidence: {doc.confidence}")
    print(f"Structured fields: {list(doc.structured_fields.keys())}")

    print("\n=== STEP 2: Indexing for Retrieval ===")
    n_chunks = index_document(doc)
    print(f"Indexed {n_chunks} chunks")

    print("\n=== STEP 3: Draft Generation ===")
    draft = generate_draft([doc])
    print("\n--- DRAFT OUTPUT ---")
    print(draft.content)
    print(f"\nDraft ID: {draft.draft_id}")
    print(f"Grounded on {len(draft.evidence)} evidence chunks")

    return doc, draft


def simulate_operator_edit(draft):
    original = draft.content
    edited = "**[Reviewed by Senior Associate]**\n\n" + original.replace(
        "Not found in provided documents.",
        "To be confirmed with client."
    )
    print("\n=== STEP 4: Learning from Operator Edit ===")
    pattern = process_edit_and_learn(draft.draft_id, original, edited)
    if pattern:
        print(f"New pattern stored: {pattern.instruction}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python main.py <path_to_pdf>")
        sys.exit(1)

    _, draft = run_pipeline(sys.argv[1])
    simulate_operator_edit(draft)