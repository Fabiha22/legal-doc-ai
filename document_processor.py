import os
import uuid
import json
import re
from pathlib import Path

import pytesseract
from pdf2image import convert_from_path
from pypdf import PdfReader

from config import UPLOAD_DIR, EXTRACTED_DIR
from models import ExtractedDocument


def extract_text_native(pdf_path: str) -> tuple[str, int]:
    try:
        reader = PdfReader(pdf_path)
        pages = []
        for page in reader.pages:
            text = page.extract_text() or ""
            pages.append(text)
        return "\n\n".join(pages), len(reader.pages)
    except Exception as e:
        print(f"[processor] Native extraction failed: {e}")
        return "", 0


def extract_text_ocr(pdf_path: str) -> tuple[str, int]:
    try:
        images = convert_from_path(pdf_path, dpi=200)
        pages_text = []
        for img in images:
            img_gray = img.convert("L")
            text = pytesseract.image_to_string(img_gray, config="--psm 6")
            pages_text.append(text)
        return "\n\n".join(pages_text), len(images)
    except Exception as e:
        print(f"[processor] OCR failed: {e}")
        return "", 0


def extract_text_from_txt(file_path: str) -> tuple[str, int]:
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
        lines = text.splitlines()
        pages = max(1, len(lines) // 40)
        return text, pages
    except Exception as e:
        print(f"[processor] TXT read failed: {e}")
        return "", 0


def is_text_usable(text: str, threshold: float = 0.3) -> bool:
    if not text or len(text.strip()) < 50:
        return False
    alnum = sum(c.isalnum() or c.isspace() for c in text)
    return (alnum / len(text)) > threshold


def estimate_confidence(text: str, method: str) -> float:
    if not text:
        return 0.0
    alnum = sum(c.isalnum() or c.isspace() for c in text)
    ratio = alnum / len(text)
    base = ratio * 0.8
    if method in ("native_pdf", "txt"):
        base = min(base + 0.2, 1.0)
    return round(base, 2)


def extract_structured_fields(text: str) -> dict:
    fields = {}

    for p in [
        r"(?:case|matter|file)\s*(?:no|number|#)[:\s]*([A-Z0-9\-/]+)",
        r"(?:docket)[:\s]*([A-Z0-9\-/]+)",
    ]:
        m = re.search(p, text, re.IGNORECASE)
        if m:
            fields["case_number"] = m.group(1).strip()
            break

    parties = []
    for p in [
        r"(?:plaintiff|petitioner)[:\s]+([A-Z][^\n,;]{2,60})",
        r"(?:defendant|respondent)[:\s]+([A-Z][^\n,;]{2,60})",
    ]:
        for m in re.finditer(p, text, re.IGNORECASE):
            parties.append(m.group(1).strip())
    if parties:
        fields["parties"] = list(dict.fromkeys(parties))[:4]

    dates = re.findall(
        r"\b(\d{1,2}[\s/\-]\w+[\s/\-]\d{2,4}|\w+\s+\d{1,2},?\s+\d{4})\b", text
    )
    if dates:
        fields["dates_mentioned"] = list(dict.fromkeys(dates))[:6]

    for dtype, pattern in {
        "contract": r"\b(agreement|contract|deed|covenant)\b",
        "court_filing": r"\b(complaint|motion|petition|affidavit|subpoena)\b",
        "notice": r"\b(notice|notification|summons|demand)\b",
        "memo": r"\b(memorandum|memo|internal note)\b",
        "report": r"\b(report|findings|assessment|review)\b",
    }.items():
        if re.search(pattern, text, re.IGNORECASE):
            fields["document_type"] = dtype
            break

    m = re.search(
        r"(?:court of|jurisdiction of|state of|district of)\s+([A-Z][a-zA-Z\s]+?)(?:\.|,|\n)",
        text, re.IGNORECASE
    )
    if m:
        fields["jurisdiction"] = m.group(1).strip()

    amounts = re.findall(r"\$[\d,]+(?:\.\d{2})?|\b[\d,]+\s+dollars?\b", text, re.IGNORECASE)
    if amounts:
        fields["monetary_amounts"] = list(dict.fromkeys(amounts))[:5]

    return fields


def process_document(file_path: str) -> ExtractedDocument:
    os.makedirs(EXTRACTED_DIR, exist_ok=True)
    path = Path(file_path)
    doc_id = str(uuid.uuid4())[:8]

    print(f"[processor] Processing: {path.name}")

    # Handle plain text files directly
    if path.suffix.lower() == ".txt":
        text, pages = extract_text_from_txt(file_path)
        method = "txt"
        print(f"[processor] TXT file read OK ({pages} pages, {len(text)} chars)")
    else:
        # Try native PDF first, then OCR
        native_text, pages = extract_text_native(file_path)
        if is_text_usable(native_text):
            method = "native_pdf"
            text = native_text
            print(f"[processor] Native PDF OK ({pages} pages, {len(text)} chars)")
        else:
            print("[processor] Native text unusable — running OCR...")
            ocr_text, pages = extract_text_ocr(file_path)
            if is_text_usable(ocr_text):
                method = "ocr"
                text = ocr_text
                print(f"[processor] OCR OK ({pages} pages, {len(text)} chars)")
            else:
                method = "hybrid"
                text = native_text or ocr_text or "[Could not extract text]"
                print("[processor] Warning: low-quality extraction, hybrid fallback")

    structured = extract_structured_fields(text)
    confidence = estimate_confidence(text, method)

    doc = ExtractedDocument(
        doc_id=doc_id,
        filename=path.name,
        raw_text=text,
        structured_fields=structured,
        pages=pages,
        extraction_method=method,
        confidence=confidence,
    )

    out_path = Path(EXTRACTED_DIR) / f"{doc_id}.json"
    with open(out_path, "w") as f:
        json.dump(doc.model_dump(), f, indent=2)

    print(f"[processor] Saved → {out_path} (confidence: {confidence})")
    return doc