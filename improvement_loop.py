import uuid
import json
import os
from pathlib import Path
from datetime import datetime
from groq import Groq

from config import GROQ_API_KEY, MODEL, EDITS_DIR, PATTERNS_FILE
from models import OperatorEdit, LearnedPattern

_client = Groq(api_key=GROQ_API_KEY)


def save_edit(draft_id: str, original: str, edited: str) -> OperatorEdit:
    os.makedirs(EDITS_DIR, exist_ok=True)
    edit = OperatorEdit(
        edit_id=str(uuid.uuid4())[:8],
        draft_id=draft_id,
        original=original,
        edited=edited,
    )
    path = Path(EDITS_DIR) / f"{edit.edit_id}.json"
    with open(path, "w") as f:
        json.dump(edit.model_dump(), f, indent=2)
    return edit


def extract_pattern_from_edit(edit: OperatorEdit) -> str | None:
    prompt = f"""An operator reviewed an AI-generated legal draft and made edits.
Analyze what changed and write ONE clear reusable instruction for future drafts.

=== ORIGINAL ===
{edit.original[:2000]}

=== EDITED VERSION ===
{edit.edited[:2000]}

Write a single specific instruction (1-2 sentences) capturing the improvement.
Respond with ONLY the instruction text, nothing else."""

    try:
        response = _client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
        )
        instruction = response.choices[0].message.content.strip()
        return instruction if len(instruction) > 10 else None
    except Exception as e:
        print(f"[improvement] Pattern extraction failed: {e}")
        return None


def load_patterns() -> list[dict]:
    if not Path(PATTERNS_FILE).exists():
        return []
    with open(PATTERNS_FILE) as f:
        return json.load(f)


def save_patterns(patterns: list[dict]):
    os.makedirs(Path(PATTERNS_FILE).parent, exist_ok=True)
    with open(PATTERNS_FILE, "w") as f:
        json.dump(patterns, f, indent=2)


def process_edit_and_learn(draft_id: str, original: str, edited: str) -> LearnedPattern | None:
    edit = save_edit(draft_id, original, edited)

    print("[improvement] Analyzing operator edits...")
    instruction = extract_pattern_from_edit(edit)

    if not instruction:
        print("[improvement] No reusable pattern found.")
        return None

    pattern = LearnedPattern(
        pattern_id=str(uuid.uuid4())[:8],
        instruction=instruction,
        source_edit_ids=[edit.edit_id],
        created_at=datetime.utcnow().isoformat(),
    )

    patterns = load_patterns()
    patterns.append(pattern.model_dump())
    save_patterns(patterns)

    print(f"[improvement] Learned: '{instruction}'")
    return pattern