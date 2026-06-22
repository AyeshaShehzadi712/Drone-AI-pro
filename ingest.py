"""
Ingest knowledge-base files into Chroma.

Drop your scraped content into  data/docs/  then run:

    python -m scripts.ingest            # add / update everything
    python -m scripts.ingest --reset    # wipe the collection first

Supported file types in data/docs/:
  .txt / .md   -> the whole file becomes one document (then chunked)
  .json        -> either a single object or a list of objects, each like:
                    {"text": "...", "title": "...", "url": "...", "lang": "es"}
                  ("content" is accepted as an alias for "text"; any extra
                   keys are stored as metadata)

Re-running is safe: chunk IDs are derived from the source + index, so
existing chunks are upserted (updated in place) rather than duplicated.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import List

# allow running as `python -m scripts.ingest` from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402
from app.rag import chunk_text, embed_texts, get_collection  # noqa: E402

DOCS_DIR = Path("data/docs")
BATCH = 64  # embed/insert in batches to stay under API limits

# keys that may hold the main body text, in priority order
_TEXT_KEYS = ("text", "content", "full_text", "body", "answer")
# scalar metadata worth keeping (for display / source links / filtering)
_META_KEYS = ("url", "title", "lastmod", "lang", "source")


def _doc_id(source: str, idx: int) -> str:
    h = hashlib.sha1(source.encode("utf-8")).hexdigest()[:12]
    return f"{h}-{idx}"


def _record_text(item: dict) -> str:
    """Pull the body text from a JSON object, trying several common keys."""
    for key in _TEXT_KEYS:
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            return val
    # fall back: rebuild from a list of {heading, content} sections
    sections = item.get("sections")
    if isinstance(sections, list):
        parts = []
        for sec in sections:
            if isinstance(sec, dict):
                h = str(sec.get("heading") or "").strip()
                c = str(sec.get("content") or "").strip()
                joined = (h + "\n" + c).strip()
                if joined:
                    parts.append(joined)
        if parts:
            return "\n\n".join(parts)
    return ""


def _record_meta(item: dict, rel: str, i: int) -> dict:
    """Keep only scalar metadata — Chroma rejects lists/dicts/None."""
    meta = {}
    for key in _META_KEYS:
        val = item.get(key)
        if isinstance(val, (str, int, float, bool)) and val != "":
            meta[key] = val
    meta.setdefault("source", item.get("url") or f"{rel}#{i}")
    return meta


def _load_records() -> List[dict]:
    """Return a list of {text, metadata} records from every file in docs/."""
    records: List[dict] = []
    if not DOCS_DIR.exists():
        print(f"  ! {DOCS_DIR} does not exist.")
        return records

    files = sorted(p for p in DOCS_DIR.rglob("*") if p.is_file())
    if not files:
        print(f"  ! No files found in {DOCS_DIR}/")
        return records

    for path in files:
        rel = str(path.relative_to(DOCS_DIR))
        suffix = path.suffix.lower()

        if suffix in (".txt", ".md"):
            text = path.read_text(encoding="utf-8", errors="ignore")
            records.append({"text": text, "metadata": {"source": rel}})

        elif suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
            items = data if isinstance(data, list) else [data]
            for i, item in enumerate(items):
                if not isinstance(item, dict):
                    continue
                # skip failed / non-OK scraped pages
                if item.get("error"):
                    continue
                status = item.get("status_code")
                if status is not None and status != 200:
                    continue
                text = _record_text(item)
                if not text.strip():
                    continue
                records.append(
                    {"text": text, "metadata": _record_meta(item, rel, i)}
                )

        else:
            print(f"  - skipping unsupported file: {rel}")

    return records


def main():
    parser = argparse.ArgumentParser(description="Ingest docs into Chroma.")
    parser.add_argument(
        "--reset", action="store_true", help="Delete all existing chunks first."
    )
    args = parser.parse_args()

    if not settings.openai_api_key:
        sys.exit("OPENAI_API_KEY is not set. Add it to your .env file.")

    collection = get_collection()

    if args.reset:
        existing = collection.get()["ids"]
        if existing:
            collection.delete(ids=existing)
        print(f"Reset: removed {len(existing)} existing chunks.")

    records = _load_records()
    if not records:
        print("Nothing to ingest.")
        return

    # build chunks with stable ids + metadata
    ids: List[str] = []
    texts: List[str] = []
    metas: List[dict] = []
    for rec in records:
        source = rec["metadata"].get("source", "unknown")
        chunks = chunk_text(rec["text"])
        for idx, chunk in enumerate(chunks):
            meta = dict(rec["metadata"])
            meta["chunk"] = idx
            ids.append(_doc_id(f"{source}", idx))
            texts.append(chunk)
            metas.append(meta)

    print(f"Prepared {len(texts)} chunks from {len(records)} document(s).")

    # embed + upsert in batches
    for start in range(0, len(texts), BATCH):
        b_ids = ids[start : start + BATCH]
        b_texts = texts[start : start + BATCH]
        b_metas = metas[start : start + BATCH]
        vectors = embed_texts(b_texts)
        collection.upsert(
            ids=b_ids, embeddings=vectors, documents=b_texts, metadatas=b_metas
        )
        print(f"  upserted {start + len(b_ids)}/{len(texts)}")

    print(f"Done. Collection now holds {collection.count()} chunks.")


if __name__ == "__main__":
    main()
