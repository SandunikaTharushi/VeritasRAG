"""Loading the knowledge base, splitting it into sections, embeddings and ranking."""
import hashlib
import re

import numpy as np

from .config import KB_PATH, MAX_FALLBACK_SECTIONS


def load_knowledge_base() -> str:
    try:
        with open(KB_PATH, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return ""


def split_sections(kb_text: str) -> list:
    """
    Split the KB into sections: [{"title": ..., "text": ...}].
    A heading is a short line with a blank line before it and text right after.
    Falls back to paragraphs when the KB has no headings.
    """
    lines = kb_text.splitlines()
    sections, current = [], None
    for i, raw in enumerate(lines):
        line = raw.strip()
        is_heading = (
                i > 0
                and bool(line)
                and not lines[i - 1].strip()
                and i + 1 < len(lines)
                and bool(lines[i + 1].strip())
                and len(line) <= 60
                and not line.endswith((".", ",", ";", ":"))
        )
        if is_heading:
            current = {"title": line, "lines": []}
            sections.append(current)
        elif current is not None and line:
            current["lines"].append(line)

    result = [
        {"title": s["title"], "text": " ".join(s["lines"]).strip()}
        for s in sections if s["lines"]
    ]
    if result:
        return result

    # No headings: use paragraphs.
    for para in re.split(r"\n\s*\n", kb_text):
        para = " ".join(para.split())
        if para:
            title = " ".join(para.split()[:6]) + ("..." if len(para.split()) > 6 else "")
            result.append({"title": title, "text": para})
    return result or [{"title": "Knowledge base", "text": kb_text.strip()}]


# These two must stay in THIS file so every function shares the same copy.
_EMBEDDER = None
_SECTION_CACHE = {"key": None, "sections": [], "vecs": None}


def _get_embedder():
    """Load the embedding model once (same model the faithfulness checker uses)."""
    global _EMBEDDER
    if _EMBEDDER is None:
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError:
            from langchain_community.embeddings import HuggingFaceEmbeddings
        _EMBEDDER = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
    return _EMBEDDER


def get_sections(kb_text: str):
    """Sections + their embeddings, rebuilt only when the KB text changes."""
    key = hashlib.md5(kb_text.encode("utf-8")).hexdigest()
    if _SECTION_CACHE["key"] != key:
        sections = split_sections(kb_text)
        vecs = None
        try:
            vecs = _get_embedder().embed_documents(
                [f"{s['title']}. {s['text']}" for s in sections]
            )
        except Exception as e:
            print(f"Section embedding error: {e}")
        _SECTION_CACHE.update(key=key, sections=sections, vecs=vecs)
    return _SECTION_CACHE["sections"], _SECTION_CACHE["vecs"]


def _cosine(a, b) -> float:
    a, b = np.array(a), np.array(b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def rank_sections(sections, vecs, query: str, top_n: int) -> list:
    """The top_n sections most similar to the query (all of them if embeddings fail)."""
    try:
        if vecs is None:
            raise ValueError("no section embeddings")
        qv = _get_embedder().embed_query(query)
        scored = sorted(
            ((_cosine(qv, v), i) for i, v in enumerate(vecs)), reverse=True
        )
        return [sections[i] for _, i in scored[:top_n]]
    except Exception as e:
        print(f"Section ranking error: {e}")
        return sections[:MAX_FALLBACK_SECTIONS]
