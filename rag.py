"""Minimal hybrid RAG over emails.json and Markdown notes in memory/."""

import hashlib
import math
import os
import re
import sys
import time
from collections import OrderedDict

from langchain_ollama import OllamaEmbeddings


EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "all-minilm:latest")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
EMBED_TIMEOUT = float(os.getenv("OLLAMA_EMBED_TIMEOUT", "10"))
EMBED_RETRY_COOLDOWN = 30.0
MAX_CACHE = 256

_TR_LOWER = str.maketrans("İ", "i")
_SHORT_TERMS = {"ip", "ad", "pc", "id", "os"}
_STOP_WORDS = {
    "the", "and", "for", "with", "from", "about",
    "bir", "bu", "ve", "ile", "için", "icin", "ne", "nasıl", "nasil", "mi", "mı",
}

_EMBED_CACHE: OrderedDict[str, list[float]] = OrderedDict()
_EMBED_RETRY_AT = 0.0
_EMBEDDER: OllamaEmbeddings | None = None


def tokenize(text: str) -> set[str]:
    """Normalize Turkish and English tokens without breaking dotted İ."""
    normalized = text.translate(_TR_LOWER).casefold()
    return {
        word for word in re.findall(r"\w+", normalized)
        if (len(word) > 2 or word in _SHORT_TERMS) and word not in _STOP_WORDS
    }


def _cosine(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    return max(0.0, dot / (norm_a * norm_b)) if norm_a and norm_b else 0.0


def _embed(text: str) -> list[float] | None:
    """Embed text via Ollama with bounded cache and cooldown retry."""
    global _EMBED_RETRY_AT, _EMBEDDER
    if not EMBED_MODEL or time.monotonic() < _EMBED_RETRY_AT:
        return None

    key = hashlib.sha1(f"{EMBED_MODEL}:{text}".encode("utf-8")).hexdigest()
    if key in _EMBED_CACHE:
        _EMBED_CACHE.move_to_end(key)
        return _EMBED_CACHE[key]

    try:
        if _EMBEDDER is None:
            _EMBEDDER = OllamaEmbeddings(
                model=EMBED_MODEL,
                base_url=OLLAMA_HOST,
                client_kwargs={"timeout": EMBED_TIMEOUT},
            )
        vector = _EMBEDDER.embed_query(text)
    except Exception as error:
        _EMBED_RETRY_AT = time.monotonic() + EMBED_RETRY_COOLDOWN
        print(f"[RAG] Embedding geçici olarak devre dışı ({type(error).__name__}); keyword moduna geçildi.", file=sys.stderr)
        return None

    _EMBED_CACHE[key] = vector
    if len(_EMBED_CACHE) > MAX_CACHE:
        _EMBED_CACHE.popitem(last=False)
    return vector


def build_documents(emails: list[dict], notes: list[dict]) -> list[dict]:
    """Combine Markdown notes and emails into one searchable document list."""
    docs = [
        {
            "source": note["source"],
            "type": "note",
            "topic": note["topic"],
            "title": note["title"],
            "text": f"{note['title']} {note['topic']} {note['body']}",
            "snippet": note["body"].strip()[:600],
        }
        for note in notes
    ]
    for mail in emails:
        docs.append({
            "source": mail["id"],
            "type": "email",
            "topic": mail.get("thread", ""),
            "title": mail["subject"],
            "text": f"{mail['subject']} {mail['body']} {mail.get('solution', '')} {mail.get('thread', '')}",
            "snippet": mail.get("solution") or mail["body"][:400],
        })
    return docs


def hybrid_search(
    query: str,
    docs: list[dict],
    limit: int = 4,
    doc_type: str | None = None,
    min_score: float = 0.08,
    use_embeddings: bool = True,
) -> list[dict]:
    """Rank docs with lexical overlap plus optional Ollama cosine similarity."""
    candidates = [doc for doc in docs if not doc_type or doc["type"] == doc_type]
    if not candidates:
        return []

    query_tokens = tokenize(query)
    query_vec = _embed(query) if use_embeddings else None
    mode = "hybrid" if query_vec is not None else "keyword"

    scored = []
    for doc in candidates:
        doc_tokens = tokenize(doc["text"])
        if query_tokens:
            exact = len(query_tokens & doc_tokens)
            prefix = sum(
                1 for qt in query_tokens
                if qt not in doc_tokens and len(qt) >= 4 and any(dt.startswith(qt[:4]) for dt in doc_tokens)
            )
            kw_score = (exact + 0.5 * prefix) / len(query_tokens)
        else:
            kw_score = 0.0

        title_boost = 0.25 if query_tokens and (query_tokens & tokenize(doc["title"])) else 0.0
        lex_score = min(1.0, kw_score + title_boost)

        sem_score = 0.0
        if query_vec is not None:
            doc_vec = _embed(doc["text"])
            if doc_vec is not None:
                sem_score = _cosine(query_vec, doc_vec)

        score = (0.65 * lex_score + 0.35 * sem_score) if query_vec is not None else lex_score
        # Allow strong semantic-only hits (when min_score is met via sem_score) or lexical hits.
        effective_score = max(score, sem_score) if query_vec is not None and lex_score == 0 else score
        if effective_score >= min_score and (lex_score > 0 or sem_score >= 0.55):
            scored.append({
                "source": doc["source"],
                "type": doc["type"],
                "topic": doc["topic"],
                "title": doc["title"],
                "snippet": doc["snippet"],
                "score": round(effective_score, 3),
                "mode": mode,
            })

    scored.sort(key=lambda item: item["score"] + (0.08 if item["type"] == "note" else 0.0), reverse=True)
    return scored[:limit]
