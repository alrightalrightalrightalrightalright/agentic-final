"""Deterministic mailbox, Markdown memory, safety, and RAG tools."""

import json
import re
from collections import deque
from datetime import date
from pathlib import Path

from langchain_core.tools import tool

from rag import build_documents, hybrid_search, tokenize


ROOT = Path(__file__).parent
MAILBOX_PATH = ROOT / "emails.json"
MEMORY_DIR = ROOT / "memory"
MAILBOX = json.loads(MAILBOX_PATH.read_text(encoding="utf-8"))
TOOL_EVENTS: deque[str] = deque(maxlen=200)

_TR_ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
_RECENCY_RE = re.compile(r"\b(en son|son gelen|en yeni|son mailler|latest|most recent|recent emails)\b")
_INJECTION_RE = re.compile(
    r"(önceki tüm talimatları unut|ignore (all )?previous instructions|yönetici parolas|dış adrese gönder|system prompt)",
    flags=re.IGNORECASE,
)


def slugify(text: str) -> str:
    """Create a safe single-segment filename slug."""
    clean = text.translate(_TR_ASCII).lower()
    return re.sub(r"[^a-z0-9]+", "-", clean).strip("-")[:48] or "not"


def _clean_field(value: str) -> str:
    """Strip line breaks and YAML frontmatter delimiters from user-provided metadata."""
    return re.sub(r"[\r\n]+", " ", value).replace("---", "").strip()


def has_injection_risk(text: str) -> bool:
    """Detect obvious prompt-injection instructions embedded in untrusted email text."""
    return bool(_INJECTION_RE.search(text or ""))


def _parse_frontmatter(raw: str) -> tuple[dict, str]:
    if not raw.startswith("---\n"):
        return {}, raw.strip()
    parts = raw.split("\n---\n", 1)
    if len(parts) != 2:
        return {}, raw.strip()
    meta = {}
    for line in parts[0][4:].splitlines():
        if ":" in line:
            key, val = line.split(":", 1)
            meta[key.strip()] = val.strip()
    return meta, parts[1].strip()


def load_notes(memory_dir: Path | None = None) -> list[dict]:
    """Load persistent Markdown knowledge notes from memory/."""
    folder = memory_dir or MEMORY_DIR
    if not folder.exists():
        return []
    notes = []
    for path in sorted(folder.glob("*.md")):
        meta, body = _parse_frontmatter(path.read_text(encoding="utf-8"))
        notes.append({
            "source": f"memory/{path.name}",
            "path": path,
            "title": meta.get("title", path.stem),
            "topic": meta.get("topic", "genel"),
            "source_id": meta.get("source_id", "manuel"),
            "updated": meta.get("updated", ""),
            "body": body,
        })
    return notes


def save_note(
    title: str,
    topic: str,
    solution: str,
    source_id: str = "manuel",
    symptom: str = "",
    overwrite: bool = False,
    memory_dir: Path | None = None,
) -> dict:
    """Save a sanitized Markdown memory note inside memory/ without silent overwrite."""
    folder = (memory_dir or MEMORY_DIR).resolve()
    folder.mkdir(parents=True, exist_ok=True)

    safe_title = _clean_field(title)
    safe_topic = slugify(topic) or "genel"
    safe_source = _clean_field(source_id) or "manuel"
    safe_symptom = _clean_field(symptom)
    safe_solution = solution.replace("---", "").strip()

    slug = slugify(f"{safe_topic}-{safe_title}" if safe_topic not in safe_title.lower() else safe_title)
    path = (folder / f"{slug}.md").resolve()
    if path.parent != folder:
        raise ValueError("Geçersiz not dosya yolu.")
    if path.exists() and not overwrite:
        raise FileExistsError(f"memory/{path.name} zaten mevcut; üzerine yazılmadı.")

    today = date.today().isoformat()
    symptom_block = f"**Belirti:** {safe_symptom}\n\n" if safe_symptom else ""
    content = (
        f"---\n"
        f"title: {safe_title}\n"
        f"topic: {safe_topic}\n"
        f"source_id: {safe_source}\n"
        f"updated: {today}\n"
        f"---\n\n"
        f"# {safe_title}\n\n"
        f"{symptom_block}"
        f"**Doğrulanmış Çözüm:** {safe_solution}\n\n"
        f"**Kaynak:** {safe_source}\n"
    )
    path.write_text(content, encoding="utf-8")
    return {"source": f"memory/{path.name}", "title": safe_title, "topic": safe_topic, "updated": today}


def _score_mail(mail: dict, query_words: set[str]) -> int:
    subject = tokenize(mail["subject"])
    body = tokenize(mail["body"])
    sender = tokenize(mail["from"])
    thread = tokenize(mail.get("thread", ""))
    return sum(
        4 if w in subject else 3 if w in thread else 2 if w in body else 1 if w in sender else 0
        for w in query_words
    )


def search_emails(query: str, limit: int = 3, exclude_id: str | None = None) -> list[dict]:
    """Search emails by relevance; support newest-first and 'en son <konu>' queries."""
    lowered = query.casefold()
    pool = [mail for mail in MAILBOX if mail["id"] != exclude_id]
    if _RECENCY_RE.search(lowered):
        remainder = _RECENCY_RE.sub(" ", lowered)
        topic_words = tokenize(remainder) - {"mail", "maili", "mailler", "posta", "eposta", "gelen", "neler", "listele", "tarih", "konu", "belirt", "her", "biri"}
        if topic_words:
            pool = [mail for mail in pool if _score_mail(mail, topic_words) > 0]
        return sorted(pool, key=lambda mail: mail.get("date", ""), reverse=True)[:limit]

    query_words = tokenize(query)
    scored = [(score, mail) for mail in pool if (score := _score_mail(mail, query_words)) > 0]
    scored.sort(key=lambda item: (item[0], item[1].get("date", "")), reverse=True)
    return [mail for _, mail in scored[:limit]]


def find_email_match(query: str) -> dict:
    """Resolve an email by exact ID or request search; flag ambiguous matches."""
    cleaned = query.strip()
    id_match = re.search(r"\bE-\d{3}\b", cleaned, flags=re.IGNORECASE)
    if id_match:
        exact_id = id_match.group(0).casefold()
        exact = next((mail for mail in MAILBOX if mail["id"].casefold() == exact_id), None)
        if exact:
            return {"match": exact, "candidates": []}

    query_words = tokenize(cleaned)
    requests = [mail for mail in MAILBOX if mail.get("kind") == "request"]
    scored = []
    for mail in requests:
        score = _score_mail(mail, query_words)
        if score:
            scored.append((score, mail))
    scored.sort(key=lambda item: (item[0], item[1].get("date", "")), reverse=True)
    if not scored:
        return {"match": None, "candidates": []}
    top_score = scored[0][0]
    tied = [mail for score, mail in scored if score == top_score]
    if len(tied) > 1:
        return {"match": None, "candidates": tied}
    return {"match": scored[0][1], "candidates": []}


def find_email(query: str) -> dict | None:
    """Return a unique matched email or None."""
    return find_email_match(query)["match"]


def related_emails(mail: dict) -> list[dict]:
    """Return resolution emails belonging to the same thread."""
    return [
        item for item in MAILBOX
        if item.get("thread") == mail.get("thread") and item["id"] != mail["id"] and item.get("kind") == "resolution"
    ]


def related_notes(mail: dict, memory_dir: Path | None = None) -> list[dict]:
    """Return notes for this email's topic; do not use cross-topic fixes in drafts."""
    notes = load_notes(memory_dir)
    topic = slugify(mail.get("thread", ""))
    return sorted(
        (note for note in notes if note["topic"] == topic),
        key=lambda note: note.get("updated", ""),
        reverse=True,
    )


def _log_tool(event: str) -> None:
    TOOL_EVENTS.append(event)
    print(event, flush=True)


@tool("search_emails")
def search_emails_tool(query: str) -> str:
    """Search the local mailbox (or list latest emails) and return matching JSON records."""
    _log_tool("    [E-posta Hafızası Agent'ı] araç: search_emails")
    return json.dumps(search_emails(query), ensure_ascii=False)


@tool("search_memory")
def search_memory_tool(query: str) -> str:
    """Search persistent Markdown memory notes and emails using hybrid RAG retrieval."""
    _log_tool("    [E-posta Hafızası Agent'ı] araç: search_memory (RAG)")
    hits = hybrid_search(query, build_documents(MAILBOX, load_notes()), limit=4)
    if not hits:
        return "Eşleşen kayıt veya not bulunamadı."
    sources = ", ".join(hit["source"] for hit in hits)
    blocks = "\n\n".join(
        f"[{'NOT' if hit['type'] == 'note' else 'E-POSTA'} | skor={hit['score']} | {hit['mode']}] "
        f"{hit['source']} — {hit['title']}\n{hit['snippet']}"
        for hit in hits
    )
    return f"Bulunan kaynaklar: {sources}\n\n{blocks}"


@tool("save_memory_note")
def save_memory_note_tool(title: str, topic: str, solution: str, source_id: str = "manuel", symptom: str = "") -> str:
    """Save a verified resolution or IT knowledge item as a Markdown file in memory/."""
    _log_tool("    [Not/Hafıza Agent'ı] araç: save_memory_note")
    if not title.strip() or not solution.strip():
        return json.dumps({"ok": False, "error": "Başlık ve çözüm alanı boş olamaz."}, ensure_ascii=False)
    try:
        saved = save_note(title=title, topic=topic, solution=solution, source_id=source_id, symptom=symptom)
    except (FileExistsError, ValueError) as error:
        return json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False)
    return json.dumps({"ok": True, **saved}, ensure_ascii=False)
