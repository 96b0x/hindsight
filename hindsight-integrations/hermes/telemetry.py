"""Privacy-safe structured telemetry and turn-end memory utilization scoring.

Every event written to ``hindsight_telemetry.jsonl`` contains strictly numeric
counters, scores, timings, booleans, and categorical enums — never raw user
queries, memory excerpts, assistant text, tool arguments, or private filenames.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import urllib.parse
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

logger = logging.getLogger(__name__)

_WRITE_LOCK = threading.Lock()
_MAX_TELEMETRY_BYTES = 10 * 1024 * 1024  # 10 MiB

_WORD_RE = re.compile(r"[^\W_](?:[\w\-]{2,})[^\W_]", re.UNICODE)
_PURE_SHORT_NUM_RE = re.compile(r"^\d{1,2}$")

_GENERIC_DOC_STEMS = frozenset(
    {
        "index",
        "readme",
        "notes",
        "memory",
        "summary",
        "untitled",
        "overview",
        "status",
    }
)

# High-frequency English & Russian stopwords filtered from novel-term overlap.
_STOPWORDS = frozenset(
    {
        # English
        "about",
        "above",
        "after",
        "again",
        "against",
        "also",
        "always",
        "among",
        "another",
        "around",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "could",
        "does",
        "doing",
        "done",
        "down",
        "during",
        "each",
        "either",
        "else",
        "even",
        "ever",
        "every",
        "first",
        "from",
        "further",
        "good",
        "have",
        "having",
        "here",
        "hers",
        "herself",
        "himself",
        "into",
        "just",
        "keep",
        "know",
        "last",
        "like",
        "likely",
        "make",
        "many",
        "maybe",
        "might",
        "more",
        "most",
        "much",
        "must",
        "need",
        "never",
        "next",
        "none",
        "note",
        "only",
        "other",
        "ours",
        "over",
        "part",
        "please",
        "same",
        "should",
        "since",
        "some",
        "still",
        "such",
        "sure",
        "take",
        "than",
        "that",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "thing",
        "things",
        "think",
        "this",
        "those",
        "through",
        "time",
        "today",
        "under",
        "until",
        "upon",
        "used",
        "user",
        "using",
        "very",
        "want",
        "well",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "will",
        "with",
        "within",
        "without",
        "work",
        "would",
        "your",
        "yours",
        # Russian
        "было",
        "были",
        "быть",
        "будет",
        "будут",
        "ведь",
        "весь",
        "всего",
        "всех",
        "вчера",
        "даже",
        "если",
        "есть",
        "ещё",
        "здесь",
        "или",
        "каждый",
        "какой",
        "когда",
        "которая",
        "которое",
        "которые",
        "который",
        "кроме",
        "либо",
        "лучше",
        "меня",
        "может",
        "можно",
        "можешь",
        "надо",
        "наши",
        "него",
        "неё",
        "ничего",
        "нужно",
        "один",
        "одна",
        "одно",
        "около",
        "очень",
        "пока",
        "после",
        "потому",
        "почти",
        "причём",
        "просто",
        "разве",
        "себе",
        "себя",
        "сейчас",
        "сказал",
        "снова",
        "сразу",
        "также",
        "такие",
        "такой",
        "тебе",
        "тебя",
        "теперь",
        "тогда",
        "того",
        "тоже",
        "только",
        "тому",
        "хотя",
        "через",
        "чтобы",
        "этим",
        "этих",
        "этот",
        "этой",
        "этом",
        "этого",
    }
)


@dataclass(frozen=True)
class TurnMemorySnapshot:
    """In-memory snapshot of one turn's auto-injected memory (RAM-only, never persisted)."""

    auto_outcome: str
    gate_decision: str
    gate_score: float | None
    injected_facts: int
    injected_chunks: int
    injected_docs: int
    injected_chars: int
    fact_term_sets: tuple[frozenset[str], ...] = ()
    chunk_term_sets: tuple[frozenset[str], ...] = ()
    doc_match_keys: tuple[frozenset[str], ...] = ()


def _default_hermes_home() -> Path:
    env_home = os.environ.get("HERMES_HOME")
    if env_home:
        return Path(env_home).expanduser()
    return Path.home() / ".hermes"


def telemetry_log_path(hermes_home: Path | None = None) -> Path:
    base = Path(hermes_home) if hermes_home is not None else _default_hermes_home()
    return base / "logs" / "hindsight_telemetry.jsonl"


def emit_telemetry_event(event: dict[str, Any], *, hermes_home: Path | None = None) -> None:
    """Append one privacy-safe JSONL event to ``hindsight_telemetry.jsonl`` (0600, rotating at 10 MiB)."""
    try:
        path = telemetry_log_path(hermes_home)
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "v": 1,
            **event,
        }
        line = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        with _WRITE_LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                if path.exists() and path.stat().st_size >= _MAX_TELEMETRY_BYTES:
                    rotated = path.with_name(f"{path.name}.1")
                    os.replace(path, rotated)
            except OSError:
                pass
            fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.write(fd, line)
            finally:
                os.close(fd)
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
    except Exception as exc:
        logger.debug("Hindsight telemetry write skipped (%s)", type(exc).__name__)


def extract_distinctive_terms(text: str, *, limit: int = 60) -> frozenset[str]:
    """Extract distinctive lowercase tokens (>=4 chars, Unicode EN+RU) for overlap scoring."""
    if not text:
        return frozenset()
    found: set[str] = set()
    for match in _WORD_RE.finditer(text.lower()):
        tok = match.group(0).strip("-_")
        if len(tok) < 4 or tok in _STOPWORDS or _PURE_SHORT_NUM_RE.match(tok):
            continue
        found.add(tok)
    if len(found) <= limit:
        return frozenset(found)
    # Keep longest (most specific) tokens deterministically.
    ordered = sorted(found, key=lambda t: (-len(t), t))
    return frozenset(ordered[:limit])


def extract_doc_match_keys(doc_id: str) -> frozenset[str]:
    """Extract lowercase path/basename/stem match keys for provenance citation detection."""
    raw = urllib.parse.unquote((doc_id or "").strip())
    if not raw:
        return frozenset()
    if "://" in raw:
        raw = raw.split("://", 1)[1]
    elif ":" in raw:
        scheme, rest = raw.split(":", 1)
        if "/" not in scheme and rest.strip():
            raw = rest
    norm = raw.strip().lstrip("/").lower()
    if not norm:
        return frozenset()
    keys: set[str] = set()
    if len(norm) >= 4:
        keys.add(norm)
    basename = norm.rsplit("/", 1)[-1]
    if len(basename) >= 4:
        keys.add(basename)
    stem = basename.rsplit(".", 1)[0] if "." in basename else basename
    if len(stem) >= 5 and stem not in _GENERIC_DOC_STEMS:
        keys.add(stem)
    return frozenset(keys)


def _matches_any_key(haystack_low: str, keys: frozenset[str]) -> bool:
    if not haystack_low or not keys:
        return False
    return any(k in haystack_low for k in keys)


def _count_novel_hits(
    term_sets: Sequence[frozenset[str]],
    user_terms: frozenset[str],
    target_terms: frozenset[str],
) -> int:
    if not term_sets or not target_terms:
        return 0
    hits = 0
    for terms in term_sets:
        novel = terms - user_terms
        if not novel:
            continue
        matched = novel & target_terms
        if not matched:
            continue
        if sum(1 for t in matched if len(t) >= 5) >= 2 or any(len(t) >= 8 for t in matched):
            hits += 1
    return hits


def score_turn_utilization(
    snapshot: TurnMemorySnapshot | None,
    session_doc_keys: Sequence[frozenset[str]],
    *,
    user_content: str,
    assistant_content: str,
    tool_call_lines: Sequence[str],
) -> dict[str, Any]:
    """Measure how much of the turn's/session's injected memory was referenced on this turn.

    Subtracts ``user_content`` tokens from memory term sets so echoing the user's
    own query never inflates novel-grounding scores. Returns strictly counts,
    booleans, and enums — zero raw text or filenames.
    """
    reply_text = str(assistant_content or "")
    tools_text = "\n".join(str(line) for line in (tool_call_lines or ()))
    reply_low = reply_text.lower()
    tools_low = tools_text.lower()
    combined_low = f"{reply_low}\n{tools_low}" if tools_low else reply_low

    user_terms = extract_distinctive_terms(str(user_content or ""), limit=200)
    reply_terms = extract_distinctive_terms(reply_text, limit=400)
    tool_terms = extract_distinctive_terms(tools_text, limit=400)
    combined_terms = reply_terms | tool_terms

    turn_doc_keys = snapshot.doc_match_keys if snapshot is not None else ()
    fact_sets = snapshot.fact_term_sets if snapshot is not None else ()
    chunk_sets = snapshot.chunk_term_sets if snapshot is not None else ()

    doc_hits_turn = sum(1 for keys in turn_doc_keys if _matches_any_key(combined_low, keys))
    doc_hits_reply = sum(1 for keys in turn_doc_keys if _matches_any_key(reply_low, keys))
    doc_hits_tools = sum(1 for keys in turn_doc_keys if _matches_any_key(tools_low, keys))
    doc_hits_session = sum(1 for keys in session_doc_keys if _matches_any_key(combined_low, keys))
    doc_hits_session_tools = sum(1 for keys in session_doc_keys if _matches_any_key(tools_low, keys))

    facts_novel_hits = _count_novel_hits(fact_sets, user_terms, combined_terms)
    facts_novel_reply = _count_novel_hits(fact_sets, user_terms, reply_terms)
    facts_novel_tools = _count_novel_hits(fact_sets, user_terms, tool_terms)
    chunks_novel_hits = _count_novel_hits(chunk_sets, user_terms, combined_terms)

    used_in_reply = bool(doc_hits_reply > 0 or facts_novel_reply > 0)
    used_in_tools = bool(doc_hits_tools > 0 or doc_hits_session_tools > 0 or facts_novel_tools > 0)
    has_prov = bool(doc_hits_turn > 0 or doc_hits_session > 0)
    has_novel = bool(facts_novel_hits > 0 or chunks_novel_hits > 0)
    if has_prov and has_novel:
        used_signal = "both"
    elif has_prov:
        used_signal = "provenance"
    elif has_novel:
        used_signal = "novel_overlap"
    else:
        used_signal = "none"

    return {
        "injected_facts": snapshot.injected_facts if snapshot is not None else 0,
        "injected_chunks": snapshot.injected_chunks if snapshot is not None else 0,
        "injected_docs": snapshot.injected_docs if snapshot is not None else 0,
        "injected_chars": snapshot.injected_chars if snapshot is not None else 0,
        "doc_hits_turn": doc_hits_turn,
        "doc_hits_reply": doc_hits_reply,
        "doc_hits_tools": doc_hits_tools,
        "doc_hits_session": doc_hits_session,
        "facts_novel_hits": facts_novel_hits,
        "facts_novel_reply": facts_novel_reply,
        "facts_novel_tools": facts_novel_tools,
        "chunks_novel_hits": chunks_novel_hits,
        "tool_hits": doc_hits_tools + facts_novel_tools,
        "used_in_reply": used_in_reply,
        "used_in_tools": used_in_tools,
        "used_signal": used_signal,
        "assistant_chars": len(reply_text),
        "tool_calls": len(tool_call_lines or ()),
    }
