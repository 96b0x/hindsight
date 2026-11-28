"""Candidate metadata normalization, document grouping, and diversity helpers for listwise reranking."""

from __future__ import annotations

import contextvars
import re
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .types import MergedCandidate

_CONTROL_OR_DELIM_RE = re.compile(r"[\r\n\t\[\]|=]+")
_WHITESPACE_RE = re.compile(r"\s+")
_DAILY_DATE_RE = re.compile(r"(^|/)202\d-\d{2}-\d{2}")
_DOC_FILE_EXT_RE = re.compile(r"\.[A-Za-z][A-Za-z0-9]{0,7}$")
_YAML_STATUS_RE = re.compile(
    r"^\s*status\s*:\s*(current|active|historical|superseded|deprecated|archived)\b",
    re.IGNORECASE | re.MULTILINE,
)

_ALLOWED_STATUSES = frozenset({"current", "active", "historical", "superseded", "deprecated", "archived"})
_CORE_FILENAMES = frozenset({"memory.md", "user.md", "soul.md", "agents.md", "tools.md"})
_CHANNEL_LABELS = (
    ("bm25_rank", "bm25"),
    ("semantic_rank", "sem"),
    ("graph_rank", "graph"),
    ("temporal_rank", "temp"),
)


@dataclass(frozen=True)
class RerankCandidateMeta:
    """Normalized structural provenance carried out-of-band for listwise reranking."""

    document_id: str | None = None
    normalized_doc: str | None = None
    chunk_id: str | None = None
    fact_type: str = ""
    occurred_start: datetime | None = None
    occurred_end: datetime | None = None
    mentioned_at: datetime | None = None
    context: str | None = None
    tier: str | None = None
    status: str | None = None
    channels: tuple[str, ...] = ()
    rrf_rank: int | None = None


# Bound by CrossEncoderReranker._rerank() for pool-level listwise formatting and diversity
# reordering so CrossEncoderModel.predict(pairs) continues to pass pure body text cleanly.
rerank_candidate_metadata: contextvars.ContextVar[list[RerankCandidateMeta] | None] = contextvars.ContextVar(
    "hindsight_rerank_candidate_metadata", default=None
)


def sanitize_prompt_meta(value: str | None, *, max_len: int = 96) -> str:
    """Strip newlines, control characters, and delimiter tokens from untrusted metadata."""
    if not value:
        return ""
    cleaned = _CONTROL_OR_DELIM_RE.sub(" ", str(value))
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if max_len > 0 and len(cleaned) > max_len:
        return cleaned[:max_len].rstrip()
    return cleaned


def _unquote_source(raw: str) -> str:
    text = raw.strip().replace("\\", "/")
    if text.startswith("hermes-memory:"):
        text = text.split(":", 1)[1]
    elif text.startswith("file://"):
        text = text[len("file://") :]
    text = urllib.parse.unquote(text).replace("\\", "/")
    if "/memories/" in text:
        text = text.split("/memories/", 1)[1]
    return text.lstrip("/")


def normalize_source_path(
    document_id: str | None,
    metadata: Mapping[str, Any] | None,
) -> str | None:
    """Resolve and normalize a candidate's canonical source path without inventing identity."""
    meta = metadata if isinstance(metadata, Mapping) else {}
    raw_candidates = (
        meta.get("hermes_relative_path"),
        meta.get("source_path"),
        meta.get("canonical_path"),
        meta.get("path"),
        meta.get("source"),
        document_id,
    )
    for raw in raw_candidates:
        if not raw:
            continue
        normalized = sanitize_prompt_meta(_unquote_source(str(raw)), max_len=96)
        if normalized:
            return normalized
    return None


def classify_source_tier(
    normalized_doc: str | None,
    metadata: Mapping[str, Any] | None = None,
) -> str | None:
    """Classify deterministic authority tier from path-shaped source identifiers."""
    if not normalized_doc:
        return None
    lower = normalized_doc.lower()
    basename = lower.rsplit("/", 1)[-1]
    looks_path = "/" in lower or any(lower.endswith(ext) for ext in (".md", ".txt", ".pdf", ".json", ".jsonl", ".rst"))
    if not looks_path and basename not in _CORE_FILENAMES:
        return None

    meta = metadata if isinstance(metadata, Mapping) else {}
    tier_hint = str(meta.get("tier") or "").strip().lower()
    if tier_hint in {"core", "canonical", "task", "inbox", "daily", "paper", "dream"}:
        return tier_hint

    if basename in _CORE_FILENAMES:
        return "core"
    if "dreaming/" in lower or "/.dreams/" in lower or lower.startswith(".dreams/"):
        return "dream"
    if lower.startswith(("papers/", "topics/papers/")) or "/papers/" in lower or lower.endswith(".pdf"):
        return "paper"
    if lower.startswith("topics/") or "/topics/" in lower:
        return "canonical"
    if lower.startswith("tasks/") or "/tasks/" in lower:
        return "task"
    if lower.startswith("inbox/") or "/inbox/" in lower:
        return "inbox"
    if _DAILY_DATE_RE.search(lower) or lower.startswith(("journal/", "meetings/", "daily/")):
        return "daily"
    return None


def extract_status_hint(metadata: Mapping[str, Any] | None, text: str) -> str | None:
    """Extract an allowlisted status marker from structured metadata or explicit header lines."""
    meta = metadata if isinstance(metadata, Mapping) else {}
    raw_status = meta.get("status")
    if isinstance(raw_status, str):
        candidate = raw_status.strip().lower()
        if candidate in _ALLOWED_STATUSES:
            return candidate
    match = _YAML_STATUS_RE.search(text or "")
    if match:
        candidate = match.group(1).lower()
        if candidate in _ALLOWED_STATUSES:
            return candidate
    return None


def format_channel_summary(source_ranks: Mapping[str, int] | None) -> tuple[str, ...]:
    """Return compact sorted retrieval-channel markers such as ``('bm25#2', 'sem#4')``."""
    if not source_ranks:
        return ()
    entries: list[tuple[int, str]] = []
    for key, label in _CHANNEL_LABELS:
        rank = source_ranks.get(key)
        if isinstance(rank, int) and rank > 0:
            entries.append((rank, f"{label}#{rank}"))
    entries.sort(key=lambda item: item[0])
    return tuple(marker for _, marker in entries)


def build_candidate_meta(candidate: MergedCandidate) -> RerankCandidateMeta:
    """Build normalized listwise reranking metadata from one merged candidate."""
    r = candidate.retrieval
    normalized_doc = normalize_source_path(r.document_id, r.metadata)
    return RerankCandidateMeta(
        document_id=r.document_id,
        normalized_doc=normalized_doc,
        chunk_id=r.chunk_id,
        fact_type=(r.fact_type or "").strip(),
        occurred_start=r.occurred_start,
        occurred_end=r.occurred_end,
        mentioned_at=r.mentioned_at,
        context=r.context,
        tier=classify_source_tier(normalized_doc, r.metadata),
        status=extract_status_hint(r.metadata, r.text),
        channels=format_channel_summary(candidate.source_ranks),
        rrf_rank=getattr(candidate, "rrf_rank", None),
    )


def is_displayable_doc_path(normalized_doc: str | None) -> bool:
    """Return True when ``normalized_doc`` looks like a file path or filename rather than an opaque ID."""
    if not normalized_doc:
        return False
    return "/" in normalized_doc or bool(_DOC_FILE_EXT_RE.search(normalized_doc))


def _format_date_tags(meta: RerankCandidateMeta) -> list[str]:
    tags: list[str] = []
    occ_start = meta.occurred_start
    occ_end = meta.occurred_end
    mentioned = meta.mentioned_at

    if occ_start is not None:
        start_iso = occ_start.strftime("%Y-%m-%d")
        end_iso = occ_end.strftime("%Y-%m-%d") if occ_end is not None else ""
        if end_iso and end_iso != start_iso:
            tags.append(f"event={start_iso}..{end_iso}")
        else:
            tags.append(f"event={start_iso}")
        if mentioned is not None and abs((mentioned.date() - occ_start.date()).days) > 1:
            tags.append(f"recorded={mentioned.strftime('%Y-%m-%d')}")
    elif mentioned is not None:
        tags.append(f"recorded={mentioned.strftime('%Y-%m-%d')}")
    return tags


def _is_redundant_context(context: str | None, normalized_doc: str | None) -> bool:
    if not context or not normalized_doc:
        return False
    ctx_clean = _unquote_source(context).lower()
    doc_clean = normalized_doc.lower()
    basename = doc_clean.rsplit("/", 1)[-1]
    return doc_clean in ctx_clean or (len(basename) >= 5 and basename in ctx_clean)


def _should_emit_fact_type(meta: RerankCandidateMeta) -> bool:
    fact_type = sanitize_prompt_meta(meta.fact_type, max_len=24).lower()
    if not fact_type:
        return False
    if fact_type in {"observation", "opinion"}:
        return True
    return meta.normalized_doc is None and meta.tier is None


def _format_candidate_line(
    index: int,
    document: str,
    meta: RerankCandidateMeta,
    *,
    include_doc_tags: bool,
    skip_context: bool,
    indent: str = "",
) -> str:
    tags: list[str] = []
    if _should_emit_fact_type(meta):
        tags.append(f"type={sanitize_prompt_meta(meta.fact_type, max_len=24)}")
    tags.extend(_format_date_tags(meta))
    if include_doc_tags:
        if meta.tier:
            tags.append(f"tier={meta.tier}")
        if meta.status:
            tags.append(f"status={meta.status}")
        if is_displayable_doc_path(meta.normalized_doc):
            tags.append(f"doc={meta.normalized_doc}")
    if not skip_context and meta.context and not _is_redundant_context(meta.context, meta.normalized_doc):
        ctx = sanitize_prompt_meta(meta.context, max_len=80)
        if ctx:
            tags.append(f"ctx={ctx}")

    body = document.strip().replace("\n", f"\n{indent}  ")
    if tags:
        return f"{indent}m{index}: [{' | '.join(tags)}] {body}"
    return f"{indent}m{index}: {body}"


def format_grouped_candidates(
    documents: list[str],
    metas: list[RerankCandidateMeta] | None,
    *,
    group_by_document: bool = True,
    max_siblings_per_group: int = 4,
    skip_context: bool = False,
) -> str:
    """Render candidate pool cleanly, clustering up to ``max_siblings_per_group`` per document."""
    if metas is None or len(metas) != len(documents):
        return "\n".join(f"m{i}: {doc.strip().replace(chr(10), chr(10) + '  ')}" for i, doc in enumerate(documents))

    doc_indices: dict[str, list[int]] = {}
    for index, meta in enumerate(metas):
        if meta.normalized_doc:
            doc_indices.setdefault(meta.normalized_doc, []).append(index)

    multi_doc_count = sum(1 for indices in doc_indices.values() if len(indices) >= 2)
    use_groups = bool(group_by_document and multi_doc_count >= 2)

    blocks: list[str] = []
    emitted: set[int] = set()
    for index, document in enumerate(documents):
        if index in emitted:
            continue
        meta = metas[index]
        siblings = (
            [idx for idx in doc_indices.get(meta.normalized_doc or "", ()) if idx not in emitted]
            if use_groups and meta.normalized_doc
            else []
        )
        if len(siblings) >= 2:
            chosen = siblings[: max(2, max_siblings_per_group)]
            header_parts = [f"== Doc: {meta.normalized_doc}"]
            flags: list[str] = []
            tier = next((metas[idx].tier for idx in chosen if metas[idx].tier), None)
            status = next((metas[idx].status for idx in chosen if metas[idx].status), None)
            if tier:
                flags.append(f"tier={tier}")
            if status:
                flags.append(f"status={status}")
            if flags:
                header_parts.append(f"[{' | '.join(flags)}]")
            header_parts.append("==")
            lines = [" ".join(header_parts)]
            for idx in chosen:
                lines.append(
                    _format_candidate_line(
                        idx,
                        documents[idx],
                        metas[idx],
                        include_doc_tags=False,
                        skip_context=skip_context,
                        indent="  ",
                    )
                )
                emitted.add(idx)
            blocks.append("\n".join(lines))
        else:
            blocks.append(
                _format_candidate_line(
                    index,
                    document,
                    meta,
                    include_doc_tags=True,
                    skip_context=skip_context,
                    indent="",
                )
            )
            emitted.add(index)
    return "\n".join(blocks)


def apply_document_diversity_cap(
    ranked_ids: list[str],
    id_to_meta: Mapping[str, RerankCandidateMeta],
    *,
    max_per_doc: int,
) -> list[str]:
    """Soft two-pass reorder strictly within ``ranked_ids`` to prevent single-doc crowding.

    Candidates with ``normalized_doc=None`` (such as consolidated observations) are never capped
    by document count so distinct cross-document syntheses keep their LLM rank. Overflow items
    are deferred immediately after the diversified primary slice — never discarded.
    """
    if max_per_doc <= 0 or len(ranked_ids) <= 1:
        return list(ranked_ids)

    primary: list[str] = []
    deferred: list[str] = []
    seen_chunks: set[str] = set()
    doc_counts: dict[str, int] = {}

    for candidate_id in ranked_ids:
        meta = id_to_meta.get(candidate_id)
        if meta is None:
            primary.append(candidate_id)
            continue
        if meta.chunk_id and meta.chunk_id in seen_chunks:
            deferred.append(candidate_id)
            continue
        if meta.normalized_doc and doc_counts.get(meta.normalized_doc, 0) >= max_per_doc:
            deferred.append(candidate_id)
            continue

        primary.append(candidate_id)
        if meta.chunk_id:
            seen_chunks.add(meta.chunk_id)
        if meta.normalized_doc:
            doc_counts[meta.normalized_doc] = doc_counts.get(meta.normalized_doc, 0) + 1

    return [*primary, *deferred]
