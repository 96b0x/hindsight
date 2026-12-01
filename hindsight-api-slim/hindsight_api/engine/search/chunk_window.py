"""Query-centered extractive chunk windowing, section selection, and neighbor stitching."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def tokenize_terms(text: str, *, min_len: int = 2) -> list[str]:
    """Tokenize text into lowercased word tokens (Unicode-aware, length >= min_len)."""
    if not text:
        return []
    return [tok for tok in _WORD_RE.findall(text.casefold()) if len(tok) >= min_len]


def _term_weight(term: str, idf_weights: Mapping[str, float] | None) -> float:
    return float(idf_weights.get(term, 1.0)) if idf_weights is not None else 1.0


def extract_query_centered_window(
    text: str,
    query_terms: set[str],
    *,
    anchor_terms: set[str] | None = None,
    idf_weights: Mapping[str, float] | None = None,
    max_chars: int = 500,
) -> str:
    """Extract the highest query-density ``max_chars`` span instead of a blind prefix."""
    cleaned = (text or "").strip()
    if max_chars <= 0 or not cleaned:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned

    anchors = anchor_terms or set()
    if not query_terms and not anchors:
        return cleaned[:max_chars].rstrip()

    step = max(35, max_chars // 10)
    limit_start = len(cleaned) - max_chars
    best_start = 0
    best_score = (-1.0, -1.0)

    def _window_score(start_pos: int) -> tuple[float, float]:
        span = cleaned[start_pos : start_pos + max_chars]
        span_lower = span.casefold()
        win_toks = set(tokenize_terms(span_lower))
        matched_q = win_toks & query_terms
        q_score = sum(3.0 * _term_weight(tok, idf_weights) for tok in matched_q)
        a_score = sum(0.4 * _term_weight(tok, idf_weights) for tok in (win_toks & anchors))
        primary = q_score + a_score
        if primary <= 0.0:
            return (0.0, 0.0)
        # Tie-breaker: center matched query terms slightly left-of-center (~0.35 * max_chars) so
        # the trailing answer immediately following query keywords fits inside the span.
        offsets = [span_lower.find(tok) for tok in matched_q]
        offsets = [off for off in offsets if off >= 0]
        if not offsets:
            return (primary, 0.0)
        mean_ratio = (sum(offsets) / len(offsets)) / max(1, len(span))
        centering = -abs(mean_ratio - 0.35)
        return (primary, centering)

    candidate_starts = list(range(0, max(1, limit_start + 1), step))
    if limit_start > 0 and limit_start % step != 0:
        candidate_starts.append(limit_start)

    for start in candidate_starts:
        sc = _window_score(start)
        if sc > best_score:
            best_score = sc
            best_start = start

    if best_score[0] <= 0.0:
        return cleaned[:max_chars].rstrip()

    # Snap backwards up to 80 chars to a clean newline/sentence boundary when primary score stays lossless.
    if best_start > 0:
        search_lo = max(0, best_start - 80)
        snapped: int | None = None
        nl = cleaned.rfind("\n", search_lo, best_start)
        if nl != -1:
            snapped = nl + 1
        else:
            for sep in (". ", "! ", "? "):
                pos = cleaned.rfind(sep, search_lo, best_start)
                if pos != -1:
                    cand = pos + len(sep)
                    if snapped is None or cand > snapped:
                        snapped = cand
        if snapped is not None and snapped < best_start:
            snap_primary = _window_score(snapped)[0]
            if snap_primary >= best_score[0] - 1e-6:
                best_start = snapped

    return cleaned[best_start : best_start + max_chars].rstrip()


def extract_head_and_query_window(
    text: str,
    query_terms: set[str],
    *,
    anchor_terms: set[str] | None = None,
    idf_weights: Mapping[str, float] | None = None,
    head_chars: int = 160,
    max_chars: int = 500,
) -> str:
    """Keep leading header/date prefix intact when late-chunk query spans need extraction."""
    cleaned = (text or "").strip()
    if max_chars <= 0 or not cleaned:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned

    anchors = anchor_terms or set()

    def _span_score(span: str) -> float:
        toks = set(tokenize_terms(span))
        return sum(3.0 * _term_weight(t, idf_weights) for t in (toks & query_terms)) + sum(
            0.4 * _term_weight(t, idf_weights) for t in (toks & anchors)
        )

    prefix = cleaned[:max_chars].rstrip()
    best_span = extract_query_centered_window(
        cleaned,
        query_terms,
        anchor_terms=anchors,
        idf_weights=idf_weights,
        max_chars=max_chars,
    )
    if _span_score(best_span) <= _span_score(prefix) + 1e-6:
        return prefix

    head = cleaned[:head_chars].rstrip()
    tail_budget = max(0, max_chars - len(head) - 5)
    if tail_budget < 80:
        return prefix
    tail_window = extract_query_centered_window(
        cleaned[head_chars:],
        query_terms,
        anchor_terms=anchors,
        idf_weights=idf_weights,
        max_chars=tail_budget,
    )
    if not tail_window:
        return prefix
    return f"{head}\n...\n{tail_window}"[:max_chars].rstrip()


def select_best_section_index(
    query_terms: set[str],
    fact_terms: set[str],
    sections: Sequence[tuple[str, str]],
    *,
    idf_weights: Mapping[str, float] | None = None,
) -> int:
    """Pick the section index with highest IDF-weighted query (2.5x) + fact (1.0x) match."""
    if not sections:
        return 0
    best_idx = 0
    best_score = -1.0
    for idx, (heading, body) in enumerate(sections):
        toks = set(tokenize_terms(f"{heading}\n{body}"))
        score = sum(2.5 * _term_weight(tok, idf_weights) for tok in (toks & query_terms)) + sum(
            1.0 * _term_weight(tok, idf_weights) for tok in (toks & fact_terms)
        )
        if score > best_score:
            best_score = score
            best_idx = idx
    return best_idx


def stitch_adjacent_chunk_window(
    primary_text: str,
    prev_text: str | None,
    next_text: str | None,
    query_terms: set[str],
    *,
    neighbor_char_cap: int = 600,
    idf_weights: Mapping[str, float] | None = None,
) -> str:
    """Attach the strongest query-overlapping adjacent chunk window within ``neighbor_char_cap``."""
    base = (primary_text or "").strip()
    if neighbor_char_cap <= 0:
        return base

    candidates: list[tuple[float, int, str, str]] = []
    # Check next first (tie priority=1), then prev (tie priority=0), preferring higher weighted query overlap.
    for priority, label, raw in ((1, "next", next_text), (0, "prev", prev_text)):
        if not raw or not raw.strip():
            continue
        toks = set(tokenize_terms(raw))
        overlap = toks & query_terms
        if not overlap:
            continue
        score = sum(_term_weight(tok, idf_weights) for tok in overlap)
        candidates.append((score, priority, label, raw))

    if not candidates:
        return base

    candidates.sort(reverse=True)
    _, _, chosen_label, chosen_raw = candidates[0]
    snippet = extract_query_centered_window(
        chosen_raw,
        query_terms,
        idf_weights=idf_weights,
        max_chars=neighbor_char_cap,
    )
    if not snippet:
        return base
    if chosen_label == "prev":
        return f"[Adjacent chunk]\n{snippet}\n\n{base}"
    return f"{base}\n[Adjacent chunk]\n{snippet}"


def stitch_complementary_section_window(
    primary_text: str,
    sections: Sequence[tuple[str, str]],
    primary_idx: int,
    query_terms: set[str],
    *,
    seen_indices: set[int] | None = None,
    neighbor_char_cap: int = 600,
    idf_weights: Mapping[str, float] | None = None,
    locality_bonus: float = 1.15,
) -> tuple[str, int | None]:
    """Attach the strongest complementary section (adjacent or non-adjacent) in the same document.

    Prefers sections covering query terms missing from ``primary_text`` while preserving an
    adjacent locality bonus so contiguous sections win ties cleanly.
    """
    base = (primary_text or "").strip()
    if neighbor_char_cap <= 0 or not sections or not query_terms:
        return base, None

    blocked = set(seen_indices or ())
    blocked.add(primary_idx)
    primary_toks = set(tokenize_terms(base))
    missing_terms = query_terms - primary_toks

    best_key: tuple[int, float, float, int, int] | None = None
    best_idx: int | None = None
    best_text = ""

    for idx, (heading, body) in enumerate(sections):
        if idx in blocked:
            continue
        raw = (body or "").strip()
        if not raw:
            continue
        toks = set(tokenize_terms(f"{heading}\n{raw}"))
        total_overlap = toks & query_terms
        if not total_overlap:
            continue

        is_adj = 1 if abs(idx - primary_idx) == 1 else 0
        mult = locality_bonus if is_adj else 1.0
        missing_score = sum(_term_weight(t, idf_weights) for t in (toks & missing_terms)) * mult
        total_score = sum(_term_weight(t, idf_weights) for t in total_overlap) * mult
        adj_pref = 2 if idx == primary_idx + 1 else (1 if idx == primary_idx - 1 else 0)
        cand_key = (is_adj, missing_score, total_score, adj_pref, -idx)
        if best_key is None or cand_key > best_key:
            best_key = cand_key
            best_idx = idx
            best_text = raw

    if best_idx is None or not best_text:
        return base, None

    target_terms = missing_terms if any(t in missing_terms for t in tokenize_terms(best_text)) else query_terms
    snippet = extract_query_centered_window(
        best_text,
        target_terms,
        anchor_terms=query_terms,
        idf_weights=idf_weights,
        max_chars=neighbor_char_cap,
    )
    if not snippet:
        return base, None
    label = "[Adjacent chunk]" if abs(best_idx - primary_idx) == 1 else "[Sibling section]"
    if best_idx < primary_idx and abs(best_idx - primary_idx) == 1:
        return f"{label}\n{snippet}\n\n{base}", best_idx
    return f"{base}\n{label}\n{snippet}", best_idx
