"""Structure-aware, variable-size semantic chunking using DecisionModel (Jev) or LLM boundaries."""

from __future__ import annotations

import inspect
import json
import logging
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from ..decision_model import DecisionModel, DecisionQuestion

logger = logging.getLogger(__name__)

_RECURSIVE_SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""]
_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_FRONTMATTER_KV_RE = re.compile(r"^\s*[A-Za-z0-9_.-]+\s*[:=]")


@dataclass(frozen=True)
class DocumentBlock:
    """One atomic structural unit inside a document body."""

    index: int
    text: str
    block_type: str  # "prose" | "code" | "table"
    heading: str
    char_start: int
    char_end: int


@dataclass(frozen=True)
class SemanticChunk:
    """Variable-size semantic chunk emitted by :func:`semantic_chunk_document`."""

    text: str
    chunk_type: str  # "frontmatter" | "body"
    heading: str
    char_start: int
    char_end: int


class BoundaryScorer(Protocol):
    """Protocol returning per-boundary split probabilities in ``[0.0, 1.0]``."""

    async def score_boundaries(
        self,
        blocks: Sequence[DocumentBlock],
        *,
        max_chunk_chars: int = 4500,
    ) -> list[float]:
        """Return ``len(blocks) - 1`` split scores where ``score >= threshold`` favors splitting."""


def _recursive_text_split(text: str, max_chars: int) -> list[str]:
    """Deterministic fallback splitter for a single oversized unstructured block."""
    if len(text) <= max_chars:
        return [text]
    for sep in _RECURSIVE_SEPARATORS:
        if sep == "":
            return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]
        if sep not in text:
            continue
        parts = text.split(sep)
        out: list[str] = []
        buf: list[str] = []
        buf_len = 0
        sep_len = len(sep)
        for part in parts:
            add_len = len(part) + (sep_len if buf else 0)
            if buf and buf_len + add_len > max_chars:
                out.append(sep.join(buf))
                buf = [part]
                buf_len = len(part)
            elif len(part) > max_chars:
                if buf:
                    out.append(sep.join(buf))
                    buf = []
                    buf_len = 0
                out.extend(_recursive_text_split(part, max_chars))
            else:
                buf.append(part)
                buf_len += add_len
        if buf:
            out.append(sep.join(buf))
        if all(len(x) <= max_chars for x in out):
            return [x for x in out if x.strip()]
    return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]


_FM_PRIORITY_KEYS = ("title", "date", "created", "updated", "status", "tags", "type", "category")


def format_frontmatter_context_header(frontmatter: str | None, *, max_chars: int = 240) -> str:
    """Distill leading YAML/TOML front matter into a compact single-line context header."""
    if not frontmatter or max_chars <= 0:
        return ""
    lines = [ln.rstrip() for ln in frontmatter.splitlines()]
    # Strip outer --- / +++ / ... fences.
    if lines and lines[0].strip() in ("---", "+++"):
        lines = lines[1:]
    if lines and lines[-1].strip() in ("---", "...", "+++"):
        lines = lines[:-1]

    pairs: dict[str, str] = {}
    order: list[str] = []
    cur_key: str | None = None
    cur_list: list[str] = []

    def _flush_list() -> None:
        nonlocal cur_key, cur_list
        if cur_key is not None and cur_list:
            pairs[cur_key] = ", ".join(cur_list)
        cur_key = None
        cur_list = []

    for raw_ln in lines:
        stripped = raw_ln.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("- ") and cur_key is not None:
            item = stripped[2:].strip().strip("'\"")
            if item:
                cur_list.append(item)
            continue
        kv = re.match(r"^\s*([A-Za-z0-9_.-]+)\s*[:=]\s*(.*)$", raw_ln)
        if not kv:
            continue
        _flush_list()
        key = kv.group(1).strip().lower()
        val = kv.group(2).strip().strip("'\"")
        if key not in pairs:
            order.append(key)
        if not val:
            cur_key = key
            cur_list = []
            pairs.setdefault(key, "")
        else:
            pairs[key] = val.strip("[]")
    _flush_list()

    ordered_keys = [k for k in _FM_PRIORITY_KEYS if k in pairs and pairs[k]]
    for k in order:
        if k not in ordered_keys and pairs.get(k):
            ordered_keys.append(k)
    if not ordered_keys:
        return ""

    parts = [f"{k}={pairs[k]}" for k in ordered_keys]
    prefix = "[Document metadata: "
    suffix = "]"
    inner_budget = max(0, max_chars - len(prefix) - len(suffix))
    body = " | ".join(parts)
    if len(body) > inner_budget:
        body = body[: max(0, inner_budget - 3)].rstrip(" |") + "..."
    return f"{prefix}{body}{suffix}" if body else ""


def _extract_leading_frontmatter(text: str) -> tuple[str | None, str, int]:
    """Extract leading YAML (---) or TOML (+++) front matter if valid key-value metadata exists."""
    if not text:
        return None, "", 0
    leading_ws = len(text) - len(text.lstrip("\ufeff\r\n "))
    sub = text[leading_ws:]
    lines = sub.splitlines(keepends=True)
    if not lines:
        return None, text, 0

    first = lines[0].strip()
    if first == "---":
        close_tokens = ("---", "...")
    elif first == "+++":
        close_tokens = ("+++",)
    else:
        return None, text, 0

    fm_lines = [lines[0]]
    pos = len(lines[0])
    has_kv = False
    for line in lines[1:]:
        fm_lines.append(line)
        pos += len(line)
        stripped = line.strip()
        if stripped in close_tokens:
            if not has_kv:
                return None, text, 0
            fm_text = "".join(fm_lines).strip()
            body_offset = leading_ws + pos
            return fm_text, text[body_offset:], body_offset
        if _FRONTMATTER_KV_RE.match(line):
            has_kv = True
    return None, text, 0


def extract_frontmatter_and_blocks(
    text: str,
    *,
    separate_frontmatter: bool = True,
) -> tuple[str | None, list[DocumentBlock]]:
    """Isolate optional front matter and segment body into atomic Markdown/prose blocks."""
    if not text or not text.strip():
        return None, []

    frontmatter: str | None = None
    body = text
    body_offset = 0
    if separate_frontmatter:
        frontmatter, body, body_offset = _extract_leading_frontmatter(text)

    if not body.strip():
        return frontmatter, []

    lines = body.splitlines(keepends=True)
    raw_units: list[tuple[str, str, int, int]] = []  # (text, block_type, start, end)
    buf: list[str] = []
    buf_start = 0
    buf_type = "prose"
    cursor = 0
    in_fence = False
    fence_char = ""
    fence_len = 0

    def _flush(end_cursor: int) -> None:
        nonlocal buf, buf_type
        if not buf:
            return
        chunk = "".join(buf).strip("\r\n")
        if chunk.strip():
            raw_units.append((chunk, buf_type, body_offset + buf_start, body_offset + end_cursor))
        buf = []
        buf_type = "prose"

    for line in lines:
        line_len = len(line)
        stripped = line.strip()
        fence_match = _FENCE_RE.match(line)

        if in_fence:
            buf.append(line)
            if fence_match and fence_match.group(1)[0] == fence_char and len(fence_match.group(1)) >= fence_len:
                if stripped == fence_match.group(1):
                    in_fence = False
                    _flush(cursor + line_len)
            cursor += line_len
            continue

        if fence_match:
            _flush(cursor)
            in_fence = True
            fence_char = fence_match.group(1)[0]
            fence_len = len(fence_match.group(1))
            buf_type = "code"
            buf_start = cursor
            buf = [line]
            cursor += line_len
            continue

        is_table_line = bool(_TABLE_ROW_RE.match(line))
        if is_table_line:
            if buf_type != "table":
                _flush(cursor)
                buf_type = "table"
                buf_start = cursor
            buf.append(line)
            cursor += line_len
            continue

        if buf_type == "table":
            _flush(cursor)

        if not stripped:
            _flush(cursor)
            cursor += line_len
            continue

        if not buf:
            buf_start = cursor
            buf_type = "prose"
        buf.append(line)
        cursor += line_len

    _flush(cursor)

    # Attach bare heading blocks downward so headings always stay with what they introduce.
    blocks: list[DocumentBlock] = []
    pending_headings: list[str] = []
    pending_start: int | None = None
    active_heading = ""

    for unit_text, unit_type, start, end in raw_units:
        unit_lines = [ln for ln in unit_text.splitlines() if ln.strip()]
        if unit_type == "prose" and unit_lines and all(_HEADING_RE.match(ln) for ln in unit_lines):
            if pending_start is None:
                pending_start = start
            pending_headings.append(unit_text)
            active_heading = _HEADING_RE.match(unit_lines[-1]).group(2).strip()  # type: ignore[union-attr]
            continue

        first_line_match = _HEADING_RE.match(unit_lines[0]) if unit_lines else None
        if first_line_match:
            active_heading = first_line_match.group(2).strip()

        merged_text = unit_text
        merged_start = start
        if pending_headings:
            merged_text = "\n\n".join([*pending_headings, unit_text])
            merged_start = pending_start if pending_start is not None else start
            pending_headings = []
            pending_start = None

        blocks.append(
            DocumentBlock(
                index=len(blocks),
                text=merged_text,
                block_type=unit_type,
                heading=active_heading,
                char_start=merged_start,
                char_end=end,
            )
        )

    if pending_headings:
        orphan_text = "\n\n".join(pending_headings)
        start_pos = pending_start if pending_start is not None else body_offset
        if blocks:
            last = blocks[-1]
            blocks[-1] = DocumentBlock(
                index=last.index,
                text=f"{last.text}\n\n{orphan_text}",
                block_type=last.block_type,
                heading=last.heading,
                char_start=last.char_start,
                char_end=body_offset + len(body),
            )
        else:
            blocks.append(
                DocumentBlock(
                    index=0,
                    text=orphan_text,
                    block_type="prose",
                    heading=active_heading,
                    char_start=start_pos,
                    char_end=body_offset + len(body),
                )
            )

    return frontmatter, blocks


def _iter_block_windows(
    blocks: Sequence[DocumentBlock],
    *,
    max_window_chars: int = 12000,
    overlap_blocks: int = 2,
    max_block_chars: int = 1400,
) -> list[tuple[int, int]]:
    """Build sliding ``(start_idx, end_idx)`` block windows ensuring every boundary appears."""
    n = len(blocks)
    if n <= 1:
        return []
    windows: list[tuple[int, int]] = []
    start = 0
    while start < n - 1:
        used = 0
        end = start
        while end < n:
            block_len = min(len(blocks[end].text), max_block_chars) + 48
            if end >= start + 2 and used + block_len > max_window_chars:
                break
            used += block_len
            end += 1
        if end < start + 2 and start + 2 <= n:
            end = start + 2
        windows.append((start, end))
        if end >= n:
            break
        step = max(1, (end - start) - overlap_blocks)
        start += step
    return windows


def _clamp_block_for_prompt(text: str, max_chars: int) -> str:
    """Keep block head and tail visible when a single block is huge."""
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.65)
    tail = max_chars - head - 24
    return f"{text[:head]}\n...[truncated]...\n{text[-max(40, tail) :]}"


class DecisionModelBoundaryScorer:
    """Score candidate block boundaries using Hindsight's :class:`DecisionModel` (Jev/SystemOne)."""

    def __init__(
        self,
        client: DecisionModel,
        *,
        max_window_chars: int = 24000,
        overlap_blocks: int = 2,
        max_block_chars: int = 1800,
        default_max_chunk_chars: int = 4500,
        scope: str = "decision_chunk_boundary",
    ) -> None:
        self._client = client
        self._max_window_chars = max_window_chars
        self._overlap_blocks = overlap_blocks
        self._max_block_chars = max_block_chars
        self._default_max_chunk_chars = default_max_chunk_chars
        self._scope = scope

    async def score_boundaries(
        self,
        blocks: Sequence[DocumentBlock],
        *,
        max_chunk_chars: int | None = None,
    ) -> list[float]:
        """Score every boundary ``b_i`` between ``blocks[i]`` and ``blocks[i+1]`` in batched calls."""
        n = len(blocks)
        if n <= 1:
            return []

        limit = int(max_chunk_chars or self._default_max_chunk_chars)
        buckets: list[list[float]] = [[] for _ in range(n - 1)]
        for start, end in _iter_block_windows(
            blocks,
            max_window_chars=self._max_window_chars,
            overlap_blocks=self._overlap_blocks,
            max_block_chars=self._max_block_chars,
        ):
            parts = [
                f"Chunking budget: each retrieval chunk MUST remain semantically cohesive and NO MORE THAN {limit} characters. "
                f"Each block header shows its true character length; prefer splitting at natural logical or topic shifts "
                f"so chunks do not exceed {limit} characters."
            ]
            for idx in range(start, end):
                blk = blocks[idx]
                head_tag = f" | heading: {blk.heading}" if blk.heading else ""
                body = _clamp_block_for_prompt(blk.text, self._max_block_chars)
                parts.append(f"[Block {idx} | {len(blk.text)} chars{head_tag}]\n{body}")
            state = "\n\n---\n\n".join(parts)

            questions: dict[str, DecisionQuestion] = {}
            approx_run_chars = 0
            last_heading = blocks[start].heading
            for boundary_idx in range(start, end - 1):
                blk = blocks[boundary_idx]
                if blk.heading and blk.heading != last_heading:
                    approx_run_chars = len(blk.text)
                    last_heading = blk.heading
                else:
                    approx_run_chars += len(blk.text) + (2 if approx_run_chars else 0)
                nxt = boundary_idx + 1
                next_len = len(blocks[nxt].text)
                questions[f"b_{boundary_idx}"] = DecisionQuestion(
                    type="noul",
                    instructions=(
                        f"Evaluate boundary between [Block {boundary_idx}] ({len(blk.text)} chars; "
                        f"~{approx_run_chars} chars since section start) and [Block {nxt}] ({next_len} chars). "
                        f"Target chunk cap: no more than {limit} chars. "
                        f"Should a new retrieval chunk start at [Block {nxt}] because it introduces a distinct topic/"
                        f"section OR breaks a long span cleanly before exceeding {limit} chars?"
                    ),
                )

            try:
                answers = await self._client.ask_all(state, questions, scope=self._scope)
            except Exception as exc:
                logger.warning("DecisionModel boundary scoring failed open (%s): %s", type(exc).__name__, exc)
                continue

            for boundary_idx in range(start, end - 1):
                ans = answers.get(f"b_{boundary_idx}")
                if ans is not None and ans.noul is not None:
                    buckets[boundary_idx].append(min(1.0, max(0.0, float(ans.noul))))

        return [sum(vals) / len(vals) if vals else 0.0 for vals in buckets]


_LLM_CHUNK_SYSTEM_PROMPT = (
    "You segment Markdown or prose documents into semantically cohesive retrieval chunks. "
    "Blocks that continue the same topic, workflow, or explanation stay together in one chunk, "
    "while obeying the per-chunk character ceiling stated by the user (prefer splitting cleanly before exceeding it). "
    "Distinct topics, unrelated sub-subjects, or major section shifts begin a new chunk. "
    'Return ONLY JSON matching {"split_before": [<integer block indices>]}.'
)


def _parse_split_before_json(raw: str, valid_start: int, valid_end: int) -> set[int]:
    """Parse ``split_before`` integer indices defensively, ignoring out-of-range entries."""
    cleaned = (raw or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.S).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.S)
    payload_str = match.group(0) if match else cleaned
    parsed = json.loads(payload_str)
    items = parsed.get("split_before", []) if isinstance(parsed, dict) else []
    out: set[int] = set()
    for val in items:
        try:
            idx = int(val)
        except (TypeError, ValueError):
            continue
        if valid_start <= idx <= valid_end:
            out.add(idx)
    return out


class LLMBoundaryScorer:
    """LumberChunker-style LLM boundary detector asking once per window for ``split_before``."""

    def __init__(
        self,
        llm_or_caller: Any,
        *,
        max_window_chars: int = 28000,
        overlap_blocks: int = 2,
        max_block_chars: int = 900,
        max_completion_tokens: int = 1200,
        default_max_chunk_chars: int = 4500,
    ) -> None:
        self._llm = llm_or_caller
        self._max_window_chars = max_window_chars
        self._overlap_blocks = overlap_blocks
        self._max_block_chars = max_block_chars
        self._max_completion_tokens = max_completion_tokens
        self._default_max_chunk_chars = default_max_chunk_chars

    async def _invoke(self, messages: list[dict[str, str]]) -> str:
        call_attr = getattr(self._llm, "call", None)
        if callable(call_attr):
            resp = await call_attr(
                messages=messages,
                scope="retain_semantic_chunking",
                temperature=0.0,
                max_completion_tokens=self._max_completion_tokens,
                skip_validation=True,
            )
            return str(getattr(resp, "content", resp) or "")
        caller: Callable[[list[dict[str, str]]], Awaitable[str]] = self._llm
        return str(await caller(messages) or "")

    async def score_boundaries(
        self,
        blocks: Sequence[DocumentBlock],
        *,
        max_chunk_chars: int | None = None,
    ) -> list[float]:
        """Ask the LLM which blocks begin a new semantic chunk in each window."""
        n = len(blocks)
        if n <= 1:
            return []

        limit = int(max_chunk_chars or self._default_max_chunk_chars)
        scores = [0.0] * (n - 1)
        for start, end in _iter_block_windows(
            blocks,
            max_window_chars=self._max_window_chars,
            overlap_blocks=self._overlap_blocks,
            max_block_chars=self._max_block_chars,
        ):
            lines = []
            for idx in range(start, end):
                blk = blocks[idx]
                preview = _clamp_block_for_prompt(blk.text, self._max_block_chars)
                head_tag = f" (heading: {blk.heading})" if blk.heading else ""
                lines.append(f"[Block {idx}]{head_tag} ({len(blk.text)} chars):\n{preview}")
            user_prompt = (
                f"Document blocks {start}..{end - 1}. Keep each chunk semantically cohesive and NO MORE THAN {limit} characters "
                f"(exact char counts appear in every block header; split at logical boundaries before exceeding {limit} chars). "
                f"Choose block indices in [{start + 1}..{end - 1}] where a new chunk should begin.\n\n"
                + "\n\n---\n\n".join(lines)
            )
            messages = [
                {"role": "system", "content": _LLM_CHUNK_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
            try:
                raw = await self._invoke(messages)
                chosen = _parse_split_before_json(raw, start + 1, end - 1)
                for split_block_idx in chosen:
                    scores[split_block_idx - 1] = 1.0
            except Exception as exc:
                logger.warning("LLM semantic chunking failed open (%s): %s", type(exc).__name__, exc)
        return scores


def segment_blocks_by_scores(
    frontmatter: str | None,
    blocks: Sequence[DocumentBlock],
    split_probs: Sequence[float],
    *,
    min_chars: int = 250,
    hard_max_chars: int = 4500,
    split_threshold: float = 0.55,
    overflow_min_score: float = 0.15,
) -> list[SemanticChunk]:
    """Group blocks into variable-size :class:`SemanticChunk` items using boundary probabilities."""
    chunks: list[SemanticChunk] = []
    if frontmatter:
        chunks.append(
            SemanticChunk(
                text=frontmatter,
                chunk_type="frontmatter",
                heading="frontmatter",
                char_start=0,
                char_end=len(frontmatter),
            )
        )

    n = len(blocks)
    if n == 0:
        return chunks

    def _emit_range(s: int, e_excl: int) -> None:
        text = "\n\n".join(blocks[k].text for k in range(s, e_excl))
        heading = next((blocks[k].heading for k in range(s, e_excl) if blocks[k].heading), "")
        c_start = blocks[s].char_start
        c_end = blocks[e_excl - 1].char_end
        if len(text) <= hard_max_chars:
            chunks.append(
                SemanticChunk(text=text, chunk_type="body", heading=heading, char_start=c_start, char_end=c_end)
            )
            return
        # Oversized single block fallback: preserve heading prefix on sub-pieces when safe.
        pieces = _recursive_text_split(text, hard_max_chars)
        offset = c_start
        for piece in pieces:
            chunks.append(
                SemanticChunk(
                    text=piece,
                    chunk_type="body",
                    heading=heading,
                    char_start=offset,
                    char_end=min(c_end, offset + len(piece)),
                )
            )
            offset += len(piece)

    soft_floor = int(0.55 * hard_max_chars)
    decayed_floor = max(overflow_min_score, split_threshold * 0.55)

    run_start = 0
    while run_start < n:
        cur_len = len(blocks[run_start].text)
        idx = run_start + 1
        best_seam: tuple[float, int] | None = None

        while idx < n:
            next_block_len = len(blocks[idx].text)
            proposed_len = cur_len + 2 + next_block_len
            prob = float(split_probs[idx - 1]) if (idx - 1) < len(split_probs) else 0.0

            if cur_len >= min_chars:
                seam_key = (round(prob, 6), idx)
                if best_seam is None or seam_key > best_seam:
                    best_seam = seam_key

            if proposed_len > hard_max_chars:
                if best_seam is not None and best_seam[0] >= overflow_min_score:
                    split_at = best_seam[1]
                    _emit_range(run_start, split_at)
                    run_start = split_at
                else:
                    _emit_range(run_start, idx)
                    run_start = idx
                break

            effective_threshold = split_threshold
            if cur_len >= soft_floor and hard_max_chars > soft_floor:
                progress = min(1.0, (cur_len - soft_floor) / max(1.0, float(hard_max_chars - soft_floor)))
                effective_threshold = split_threshold - progress * (split_threshold - decayed_floor)

            if cur_len >= min_chars and prob >= effective_threshold:
                _emit_range(run_start, idx)
                run_start = idx
                break

            cur_len = proposed_len
            idx += 1
        else:
            _emit_range(run_start, n)
            run_start = n

    # Merge a tiny trailing orphan body chunk into the previous body chunk when it fits cleanly.
    body_start_idx = 1 if chunks and chunks[0].chunk_type == "frontmatter" else 0
    if len(chunks) - body_start_idx >= 2:
        prev_chunk = chunks[-2]
        last_chunk = chunks[-1]
        if (
            prev_chunk.chunk_type == "body"
            and last_chunk.chunk_type == "body"
            and len(last_chunk.text) < min_chars
            and len(prev_chunk.text) + 2 + len(last_chunk.text) <= hard_max_chars
        ):
            chunks[-2] = SemanticChunk(
                text=f"{prev_chunk.text}\n\n{last_chunk.text}",
                chunk_type="body",
                heading=prev_chunk.heading or last_chunk.heading,
                char_start=prev_chunk.char_start,
                char_end=last_chunk.char_end,
            )
            chunks.pop()

    return chunks


async def semantic_chunk_document(
    text: str,
    *,
    scorer: BoundaryScorer,
    min_chars: int = 250,
    hard_max_chars: int = 4500,
    split_threshold: float = 0.55,
    separate_frontmatter: bool = True,
) -> list[SemanticChunk]:
    """Run Stage A block tokenization, Stage B boundary scoring, and Stage C variable grouping."""
    frontmatter, blocks = extract_frontmatter_and_blocks(text, separate_frontmatter=separate_frontmatter)
    if not blocks:
        return segment_blocks_by_scores(
            frontmatter,
            [],
            [],
            min_chars=min_chars,
            hard_max_chars=hard_max_chars,
            split_threshold=split_threshold,
        )
    params = inspect.signature(scorer.score_boundaries).parameters
    accepts_cap = "max_chunk_chars" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    split_probs = (
        await scorer.score_boundaries(blocks, max_chunk_chars=hard_max_chars)
        if accepts_cap
        else await scorer.score_boundaries(blocks)
    )
    return segment_blocks_by_scores(
        frontmatter,
        blocks,
        split_probs,
        min_chars=min_chars,
        hard_max_chars=hard_max_chars,
        split_threshold=split_threshold,
    )
