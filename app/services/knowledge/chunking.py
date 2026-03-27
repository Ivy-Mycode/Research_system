from __future__ import annotations

import re
from dataclasses import dataclass

from app.core.retrievers.utils import tokenize

DEFAULT_TARGET_CHUNK_TOKENS = 400
DEFAULT_MAX_CHUNK_TOKENS = 550
DEFAULT_CHUNK_OVERLAP_TOKENS = 80
DEFAULT_MIN_CHUNK_TOKENS = 120

HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
LIST_PATTERN = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
TABLE_PATTERN = re.compile(r"^\s*\|.+\|\s*$")
FENCE_PATTERN = re.compile(r"^\s*```")
HTML_COMMENT_PATTERN = re.compile(r"<!--[\s\S]*?-->")
SEPARATOR_PATTERN = re.compile(r"^\s*[-_=]{4,}\s*$")


@dataclass(slots=True)
class StructuredChunk:
    content: str
    title: str
    section_path: str
    chunk_index: int
    token_count: int


@dataclass(slots=True)
class _Block:
    text: str
    title: str
    section_path: str
    kind: str


def count_tokens(text: str) -> int:
    return len(tokenize(text))


def clean_source_text(text: str) -> str:
    cleaned = (text or "").replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    cleaned = HTML_COMMENT_PATTERN.sub("", cleaned)
    lines: list[str] = []
    blank_run = 0
    for raw_line in cleaned.split("\n"):
        line = raw_line.rstrip()
        if SEPARATOR_PATTERN.fullmatch(line):
            continue
        if not line.strip():
            blank_run += 1
            if blank_run <= 2:
                lines.append("")
            continue
        blank_run = 0
        lines.append(line)
    return "\n".join(lines).strip()


def chunk_document_text(
    text: str,
    *,
    source_name: str,
    target_chunk_tokens: int = DEFAULT_TARGET_CHUNK_TOKENS,
    max_chunk_tokens: int = DEFAULT_MAX_CHUNK_TOKENS,
    chunk_overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS,
    min_chunk_tokens: int = DEFAULT_MIN_CHUNK_TOKENS,
) -> list[StructuredChunk]:
    cleaned = clean_source_text(text)
    if not cleaned:
        return []

    effective_min_chunk_tokens = min(min_chunk_tokens, max(1, target_chunk_tokens // 2))
    blocks = _parse_blocks(cleaned, source_name=source_name)
    chunks = _assemble_chunks(
        blocks,
        target_chunk_tokens=target_chunk_tokens,
        max_chunk_tokens=max_chunk_tokens,
        chunk_overlap_tokens=chunk_overlap_tokens,
    )
    merged = _merge_short_chunks(
        chunks,
        max_chunk_tokens=max_chunk_tokens,
        min_chunk_tokens=effective_min_chunk_tokens,
    )
    return [
        StructuredChunk(
            content=chunk.text.strip(),
            title=chunk.title,
            section_path=chunk.section_path,
            chunk_index=index,
            token_count=count_tokens(chunk.text),
        )
        for index, chunk in enumerate(merged)
        if chunk.text.strip()
    ]


def _parse_blocks(text: str, *, source_name: str) -> list[_Block]:
    lines = text.split("\n")
    blocks: list[_Block] = []
    section_stack: list[str] = []
    document_title = source_name
    index = 0

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if not stripped:
            index += 1
            continue

        heading_match = HEADING_PATTERN.match(line)
        if heading_match:
            level = len(heading_match.group(1))
            heading_text = heading_match.group(2).strip()
            if heading_text:
                section_stack = section_stack[: max(0, level - 1)]
                section_stack.append(heading_text)
                if level == 1:
                    document_title = heading_text
            index += 1
            continue

        title = section_stack[-1] if section_stack else document_title
        section_path = " > ".join(section_stack) if section_stack else document_title

        if FENCE_PATTERN.match(line):
            fence_lines = [line]
            index += 1
            while index < len(lines):
                fence_lines.append(lines[index])
                if FENCE_PATTERN.match(lines[index]):
                    index += 1
                    break
                index += 1
            blocks.append(_Block(text="\n".join(fence_lines).strip(), title=title, section_path=section_path, kind="code"))
            continue

        if TABLE_PATTERN.match(line):
            table_lines = [line]
            index += 1
            while index < len(lines) and (TABLE_PATTERN.match(lines[index]) or not lines[index].strip()):
                if lines[index].strip():
                    table_lines.append(lines[index])
                index += 1
            blocks.append(_Block(text="\n".join(table_lines).strip(), title=title, section_path=section_path, kind="table"))
            continue

        if LIST_PATTERN.match(line):
            list_lines = [line]
            index += 1
            while index < len(lines):
                candidate = lines[index]
                if not candidate.strip():
                    if index + 1 < len(lines) and (LIST_PATTERN.match(lines[index + 1]) or candidate.startswith("  ")):
                        list_lines.append(candidate)
                        index += 1
                        continue
                    break
                if LIST_PATTERN.match(candidate) or candidate.startswith("  ") or candidate.startswith("\t"):
                    list_lines.append(candidate)
                    index += 1
                    continue
                break
            blocks.append(_Block(text="\n".join(list_lines).strip(), title=title, section_path=section_path, kind="list"))
            continue

        paragraph_lines = [line]
        index += 1
        while index < len(lines):
            candidate = lines[index]
            if not candidate.strip():
                break
            if HEADING_PATTERN.match(candidate) or FENCE_PATTERN.match(candidate) or TABLE_PATTERN.match(candidate) or LIST_PATTERN.match(candidate):
                break
            paragraph_lines.append(candidate)
            index += 1
        blocks.append(_Block(text="\n".join(paragraph_lines).strip(), title=title, section_path=section_path, kind="paragraph"))

    return [block for block in blocks if block.text.strip()]


def _assemble_chunks(
    blocks: list[_Block],
    *,
    target_chunk_tokens: int,
    max_chunk_tokens: int,
    chunk_overlap_tokens: int,
) -> list[_Block]:
    chunks: list[_Block] = []
    current: _Block | None = None

    def flush() -> None:
        nonlocal current
        if current and current.text.strip():
            chunks.append(current)
        current = None

    for block in blocks:
        block_token_count = count_tokens(block.text)
        if block_token_count > max_chunk_tokens:
            flush()
            chunks.extend(
                _split_large_block(
                    block,
                    max_chunk_tokens=max_chunk_tokens,
                    overlap_tokens=chunk_overlap_tokens,
                )
            )
            continue

        if current is None:
            current = _Block(text=block.text, title=block.title, section_path=block.section_path, kind=block.kind)
            continue

        if current.section_path != block.section_path:
            flush()
            current = _Block(text=block.text, title=block.title, section_path=block.section_path, kind=block.kind)
            continue

        candidate_text = f"{current.text}\n\n{block.text}".strip()
        candidate_tokens = count_tokens(candidate_text)
        if (
            candidate_tokens <= target_chunk_tokens
            or candidate_tokens <= max_chunk_tokens
        ):
            current = _Block(
                text=candidate_text,
                title=current.title or block.title,
                section_path=current.section_path or block.section_path,
                kind=current.kind,
            )
            continue

        flush()
        overlap_text = _tail_overlap_text(chunks[-1].text, chunk_overlap_tokens) if chunks else ""
        next_text = f"{overlap_text}\n\n{block.text}".strip() if overlap_text else block.text
        if count_tokens(next_text) > max_chunk_tokens:
            chunks.extend(
                _split_large_block(
                    _Block(text=next_text, title=block.title, section_path=block.section_path, kind=block.kind),
                    max_chunk_tokens=max_chunk_tokens,
                    overlap_tokens=chunk_overlap_tokens,
                )
            )
            current = None
        else:
            current = _Block(text=next_text, title=block.title, section_path=block.section_path, kind=block.kind)

    flush()
    return chunks


def _split_large_block(
    block: _Block,
    *,
    max_chunk_tokens: int,
    overlap_tokens: int,
) -> list[_Block]:
    units = _split_block_units(block.text, prefer_lines=block.kind in {"code", "list", "table"})
    chunks: list[_Block] = []
    current_units: list[str] = []

    for unit in units:
        candidate_units = current_units + [unit]
        candidate_text = "\n".join(candidate_units).strip()
        if current_units and count_tokens(candidate_text) > max_chunk_tokens:
            chunk_text = "\n".join(current_units).strip()
            if chunk_text:
                chunks.append(
                    _Block(
                        text=chunk_text,
                        title=block.title,
                        section_path=block.section_path,
                        kind=block.kind,
                    )
                )
            overlap_text = _tail_overlap_text(chunk_text, overlap_tokens)
            current_units = [overlap_text, unit] if overlap_text else [unit]
            current_units = [value for value in current_units if value.strip()]
            continue
        current_units = candidate_units

    final_text = "\n".join(current_units).strip()
    if final_text:
        chunks.append(_Block(text=final_text, title=block.title, section_path=block.section_path, kind=block.kind))
    return chunks


def _split_block_units(text: str, *, prefer_lines: bool) -> list[str]:
    if prefer_lines:
        return [line for line in text.split("\n") if line.strip()]

    parts = re.split(r"(?<=[。！？.!?])(?:\s+|(?=\S))|\n+", text)
    units = [part.strip() for part in parts if part.strip()]
    return units or [text]


def _tail_overlap_text(text: str, overlap_tokens: int) -> str:
    if overlap_tokens <= 0:
        return ""
    tokens = tokenize(text)
    if not tokens:
        return ""
    overlap = set(tokens[-overlap_tokens:])
    selected_lines: list[str] = []
    running = 0
    for line in reversed([line for line in text.split("\n") if line.strip()]):
        line_tokens = tokenize(line)
        if not line_tokens:
            continue
        if running > 0 and not (overlap & set(line_tokens)):
            break
        selected_lines.append(line)
        running += len(line_tokens)
        if running >= overlap_tokens:
            break
    return "\n".join(reversed(selected_lines)).strip()


def _merge_short_chunks(
    chunks: list[_Block],
    *,
    max_chunk_tokens: int,
    min_chunk_tokens: int,
) -> list[_Block]:
    if not chunks:
        return []

    merged: list[_Block] = []
    for chunk in chunks:
        chunk_tokens = count_tokens(chunk.text)
        if not merged:
            merged.append(chunk)
            continue

        previous = merged[-1]
        previous_tokens = count_tokens(previous.text)
        combined_text = f"{previous.text}\n\n{chunk.text}".strip()
        combined_tokens = count_tokens(combined_text)
        same_section = previous.section_path == chunk.section_path
        soft_merge_limit = max(max_chunk_tokens + (min_chunk_tokens * 3), max_chunk_tokens * 2)

        if chunk_tokens < min_chunk_tokens and same_section and combined_tokens <= soft_merge_limit:
            merged[-1] = _Block(
                text=combined_text,
                title=previous.title or chunk.title,
                section_path=previous.section_path or chunk.section_path,
                kind=previous.kind,
            )
            continue

        if previous_tokens < min_chunk_tokens and same_section and combined_tokens <= soft_merge_limit:
            merged[-1] = _Block(
                text=combined_text,
                title=previous.title or chunk.title,
                section_path=previous.section_path or chunk.section_path,
                kind=previous.kind,
            )
            continue

        merged.append(chunk)
    return merged
