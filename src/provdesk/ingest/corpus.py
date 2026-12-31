"""Load the document corpus (Markdown with YAML front matter, PDFs) and chunk it.

Chunking strategy: split on Markdown headings first (a section is a unit of
meaning in registry extracts and regulation summaries), then pack paragraphs up
to ~MAX_WORDS with a one-paragraph overlap. Each chunk keeps its document title
and section as a header, which is embedded with the text ("contextual chunk
header"): a paragraph that says "Since 20 March 2024 the sole shareholder is..."
is useless without knowing which company it is about.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml
from pypdf import PdfReader

from provdesk.models import Chunk
from provdesk.security.injection import instruction_signals, strip_hidden

MAX_WORDS = 140
FRONT_MATTER = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
HEADING = re.compile(r"^(#{1,3})\s+(.+?)\s*$", re.MULTILINE)
REQUIRED = ("id", "title", "kind", "date", "trust")


class CorpusError(ValueError):
    pass


def clean(text: str) -> str:
    """NFKC-normalise and collapse whitespace inside paragraphs, keep paragraph breaks."""
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n")
    paragraphs = [re.sub(r"[ \t]+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    return "\n\n".join(p for p in paragraphs if p)


def parse_markdown(raw: str, path: str = "<memory>") -> tuple[dict[str, Any], str]:
    match = FRONT_MATTER.match(raw)
    if not match:
        raise CorpusError(f"{path}: missing YAML front matter")
    meta = yaml.safe_load(match.group(1)) or {}
    missing = [key for key in REQUIRED if key not in meta]
    if missing:
        raise CorpusError(f"{path}: front matter missing {missing}")
    meta["date"] = str(meta["date"])
    return meta, raw[match.end() :]


def sections(body: str) -> list[tuple[str, str]]:
    """Split a Markdown body into (heading, text) pairs. Text before any heading -> 'Overview'."""
    parts: list[tuple[str, str]] = []
    last_title, last_end = "Overview", 0
    for match in HEADING.finditer(body):
        parts.append((last_title, body[last_end : match.start()]))
        last_title, last_end = match.group(2).strip(), match.end()
    parts.append((last_title, body[last_end:]))
    return [(title, text) for title, text in parts if text.strip()]


def pack(paragraphs: list[str], max_words: int = MAX_WORDS) -> list[str]:
    """Greedy paragraph packing with one paragraph of overlap between windows."""
    windows: list[str] = []
    current: list[str] = []
    words = 0
    for para in paragraphs:
        n = len(para.split())
        if current and words + n > max_words:
            windows.append("\n\n".join(current))
            current = [current[-1]] if len(current) > 1 else []
            words = sum(len(p.split()) for p in current)
        current.append(para)
        words += n
    if current:
        windows.append("\n\n".join(current))
    return windows


def chunk_document(meta: dict[str, Any], body: str) -> list[Chunk]:
    visible, hidden_flags = strip_hidden(body)
    # Signals are computed on the RAW body so hidden instructions are still reported.
    flags = sorted(set(hidden_flags + instruction_signals(body)))
    chunks: list[Chunk] = []
    for title, text in sections(visible):
        paragraphs = clean(text).split("\n\n")
        for window in pack([p for p in paragraphs if p]):
            chunks.append(
                Chunk(
                    id=f"{meta['id']}#{len(chunks)}",
                    doc_id=meta["id"],
                    title=meta["title"],
                    section=title,
                    text=window,
                    kind=meta["kind"],
                    date=meta["date"],
                    jurisdiction=str(meta.get("jurisdiction", "")),
                    entities=list(meta.get("entities") or []),
                    trust=meta["trust"],
                    source=str(meta.get("source", "")),
                    injection_flags=flags,
                )
            )
    return chunks


def pdf_to_markdown(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(f"# Page {i + 1}\n\n{text}" for i, text in enumerate(pages) if text.strip())


def load_corpus(corpus_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    seen: set[str] = set()
    for path in sorted(corpus_dir.glob("*.md")):
        meta, body = parse_markdown(path.read_text(encoding="utf-8"), str(path))
        if meta["id"] in seen:
            raise CorpusError(f"duplicate document id {meta['id']}")
        seen.add(meta["id"])
        chunks.extend(chunk_document(meta, body))
    return chunks


def iter_texts(chunks: Iterable[Chunk]) -> list[str]:
    """Text that gets embedded and keyword-indexed: header + body."""
    return [f"{c.header()}\n{c.text}" for c in chunks]
