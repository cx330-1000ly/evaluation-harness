"""Tiny keyword-based document retriever for the ``search_docs`` tool.

A real project would swap this for BM25/embeddings. The interface is kept
deliberately small so replacing the ranking function is a one-file change.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_ASCII_TOKEN = re.compile(r"[a-zA-Z0-9_]+")
_CJK = re.compile(r"[\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    lower = text.lower()
    tokens = _ASCII_TOKEN.findall(lower)
    # CJK has no spaces; single characters plus bigrams work acceptably for a demo.
    chars = _CJK.findall(lower)
    tokens.extend(chars)
    tokens.extend("".join(pair) for pair in zip(chars, chars[1:]))
    return tokens


@dataclass
class DocChunk:
    source: str
    title: str
    text: str


@dataclass
class DocHit:
    source: str
    title: str
    score: float
    text: str


class DocIndex:
    def __init__(self, root: Path):
        self.root = root
        self.chunks: list[DocChunk] = []
        self._load()

    def _load(self) -> None:
        for path in sorted(self.root.rglob("*.md")):
            raw = path.read_text(encoding="utf-8", errors="replace")
            relative = path.relative_to(self.root).as_posix()
            # Split on level-2 headings; fall back to the whole file.
            parts = re.split(r"(?m)^##\s+", raw)
            if len(parts) == 1:
                self.chunks.append(DocChunk(relative, path.stem, raw.strip()))
                continue
            intro = parts[0].strip()
            if intro:
                self.chunks.append(DocChunk(relative, path.stem, intro[:1500]))
            for part in parts[1:]:
                lines = part.splitlines()
                title = lines[0].strip() if lines else path.stem
                body = "\n".join(lines[1:]).strip()
                if body:
                    self.chunks.append(DocChunk(relative, title, body[:3000]))

    def search(self, query: str, k: int = 3) -> list[DocHit]:
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        query_set = set(query_tokens)
        lowered_query = query.lower().strip()
        hits: list[DocHit] = []
        for chunk in self.chunks:
            haystack = (chunk.title + "\n" + chunk.text).lower()
            tokens = set(tokenize(haystack))
            overlap = query_set & tokens
            # Longer tokens are more informative (e.g. "heap" vs "a").
            score = float(sum(min(len(tok), 12) for tok in overlap))
            if lowered_query and lowered_query in haystack:
                score += 5.0
            if chunk.title.lower() in lowered_query:
                score += 2.0
            if score > 0:
                hits.append(DocHit(chunk.source, chunk.title, score, chunk.text))
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[: max(1, k)]


def format_hits(hits: list[DocHit]) -> str:
    if not hits:
        return "No matching documents. Try broader keywords."
    blocks = []
    for i, hit in enumerate(hits, 1):
        blocks.append(
            f"[{i}] {hit.source} :: {hit.title} (score={hit.score:.1f})\n{hit.text.strip()}"
        )
    return "\n\n".join(blocks)