from __future__ import annotations

import hashlib
import re
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

import yaml

from .models import Document


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "nav", "footer"}:
            self.hidden += 1

    def handle_endtag(self, tag):
        if tag in {"script", "style", "nav", "footer"} and self.hidden:
            self.hidden -= 1

    def handle_data(self, data):
        if not self.hidden and data.strip():
            self.parts.append(data.strip())


def fetch_public_text(url: str, timeout: int = 30) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "university-rag-research/0.1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        charset = response.headers.get_content_charset() or "utf-8"
        content = response.read().decode(charset, errors="replace")
        content_type = response.headers.get_content_type()
    if content_type == "text/html":
        parser = _TextExtractor()
        parser.feed(content)
        content = "\n".join(parser.parts)
    return re.sub(r"[ \t]+", " ", content).strip()


def chunk_text(text: str, words: int = 220, overlap: int = 40) -> list[str]:
    tokens = text.split()
    if not tokens:
        return []
    step = max(1, words - overlap)
    return [" ".join(tokens[start:start + words]) for start in range(0, len(tokens), step)]


def ingest_manifest(path: str | Path) -> list[Document]:
    manifest = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    output: list[Document] = []
    for source in manifest.get("sources", []):
        raw = fetch_public_text(source["url"])
        checksum = hashlib.sha256(raw.encode()).hexdigest()[:12]
        for index, chunk in enumerate(chunk_text(raw, manifest.get("chunk_words", 220),
                                                 manifest.get("chunk_overlap", 40)), 1):
            output.append(Document(
                id=f"{source['id']}-{checksum}-{index:04d}",
                title=source["title"], text=chunk, url=source["url"],
                issuing_office=source["issuing_office"], authority_rank=source["authority_rank"],
                published_date=source["published_date"], effective_from=source["effective_from"],
                effective_to=source.get("effective_to"), academic_term=source.get("academic_term"),
                version=source["version"], topic=source.get("topic", "general"),
            ))
    return output

