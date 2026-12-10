"""Prefer heading and paragraph boundaries and protect Markdown syntax."""

import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from hashlib import sha256

from .documents import Document, LINK


MIN_LENGTH = 300
MAX_LENGTH = 500
MIN_OVERLAP = 50
MAX_OVERLAP = 80

PROTECTED = re.compile(
    r"(?m)^ {0,3}(?P<fence>\x60{3,}|~{3,})[^\n]*(?:\n|\Z)"
    r"(?s:.*?)(?:^ {0,3}(?P=fence)(?:\x60*|~*)[ \t]*(?=\n|\Z)|\Z)"
    r"|(?m:^(?: {4}|\t)[^\n]+(?:\n(?:[ \t]*\n)*(?: {4}|\t)[^\n]*)*)"
    r"|(?m:^ {0,3}#{1,6}[ \t]+[^\n]+)"
    r"|(?<!\\)\$\$(?s:.*?)\$\$|\\\[(?s:.*?)\\\]"
    r"|(?<![\x60])(?P<ticks>\x60+)(?!\x60)[^\n]+?(?P=ticks)(?!\x60)"
    r"|(?<![\\$])\$(?!\$)(?:\\.|[^\n$\\])+\$(?!\$)|\\\((?:\\.|[^\n\\])*?\\\)"
    r"|" + LINK.pattern
)
PARAGRAPH = re.compile(r"\n[ \t]*\n+")
SENTENCE = re.compile(r"[。！？!?；;]+[」』”’）)]*|[.](?=\s|$)")
SAFE_CUT = re.compile(r"(?<=[\u3400-\u9fff])|(?=[\u3400-\u9fff])|(?<=\s)|(?=\s)")


@dataclass(frozen=True)
class Chunk:
    id: str
    filename: str
    section_title: str
    start_char: int
    end_char: int
    text: str
    source_links: tuple[str, ...]


def boundaries(text: str) -> tuple[list[int], list[int], list[int]]:
    protected = [match.span() for match in PROTECTED.finditer(text)]
    starts = [start for start, _ in protected]

    def allowed(position: int) -> bool:
        index = bisect_right(starts, position) - 1
        return index < 0 or not (protected[index][0] < position < protected[index][1])

    paragraphs = [match.end() for match in PARAGRAPH.finditer(text) if allowed(match.end())]
    sentences = [match.end() for match in SENTENCE.finditer(text) if allowed(match.end())]
    safe = {0, len(text), *paragraphs, *sentences}
    safe.update(position for span in protected for position in span)
    safe.update(match.start() for match in SAFE_CUT.finditer(text) if allowed(match.start()))
    return paragraphs, sentences, sorted(safe)


def chunk_spans(text: str, headings: list[int]):
    """Yield half-open offsets into the document body after reference removal."""
    paragraphs, sentences, safe = boundaries(text)
    tiers = (headings, paragraphs, sentences, safe)

    def candidates(tier, low, high):
        return tier[bisect_left(tier, low):bisect_right(tier, high)]

    def overlap_start(start, end):
        low, high = max(start + 1, end - MAX_OVERLAP), end - MIN_OVERLAP
        for tier in tiers:
            options = candidates(tier, low, high)
            if options:
                return min(options, key=lambda point: abs(end - point - 65))
        return end

    start = previous_end = 0
    while previous_end < len(text):
        limit = min(start + MAX_LENGTH, len(text))
        if limit == len(text):
            end = limit
        else:
            preferred_min = max(start + MIN_LENGTH, previous_end + 1)
            end = None
            for tier in tiers:
                for point in reversed(candidates(tier, preferred_min, limit)):
                    remaining = len(text) - overlap_start(start, point)
                    # Leave space for one normal chunk or for two chunks with overlap.
                    if MIN_LENGTH <= remaining <= MAX_LENGTH or remaining >= 2 * MIN_LENGTH - MIN_OVERLAP:
                        end = point
                        break
                if end is not None:
                    break
            if end is None:
                end = next((options[-1] for tier in tiers
                            if (options := candidates(tier, previous_end + 1, limit))), None)
            if end is None:
                # A single code block, formula, or word can exceed the target length.
                end = safe[bisect_right(safe, previous_end)]

        yield start, end
        if end == len(text):
            break
        start = overlap_start(start, end)
        previous_end = end


def document_body(document: Document) -> tuple[str, list[int]]:
    parts = []
    starts = []
    offset = 0
    for section in document.sections:
        text = f"{section.heading}\n\n{section.text}" if section.heading else section.text
        parts.append(text)
        starts.append(offset)
        offset += len(text) + 2
    return "\n\n".join(parts), starts


def chunk_document(document: Document):
    body, headings = document_body(document)
    for start, end in chunk_spans(body, headings):
        text = body[start:end]
        if not text.strip():
            continue
        first = bisect_right(headings, start) - 1
        last = bisect_right(headings, end - 1)
        title = " / ".join(section.title for section in document.sections[first:last])
        identity = "\0".join((document.filename, str(start), str(end), text))
        yield Chunk(
            sha256(identity.encode("utf-8")).hexdigest(),
            document.filename, title, start, end, text, document.source_links,
        )
