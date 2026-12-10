"""Prepare a bounded, explicitly structured reference payload for the model."""

import json
from dataclasses import asdict, dataclass
from typing import Iterable


DEFAULT_CONTEXT_CHARS = 6000


@dataclass(frozen=True)
class Reference:
    label: str
    chunk_id: str
    filename: str
    section_title: str
    text: str
    source_links: tuple[str, ...]
    similarity: float


def json_data(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def build_context(hits: Iterable[dict], *,
                  max_chars: int = DEFAULT_CONTEXT_CHARS) -> tuple[tuple[Reference, ...], str]:
    """Return references and their JSON array; the limit includes all metadata."""
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 2:
        raise ValueError("max_chars must be an integer of at least 2")

    references = []
    serialized = []
    used = 2  # Array brackets.
    for hit in hits:
        reference = Reference(
            f"[S{len(references) + 1}]", hit["id"], hit["filename"], hit["section_title"],
            hit["text"], tuple(hit["source_links"]), float(hit["similarity"]),
        )
        item = json_data(asdict(reference))
        cost = len(item) + bool(serialized)
        if used + cost > max_chars:
            continue
        references.append(reference)
        serialized.append(item)
        used += cost
    return tuple(references), "[" + ",".join(serialized) + "]"
