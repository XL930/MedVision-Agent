"""Read corpus files and extract sections and declared references."""

import re
import stat
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit


LINK = re.compile(r"\[[^\]\n]+\]\(\s*(?:<([^>\n]+)>|((?:[^()\s]|\([^()\n]*\))+))\s*\)")
BARE_URL = re.compile(r"https?://[^\s<>\x60，。；]+", re.IGNORECASE)
HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*$")
FENCE = re.compile(r"^ {0,3}(\x60{3,}|~{3,})(.*)$")
REFERENCE_HEADINGS = {"资料来源", "参考资料", "参考文献", "来源", "来源链接", "来源与用途",
                      "references", "sources", "bibliography"}
NON_BODY_FILES = {"source", "sources", "readme", "index", "metadata", "manifest",
                  "license", "changelog", "contributing", "来源索引", "资料来源"}


@dataclass(frozen=True)
class Section:
    title: str
    text: str
    heading: str = ""


@dataclass(frozen=True)
class Document:
    filename: str
    sections: tuple[Section, ...]
    source_links: tuple[str, ...]


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def links(text: str):
    for match in LINK.finditer(text):
        yield match.group(1) or match.group(2)


def source_urls(text: str):
    candidates = [*links(text), *(
        match.group().rstrip(".,;)]") for match in BARE_URL.finditer(LINK.sub("", text))
    )]
    for value in candidates:
        try:
            url = urlsplit(value)
            if url.scheme in {"http", "https"} and url.hostname and not url.username:
                yield value
        except ValueError:
            continue


def read_source_index(root: Path) -> dict[str, list[str]]:
    index_path = root / "sources.md"
    index: dict[str, list[str]] = {}
    if index_path.is_file():
        for line in read_text(index_path).splitlines():
            if not line.lstrip().startswith("|"):
                continue
            first_cell = line.split("|", 2)[1]
            destination = next(links(first_cell), "")
            if not destination or "://" in destination:
                continue
            filename = unquote(destination).removeprefix("./")
            index.setdefault(filename, []).extend(source_urls(line))
    return index


def split_sections(text: str, file_title: str, markdown: bool) -> tuple[list[Section], list[str]]:
    sections = []
    references = []
    lines = []
    title = file_title
    heading_line = ""
    reference_level = None
    fence = ""
    math_end = ""

    def flush():
        content = "".join(lines).strip("\n")
        if content.strip():
            if reference_level is None:
                sections.append(Section(title, content, heading_line))
            else:
                references.extend(source_urls(content))
        lines.clear()

    for line in text.splitlines(keepends=True):
        raw = line.rstrip("\n")
        stripped = raw.strip()
        marker = FENCE.match(raw) if markdown else None
        if fence:
            if marker and marker[1][0] == fence[0] and len(marker[1]) >= len(fence) and not marker[2].strip():
                fence = ""
        elif math_end:
            if stripped == math_end:
                math_end = ""
        elif marker:
            fence = marker[1]
        elif markdown and stripped in {"$$", r"\["}:
            math_end = "$$" if stripped == "$$" else r"\]"
        elif markdown and (heading := HEADING.match(raw)):
            flush()
            level = len(heading[1])
            title = re.sub(r"\s+#+$", "", heading[2]).strip()
            heading_line = raw
            if title.rstrip("：:").casefold() in REFERENCE_HEADINGS:
                reference_level = level
            elif reference_level is not None and level <= reference_level:
                reference_level = None
            continue
        elif not markdown and stripped.rstrip("：:").casefold() in REFERENCE_HEADINGS:
            flush()
            reference_level = 1
            continue
        lines.append(line)
    flush()
    return sections, references


def load_documents(root: Path) -> list[Document]:
    index = read_source_index(root)
    documents = []
    for path in sorted(root.iterdir(), key=lambda item: item.name):
        if (path.name.startswith(".") or path.suffix.lower() not in {".md", ".txt"}
                or path.stem.casefold() in NON_BODY_FILES or path.is_symlink() or not path.is_file()):
            continue
        hidden = getattr(path.stat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_HIDDEN
        if hidden:
            continue
        sections, references = split_sections(read_text(path), path.stem, path.suffix.lower() == ".md")
        if sections:
            urls = dict.fromkeys([*references, *index.get(path.name, ())])
            documents.append(Document(path.name, tuple(sections), tuple(urls)))
    return documents
