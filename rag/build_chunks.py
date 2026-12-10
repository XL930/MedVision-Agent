"""Run with python -m rag.build_chunks from the project root."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

from .chunking import chunk_document
from .documents import load_documents


ROOT = Path(__file__).resolve().parents[1]


def build_chunks(knowledge_dir: Path, output: Path) -> dict:
    documents = load_documents(knowledge_dir)
    chunks = [chunk for document in documents for chunk in chunk_document(document)]
    lengths = [len(chunk.text) for chunk in chunks]
    payload = {
        "stats": {
            "document_count": len(documents),
            "chunk_count": len(chunks),
            "average_length": round(mean(lengths), 2) if lengths else 0,
            "min_length": min(lengths, default=0),
            "max_length": max(lengths, default=0),
        },
        "chunks": [asdict(chunk) for chunk in chunks],
    }

    temporary_path = None
    try:
        with NamedTemporaryFile(mode="w", dir=output.parent, encoding="utf-8",
                                newline="\n", delete=False) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(payload, temporary, ensure_ascii=False, indent=2)
            temporary.write("\n")
        temporary_path.replace(output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return payload["stats"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--knowledge-dir", type=Path, default=ROOT / "knowledge")
    parser.add_argument("--output", type=Path, default=ROOT / "rag" / "chunks.json")
    args = parser.parse_args()
    print(json.dumps(build_chunks(args.knowledge_dir, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
