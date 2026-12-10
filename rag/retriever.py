"""Persist and search the local TF-IDF corpus using cosine similarity."""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

from .vectorizer import TfidfVectorizer


DEFAULT_K = 3
DEFAULT_MIN_SCORE = 0.03
INDEX_VERSION = 2
CHUNKS_PATH = Path(__file__).with_name("chunks.json")
INDEX_PATH = Path(__file__).with_name("tfidf_index.npz")


def cosine_similarity(vectors: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Compare each document row with the query. Zero vectors score zero."""
    vectors = np.asarray(vectors, dtype=np.float64)
    query = np.asarray(query, dtype=np.float64)
    if vectors.ndim != 2 or query.ndim != 1 or vectors.shape[1] != query.size:
        raise ValueError("Incompatible document and query vector dimensions")
    denominator = np.linalg.norm(vectors, axis=1) * np.linalg.norm(query)
    scores = np.divide(vectors @ query, denominator, out=np.zeros(len(vectors)),
                       where=denominator > 0)
    return np.clip(scores, -1.0, 1.0)


def _save_index(path, fingerprint, vectorizer, vectors):
    temporary_path = None
    try:
        with NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
            np.savez_compressed(temporary, version=INDEX_VERSION, fingerprint=fingerprint,
                                terms=np.asarray(vectorizer.terms, dtype=str),
                                idf=vectorizer.idf, vectors=vectors)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _read_chunks(raw: bytes) -> list[dict]:
    payload = json.loads(raw)
    chunks = payload.get("chunks") if isinstance(payload, dict) else None
    if not isinstance(chunks, list):
        raise ValueError("Chunk file must contain a chunks list")
    ids = set()
    for chunk in chunks:
        if (not isinstance(chunk, dict)
                or not all(isinstance(chunk.get(key), str)
                           for key in ("id", "filename", "section_title", "text"))
                or not isinstance(chunk.get("source_links"), list)
                or not all(isinstance(link, str) for link in chunk["source_links"])):
            raise ValueError("Invalid chunk fields")
        if not chunk["id"] or chunk["id"] in ids:
            raise ValueError("Chunk IDs must be non-empty and unique")
        ids.add(chunk["id"])
    return chunks


def _index_text(chunk: dict) -> str:
    title = re.sub(r"^\d+[_-]", "", Path(chunk["filename"]).stem).replace("_", " ")
    return f"{title}\n{chunk['section_title']}\n{chunk['text']}"


class Retriever:
    def __init__(self, chunks, vectorizer, vectors):
        self.chunks = chunks
        self.vectorizer = vectorizer
        self.vectors = vectors
        if (vectors.shape != (len(chunks), len(vectorizer.terms))
                or not np.isfinite(vectors).all() or np.any(vectors < 0)):
            raise ValueError("Invalid TF-IDF document vectors")

    @classmethod
    def open(cls, chunks_path: Path = CHUNKS_PATH, index_path: Path = INDEX_PATH, *,
             rebuild: bool = False):
        if chunks_path.resolve() == index_path.resolve():
            raise ValueError("Chunk and index paths must differ")
        raw = chunks_path.read_bytes()
        chunks = _read_chunks(raw)
        fingerprint = sha256(raw).hexdigest()
        if not rebuild and index_path.exists():
            try:
                with np.load(index_path, allow_pickle=False) as index:
                    if index["version"].item() == INDEX_VERSION and index["fingerprint"].item() == fingerprint:
                        vectorizer = TfidfVectorizer(index["terms"].tolist(), index["idf"])
                        return cls(chunks, vectorizer, index["vectors"])
            except (BadZipFile, EOFError, KeyError, OSError, TypeError, ValueError):
                # The chunk file is the source of truth. Replace unusable caches.
                pass

        vectorizer, vectors = TfidfVectorizer.fit_transform([_index_text(chunk) for chunk in chunks])
        retriever = cls(chunks, vectorizer, vectors)
        _save_index(index_path, fingerprint, vectorizer, vectors)
        return retriever

    def search(self, query: str, k: int = DEFAULT_K, min_score: float = DEFAULT_MIN_SCORE) -> list[dict]:
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        if not 0 <= min_score <= 1:
            raise ValueError("min_score must be between 0 and 1")
        query_vector = self.vectorizer.transform([query])[0]
        if not np.any(query_vector):
            return []
        scores = cosine_similarity(self.vectors, query_vector)
        selected = [i for i in np.argsort(-scores, kind="stable")
                    if scores[i] > 0 and scores[i] >= min_score][:k]
        return [{**self.chunks[i], "similarity": float(scores[i])} for i in selected]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?")
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE)
    parser.add_argument("--chunks", type=Path, default=CHUNKS_PATH)
    parser.add_argument("--index", type=Path, default=INDEX_PATH)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    retriever = Retriever.open(args.chunks, args.index, rebuild=args.rebuild)
    result = (retriever.search(args.query, args.k, args.min_score) if args.query is not None else
              {"chunks": len(retriever.chunks), "vocabulary_size": len(retriever.vectorizer.terms),
               "vector_shape": list(retriever.vectors.shape)})
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
