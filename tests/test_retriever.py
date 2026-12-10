import json
import unittest
from math import log, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from rag.retriever import Retriever, cosine_similarity
from rag.vectorizer import TfidfVectorizer, tokenize


class VectorizerTests(unittest.TestCase):
    def test_chinese_ngrams_and_intact_technical_terms(self):
        self.assertEqual(tokenize("薄层组织 U‑Net CrossEntropyLoss Ｓｏｆｔｍａｘ"),
                         ["薄层", "层组", "组织", "薄层组", "层组织",
                          "u-net", "crossentropyloss", "softmax"])

    def test_smoothed_idf_and_sublinear_tf(self):
        vectorizer, matrix = TfidfVectorizer.fit_transform(["Dice Dice IoU", "Dice"])
        dice = vectorizer.vocabulary["dice"]
        iou = vectorizer.vocabulary["iou"]
        self.assertAlmostEqual(vectorizer.idf[dice], 1.0)
        self.assertAlmostEqual(vectorizer.idf[iou], 1 + log(3 / 2))
        self.assertAlmostEqual(matrix[0, dice] / matrix[1, dice], 1 + log(2))
        self.assertEqual(matrix[1, iou], 0.0)
        np.testing.assert_array_equal(vectorizer.transform(["未知问题", ""]), np.zeros((2, 2)))

    def test_cosine_formula_and_zero_vectors(self):
        docs = np.array([[2, 0], [1, 1], [0, 0]])
        np.testing.assert_allclose(cosine_similarity(docs, [3, 0]), [1, 1 / sqrt(2), 0])
        np.testing.assert_array_equal(cosine_similarity(docs, [0, 0]), [0, 0, 0])
        with self.assertRaises(ValueError):
            cosine_similarity(docs, [1])


class RetrieverTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.chunks = self.root / "chunks.json"
        self.index = self.root / "tfidf_index.npz"

    @staticmethod
    def chunk(chunk_id, text):
        return {"id": chunk_id, "filename": "分割.md", "section_title": "评价",
                "text": text, "source_links": ["https://arxiv.org/abs/1606.04797"]}

    def write_chunks(self, *chunks):
        self.chunks.write_text(json.dumps({"chunks": chunks}, ensure_ascii=False), encoding="utf-8")

    def open(self, **options):
        return Retriever.open(self.chunks, self.index, **options)

    def test_top_k_threshold_and_metadata(self):
        primary = self.chunk("a", "Dice IoU")
        self.write_chunks(primary, self.chunk("b", "Dice 边界距离"),
                          self.chunk("c", "独立内容"), self.chunk("d", "Dice IoU"))
        retriever = self.open()
        results = retriever.search("Dice IoU")
        self.assertEqual([item["id"] for item in results], ["a", "d", "b"])
        self.assertEqual({key: results[0][key] for key in primary}, primary)
        self.assertAlmostEqual(results[0]["similarity"], results[1]["similarity"])
        self.assertGreater(results[1]["similarity"], results[2]["similarity"])
        self.assertEqual(len(retriever.search("Dice IoU", k=1)), 1)
        threshold = (results[1]["similarity"] + results[2]["similarity"]) / 2
        self.assertEqual(len(retriever.search("Dice IoU", min_score=threshold)), 2)

    def test_index_can_reload_without_fitting(self):
        self.write_chunks(self.chunk("a", "Dice IoU"))
        first = self.open()
        with patch.object(TfidfVectorizer, "fit_transform", side_effect=AssertionError("refitted")):
            loaded = self.open()
        self.assertEqual(loaded.vectorizer.terms, first.vectorizer.terms)
        np.testing.assert_array_equal(loaded.vectorizer.idf, first.vectorizer.idf)
        np.testing.assert_array_equal(loaded.vectors, first.vectors)
        self.assertEqual(loaded.search("IoU"), first.search("IoU"))

    def test_changed_chunks_and_bad_cache_are_rebuilt(self):
        self.write_chunks(self.chunk("a", "Dice"))
        self.open()
        self.write_chunks(self.chunk("b", "OCT 薄层组织"))
        with patch.object(TfidfVectorizer, "fit_transform", wraps=TfidfVectorizer.fit_transform) as fit:
            updated = self.open()
            fit.assert_called_once()
        self.assertEqual(updated.search("Dice"), [])
        self.index.write_bytes(b"invalid index")
        self.assertEqual(self.open().search("OCT")[0]["id"], "b")
        self.assertEqual(self.open(rebuild=True).search("OCT")[0]["id"], "b")

    def test_empty_unrelated_and_invalid_inputs(self):
        self.write_chunks(self.chunk("a", "Dice IoU"))
        retriever = self.open()
        for query in ("", "  ", "？？", "今天的天气怎么样？", "zzunknown"):
            with self.subTest(query=query):
                self.assertEqual(retriever.search(query, min_score=0), [])
        with self.assertRaises(TypeError):
            retriever.search(None)
        for k in (0, -1, True, 1.0):
            with self.subTest(k=k), self.assertRaises(ValueError):
                retriever.search("Dice", k=k)
        for threshold in (-0.01, 1.01, float("nan")):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                retriever.search("Dice", min_score=threshold)
        self.write_chunks()
        self.assertEqual(self.open().search("Dice"), [])
        self.write_chunks(self.chunk("a", "Dice"), self.chunk("a", "IoU"))
        with self.assertRaisesRegex(ValueError, "unique"):
            self.open()
