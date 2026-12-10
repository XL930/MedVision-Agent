import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from rag.build_chunks import build_chunks
from rag.chunking import chunk_document, document_body
from rag.documents import load_documents


class RagTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write(self, name, text, encoding="utf-8"):
        (self.root / name).write_text(text, encoding=encoding)

    def test_chinese_encoding_and_corpus_filter(self):
        self.write("语料.MD", "# 医学图像\n\n## 背景\n\n像素级标注。", "utf-8-sig")
        self.write("薄层.txt", "这里是中文纯文本。")
        self.write(".hidden.md", "隐藏内容")
        self.write("README.md", "项目说明")
        self.write("metadata.txt", "元数据")
        self.write("diagram.svg", "非正文")
        self.write("sources.md", "# 来源索引")
        documents = load_documents(self.root)
        self.assertEqual({doc.filename for doc in documents}, {"语料.MD", "薄层.txt"})
        article = next(doc for doc in documents if doc.filename == "语料.MD")
        chunk = next(chunk_document(article))
        self.assertEqual(chunk.section_title, "背景")
        self.assertEqual(chunk.text, "## 背景\n\n像素级标注。")

    def test_empty_documents_have_zero_stats(self):
        self.write("空白.txt", "  \n\n")
        self.write("只有标题.md", "# 标题\n\n## 小节\n")
        self.write("仅来源.md", "## 资料来源\n\n[论文](https://arxiv.org/abs/1505.04597)")
        output = self.root / "chunks.json"
        stats = build_chunks(self.root, output)
        self.assertEqual(stats, dict(document_count=0, chunk_count=0, average_length=0,
                                     min_length=0, max_length=0))
        self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["chunks"], [])

    def test_full_coverage_and_overlap(self):
        passage = "逐像素比较预测与参考标注，用有效区域掩码排除未知像素。"
        self.write("分割.md", f"## 原理\n\n{passage * 24}\n\n## 案例\n\n{passage * 28}")
        document, = load_documents(self.root)
        body, _ = document_body(document)
        chunks = list(chunk_document(document))
        recovered = ""
        for chunk in chunks:
            self.assertEqual(chunk.text, body[chunk.start_char:chunk.end_char])
            self.assertTrue(300 <= len(chunk.text) <= 500)
            overlap = len(recovered) - chunk.start_char
            if recovered:
                self.assertTrue(50 <= overlap <= 80, overlap)
                self.assertEqual(recovered[-overlap:], chunk.text[:overlap])
            recovered += chunk.text[overlap:]
        self.assertEqual(recovered, body)

    def test_code_and_formulas_are_never_cut(self):
        code = "\x60\x60\x60python\n## 代码内的文字\n" + "print('前景')\n" * 55 + "\x60\x60\x60"
        formula = "$$\n" + r"Dice = \frac{2|P \cap G|}{|P| + |G|}" + "\n$$"
        inline = "$p=1/(1+e^{-z})$"
        phrase = "这里检查模型预测的边界和薄层组织是否连续。"
        self.write("公式.md", f"## 原理\n\n{phrase * 23}{inline}\n\n{formula}\n\n{code}\n\n{phrase * 25}")
        document, = load_documents(self.root)
        text, _ = document_body(document)
        chunks = list(chunk_document(document))
        for protected in (code, formula, inline):
            start = text.index(protected)
            end = start + len(protected)
            self.assertTrue(any(protected in chunk.text for chunk in chunks))
            for chunk in chunks:
                self.assertFalse(start < chunk.start_char < end)
                self.assertFalse(start < chunk.end_char < end)
        self.assertTrue(any(len(chunk.text) > 500 for chunk in chunks))
        self.assertTrue(all("代码内的文字" not in chunk.section_title for chunk in chunks))

    def test_stable_unique_ids_for_repeated_text(self):
        text = "## 同名章节\n\n重复正文。\n\n## 同名章节\n\n重复正文。"
        self.write("甲.md", text)
        self.write("乙.md", text)
        output = self.root / "chunks.json"
        build_chunks(self.root, output)
        original = output.read_bytes()
        build_chunks(self.root, output)
        self.assertEqual(output.read_bytes(), original)
        chunks = json.loads(original)["chunks"]
        self.assertEqual(len({chunk["id"] for chunk in chunks}), len(chunks))
        self.assertEqual(len(chunks), 2)

    def test_references_are_deduplicated_and_never_become_body(self):
        paper = "https://arxiv.org/abs/1505.04597"
        docs = "https://docs.pytorch.org/docs/2.15/data.html"
        self.write("带来源.md", f"## 正文\n\n分割方法。\n\n## 参考文献\n\n{paper}\n"
                              f"### 扩展阅读\n\n[重复]({paper})\n\n## 附记\n\n继续正文。")
        self.write("纯文本.txt", f"正文。\n\n资料来源：\n{docs}\n")
        self.write("无来源.txt", "独立文档。")
        self.write("sources.md", f"| [带来源](./带来源.md) | [同一篇]({paper}) [官方]({docs}) |\n"
                                f"| [不相关](其他.md) | [外文]({docs}) |\n")
        documents = {doc.filename: doc for doc in load_documents(self.root)}
        chunk = next(chunk_document(documents["带来源.md"]))
        self.assertEqual(chunk.source_links, (paper, docs))
        self.assertIn("继续正文", chunk.text)
        self.assertNotIn("扩展阅读", chunk.text)
        self.assertNotIn(paper, chunk.text)
        self.assertEqual(documents["纯文本.txt"].source_links, (docs,))
        self.assertEqual(documents["无来源.txt"].source_links, ())
