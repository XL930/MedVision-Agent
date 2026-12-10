import json
import unittest
from unittest.mock import patch

from agent import RagConfig, answer_question
from comparison_experiment import QUESTIONS
from rag.retriever import Retriever
from tools.chat import DEFAULT_BASE_URL, DEFAULT_MODEL, Reply, Settings


class RagRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever = Retriever.open()
        cls.questions = {question_id: question for question_id, question, _ in QUESTIONS}
        cls.settings = Settings("unit-test-only", DEFAULT_BASE_URL, DEFAULT_MODEL)

    def mock_answer(self, question_id, ask):
        ask.return_value = Reply("模拟回答 [S2]。", DEFAULT_MODEL, 0.1, 20, 5, 25, "stop")
        result = answer_question(self.settings, self.questions[question_id],
                                 config=RagConfig(enabled=True), retriever=self.retriever)
        ask.assert_called_once()
        payload = json.loads(ask.call_args.args[2])
        self.assertEqual(payload["question"], self.questions[question_id])
        self.assertEqual(len(payload["references"]), 3)
        return result, payload["references"]

    @patch("agent.ask")
    def test_mask_interpolation_sends_thin_layer_risk_in_top_three(self, ask):
        result, refs = self.mock_answer("T01", ask)
        matched, = [ref for ref in refs if "下采样的采样点可能跳过" in ref["text"]]
        self.assertEqual(matched["label"], "[S2]")
        self.assertIn("最近邻", matched["text"])
        self.assertIn("薄层组织，导致该类完全消失", matched["text"])
        self.assertIn("图像与掩码插值", matched["section_title"])
        self.assertTrue(matched["source_links"])
        self.assertEqual(result.citations[0].chunk_id, matched["chunk_id"])

    @patch("agent.ask")
    def test_oct_sends_differential_and_no_forced_pixel_rule(self, ask):
        result, refs = self.mock_answer("T03", ask)
        matched, = [ref for ref in refs if "**真实零厚度**" in ref["text"]]
        for criterion in ("**标注错误**", "**栅格化或重采样丢失**",
                          "不要未经确认强制补一个像素", "低信号或遮挡导致无法判断"):
            self.assertIn(criterion, matched["text"])
        self.assertIn("OCT", matched["filename"])
        self.assertEqual(result.citations[0].chunk_id, matched["chunk_id"])
        self.assertIn("不要认定成因", ask.call_args.kwargs["additional_system_prompt"])

    def test_other_retrieval_topics_remain_available(self):
        for question_id, filename_prefix in (("T02", "06_"), ("T04", "08_"), ("T05", "05_")):
            with self.subTest(question_id=question_id):
                hits = self.retriever.search(self.questions[question_id])
                self.assertTrue(any(hit["filename"].startswith(filename_prefix) for hit in hits))
        self.assertEqual(self.retriever.search("今天的天气怎么样？"), [])
