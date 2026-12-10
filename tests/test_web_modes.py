import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import httpx2 as httpx
from openai import OpenAI
from streamlit.testing.v1 import AppTest

from tools.chat import ChatError, DEFAULT_BASE_URL, DEFAULT_MODEL, Settings
from tools.cloud_budget import ApiBudget


APP = Path(__file__).resolve().parents[1] / "app.py"
BASE = "V1.0 基础问答"
RAG = "V2.0 RAG 知识库增强"
V3 = "V3.0 RAG 与科研工具"


class WebModeTests(TestCase):
    def setUp(self):
        self.requests = []
        self.settings = Settings("unit-test-only", DEFAULT_BASE_URL, DEFAULT_MODEL)
        settings_patch = patch("tools.chat.Settings.from_env_file", return_value=self.settings)
        sdk_patch = patch("tools.chat.OpenAI", side_effect=self.make_client)
        access_patch = patch("tools.cloud_access.require_access")
        budget_patch = patch("tools.cloud_access.configured_budget", return_value=ApiBudget(50, 500_000))
        for patcher in (settings_patch, sdk_patch, access_patch, budget_patch):
            patcher.start()
            self.addCleanup(patcher.stop)

    def make_client(self, **options):
        self.assertEqual(options["max_retries"], 0)
        return OpenAI(**options, http_client=httpx.Client(transport=httpx.MockTransport(self.handle)))

    def handle(self, request):
        data = json.loads(request.content)
        self.requests.append(data)
        last = data["messages"][-1]
        message = last["content"]
        calls = []
        if "模拟连接失败" in message:
            return httpx.Response(503, json={"error": {"message": "test-only"}})
        if last["role"] == "tool":
            response = "已根据工具返回值回答。[S1]"
        elif message.startswith('{"question":'):
            payload = json.loads(message)
            response = "知识库回答。[S2]" if len(payload["references"]) >= 2 else "通用知识回答。"
            question = payload["question"]
            if "tools" in data:
                if "参数不全" in question:
                    calls = [self.tool_call("segmentation_metrics", {"tp": 800})]
                elif "TP=800" in question:
                    calls = [self.tool_call("segmentation_metrics", {"tp": 800, "fp": 100, "fn": 200})]
                elif "TN=90" in question:
                    calls = [self.tool_call("classification_metrics", {"tp": 80, "fp": 10, "fn": 20, "tn": 90})]
                elif "浮点概率标签" in question:
                    calls = [self.tool_call("check_tensor_shapes", {
                        "logits_shape": [4, 4], "labels_shape": [3, 5],
                        "task": "classification", "label_format": "probabilities",
                    })]
        else:
            response = "基础回答。"
        assistant = {"role": "assistant", "content": None if calls else response}
        if calls:
            assistant["tool_calls"] = calls
        return httpx.Response(200, json={
            "id": "local-test", "object": "chat.completion", "created": 0, "model": DEFAULT_MODEL,
            "choices": [{"index": 0, "message": assistant, "finish_reason": "tool_calls" if calls else "length"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })

    @staticmethod
    def tool_call(name, arguments):
        return {"type": "function", "id": f"call-{name}",
                "function": {"name": name, "arguments": json.dumps(arguments)}}

    def test_default_home_examples_prefill_without_submitting(self):
        page = AppTest.from_file(str(APP)).run()
        self.assertEqual(page.sidebar.radio[0].value, V3)
        self.assertIn("3 个科研工具", [item.value for item in page.sidebar.markdown])
        self.assertIn("模型 · deepseek-flash", [item.value for item in page.sidebar.caption])
        self.assertIn("API 已配置 · 尚未验证连接", [item.value for item in page.sidebar.caption])
        examples = [item for item in page.button if item.label != "清空对话"]
        self.assertEqual(len(examples), 4)
        examples[0].click().run()
        field = page.chat_input[0].proto
        self.assertTrue(field.set_value)
        self.assertIn("TP=800", field.value)
        self.assertFalse(self.requests)
        self.assertFalse(page.exception)

    def test_switching_restores_independent_histories_and_uses_same_parameters(self):
        page = AppTest.from_file(str(APP)).run()
        self.assertEqual(page.sidebar.radio[0].value, V3)
        sidebar = [item.value for item in page.sidebar.markdown]
        self.assertIn("10 篇文档 · 33 个片段", sidebar)
        self.assertIn("词表规模 10,951", sidebar)
        self.assertTrue(any("Top-K 3 · 阈值 0.03" in item.value for item in page.sidebar.caption))
        page.chat_input[0].set_value("V3 独立的理论问题").run()
        page.sidebar.radio[0].set_value(BASE).run()
        self.assertEqual(len(page.chat_message), 0)
        page.chat_input[0].set_value("基线问题").run()
        page.sidebar.radio[0].set_value(RAG).run()
        self.assertEqual(len(page.chat_message), 0)
        page.chat_input[0].set_value("Dice和IoU的计算公式是什么？").run()
        page.chat_input[0].set_value("OCT薄层组织在下采样后消失应该如何处理？").run()
        page.sidebar.radio[0].set_value(BASE).run()
        self.assertEqual(len(page.chat_message), 2)
        page.chat_input[0].set_value("仅基线续问").run()

        self.assertEqual(len(self.requests), 5)
        self.assertEqual([len(request["messages"]) for request in self.requests], [2, 2, 2, 4, 4])
        self.assertIn("tools", self.requests[0])
        self.assertTrue(all("tools" not in request for request in self.requests[1:]))
        self.assertEqual(self.requests[4]["messages"][1]["content"], "基线问题")
        self.assertIn("Dice", self.requests[3]["messages"][1]["content"])
        self.assertTrue(json.loads(self.requests[2]["messages"][-1]["content"])["references"])
        for request in self.requests:
            self.assertEqual(request["model"], DEFAULT_MODEL)
            self.assertEqual(request["max_tokens"], 2048)
            self.assertEqual(request["thinking"], {"type": "disabled"})
        page.sidebar.button[0].click().run()
        self.assertEqual(len(page.chat_message), 0)
        page.sidebar.radio[0].set_value(RAG).run()
        self.assertEqual(len(page.chat_message), 4)
        self.assertEqual(len(page.expander), 2)
        page.sidebar.radio[0].set_value(V3).run()
        self.assertEqual(len(page.chat_message), 2)
        self.assertIn("V3 独立的理论问题", [item.value for item in page.markdown])
        self.assertEqual(len(self.requests), 5)
        self.assertFalse(page.exception)

    def test_tool_metric_cards_use_real_return_values_and_preserve_raw_json(self):
        page = AppTest.from_file(str(APP)).run()
        page.chat_input[0].set_value("TP=800、FP=100、FN=200，请计算 Dice 和 IoU。").run()
        page.chat_input[0].set_value("TP=80、FP=10、FN=20、TN=90，请计算二分类指标。").run()
        cards = {metric.label: metric.value for metric in page.metric}
        self.assertEqual(cards, {"Dice": "84.21%", "IoU": "72.73%", "Accuracy": "85.00%",
                                 "Precision": "88.89%", "Recall": "80.00%",
                                 "Specificity": "90.00%", "F1 Score": "84.21%"})
        panels = [panel for panel in page.expander if panel.label == "工具调用记录（1）"]
        self.assertEqual(len(panels), 2)
        self.assertIn("segmentation_metrics", [item.value for item in panels[0].text])
        self.assertIn("classification_metrics", [item.value for item in panels[1].text])
        raw = [json.loads(item.proto.body) for item in panels[0].get("json")]
        self.assertEqual(raw[0], {"tp": 800, "fp": 100, "fn": 200})
        self.assertEqual(raw[1]["metrics"]["dice"]["denominator"], 1900)
        self.assertTrue(any("执行成功 · 已进入 Python" in item.value for item in panels[0].caption))
        self.assertTrue(any("输入 Token 20 · 输出 Token 10" in item.value for item in page.caption))
        self.assertIn("API 已配置 · 本会话连接已验证", [item.value for item in page.sidebar.caption])
        self.assertEqual(len(self.requests), 4)
        self.assertFalse(page.exception)

    def test_shape_issues_and_invalid_tool_arguments_are_visible(self):
        page = AppTest.from_file(str(APP)).run()
        page.chat_input[0].set_value("分类输出 [4,4]，浮点概率标签 [3,5]，请检查。").run()
        page.chat_input[0].set_value("TP=800，参数不全，请计算。").run()
        panels = [panel for panel in page.expander if panel.label == "工具调用记录（1）"]
        self.assertEqual(len(panels), 2)
        self.assertIn("张量形状不匹配", [item.value for item in panels[0].warning])
        self.assertIn("标签批次大小：预期 4，实际 3。", [item.value for item in panels[0].markdown])
        self.assertIn("标签类别数：预期 4，实际 5。", [item.value for item in panels[0].markdown])
        self.assertTrue(any("参数验证失败 · 未进入 Python" in item.value for item in panels[1].caption))
        self.assertTrue(any("缺少参数" in item.value for item in panels[1].error))
        self.assertNotIn("完整 Python 返回值", [item.value for item in panels[1].caption])
        self.assertFalse(page.exception)

    def test_connection_status_distinguishes_unconfigured_failed_and_verified(self):
        with patch("tools.chat.Settings.from_env_file", side_effect=ChatError("请配置 API Key")):
            page = AppTest.from_file(str(APP)).run()
            self.assertIn("API 未配置", [item.value for item in page.sidebar.caption])
            self.assertTrue(page.chat_input[0].disabled)
        self.assertFalse(self.requests)
        page.run()
        page.chat_input[0].set_value("模拟连接失败").run()
        self.assertIn("API 已配置 · 尚未验证连接 · 最近一轮未完成",
                      [item.value for item in page.sidebar.caption])
        page.chat_input[0].set_value("Dice 是什么？").run()
        self.assertIn("API 已配置 · 本会话连接已验证", [item.value for item in page.sidebar.caption])
        self.assertEqual(len(self.requests[-1]["messages"]), 2)
        with patch("tools.chat.Settings.from_env_file",
                   return_value=Settings("new-test-key", DEFAULT_BASE_URL, DEFAULT_MODEL)):
            page.run()
        self.assertIn("API 已配置 · 尚未验证连接", [item.value for item in page.sidebar.caption])
        self.assertFalse(page.exception)

    def test_evidence_panels_distinguish_retrieved_sent_and_cited(self):
        link = "https://arxiv.org/abs/1505.04597"
        hits = [
            {"id": f"chunk-{i}", "filename": f"文档{i}.md", "section_title": f"章节{i}",
             "text": "超预算" * 2500 if i == 1 else f"真实片段{i}", "similarity": 0.3 / i,
             "source_links": [link]}
            for i in range(1, 4)
        ]
        retriever = Mock(chunks=hits, vectorizer=SimpleNamespace(terms=("术语",)))
        retriever.search.return_value = hits
        with patch("rag.retriever.Retriever.open", return_value=retriever):
            page = AppTest.from_file(str(APP)).run()
            page.sidebar.radio[0].set_value(RAG).run()
            page.chat_input[0].set_value("请检索").run()

        panel = page.expander[0]
        self.assertEqual(panel.label, "知识检索结果")
        retrieved, sent, cited = panel.tabs
        self.assertEqual([tab.label for tab in panel.tabs],
                         ["检索命中（3）", "发送给模型（2）", "回答引用（1）"])
        self.assertIn("真实片段2", [item.value for item in retrieved.markdown])
        self.assertTrue(any(link in item.value for item in retrieved.markdown))
        self.assertTrue(any("章节2 · 相似度 0.1500" in item.value for item in retrieved.caption))
        self.assertTrue(any("文档1.md" in item.value for item in retrieved.markdown))
        self.assertFalse(any("文档1.md" in item.value for item in sent.markdown))
        self.assertTrue(any("[S1] 文档2.md" in item.value for item in sent.markdown))
        self.assertTrue(any("[S2] 文档3.md" in item.value for item in cited.markdown))
        self.assertFalse(any("[S1]" in item.value for item in cited.markdown))
        self.assertTrue(any("输入 Token 10 · 输出 Token 5" in item.value for item in page.caption))
        self.assertTrue(any("可能不完整" in item.value for item in page.caption))
        self.assertFalse(page.exception)

    def test_no_hit_has_no_sources(self):
        page = AppTest.from_file(str(APP)).run()
        page.sidebar.radio[0].set_value(RAG).run()
        page.chat_input[0].set_value("今天的天气怎么样？").run()
        panel = page.expander[0]
        self.assertIn("未找到相关知识", panel.label)
        self.assertFalse(panel.tabs)
        self.assertTrue(any("未检索到相关知识库资料" in item.value for item in page.markdown))
        self.assertFalse(any("来源 1" in item.value for item in panel.markdown))
        self.assertEqual(json.loads(self.requests[0]["messages"][-1]["content"])["references"], [])
        self.assertFalse(page.exception)

    def test_missing_index_blocks_only_rag(self):
        with patch("rag.retriever.Retriever.open", side_effect=FileNotFoundError):
            page = AppTest.from_file(str(APP)).run()
            self.assertTrue(page.chat_input[0].disabled)
            page.sidebar.radio[0].set_value(BASE).run()
            page.chat_input[0].set_value("基线仍可用").run()
            page.sidebar.radio[0].set_value(RAG).run()
            self.assertTrue(page.chat_input[0].disabled)
            self.assertTrue(any("可切换至 V1.0" in item.value for item in page.warning))
        self.assertEqual(len(self.requests), 1)
        self.assertFalse(page.exception)
