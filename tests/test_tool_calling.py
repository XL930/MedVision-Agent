import json
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

import httpx2 as httpx
from openai import OpenAI

from agent import RagConfig, answer_question
from tools.chat import DEFAULT_BASE_URL, DEFAULT_MODEL, Settings
from tools.executor import execute_tool
from tools.registry import REGISTRY, tool_definitions
from tools.tool_chat import ToolConfig


SEGMENTATION = "我的分割实验TP=800、FP=100、FN=200，请计算Dice和IoU。"
TENSOR = "分类模型输出为[4,4]，浮点概率标签形状为[3,5]，请检查是否匹配。"
COUNTS = {"tp": 800, "fp": 100, "fn": 200}


def call(name, arguments, call_id="call-1"):
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}


def model_response(content=None, calls=()):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = list(calls)
    return {
        "id": "mock-completion", "object": "chat.completion", "created": 0, "model": DEFAULT_MODEL,
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if calls else "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


class ExecutorTests(unittest.TestCase):
    def test_registry_exposes_only_three_functions(self):
        definitions = tool_definitions()
        self.assertEqual([item["function"]["name"] for item in definitions],
                         ["segmentation_metrics", "classification_metrics", "check_tensor_shapes"])
        for tool in definitions:
            self.assertFalse(tool["function"]["parameters"]["additionalProperties"])
        result = execute_tool("c", "classification_metrics", '{"tp":1,"fp":0,"fn":0,"tn":1}',
                              user_question="TP=1 FP=0 FN=0 TN=1")
        self.assertEqual(result.result["metrics"]["accuracy"]["value"], 1)

    def test_invalid_and_unregistered_arguments_do_not_execute(self):
        for args in ('[]', '{', '{"tp":true,"fp":0,"fn":1}', '{"tp":0,"fp":-1,"fn":1}',
                     '{"tp":1,"tp":2,"fp":1,"fn":1}', '{"tp":1,"fp":NaN,"fn":1}',
                     '{"tp":1,"fp":1,"fn":1,"extra":0}', '{"tp":1,"fp":1}'):
            with self.subTest(args=args):
                result = execute_tool("c", "segmentation_metrics", args)
                self.assertEqual(result.status, "invalid_arguments")
                self.assertFalse(result.executed)
        result = execute_tool("c", "run_shell", '{"command":"anything"}')
        self.assertEqual(result.status, "unknown_tool")
        self.assertFalse(result.executed)

    def test_float_label_format_and_shape_inputs_are_grounded(self):
        args = {"task": "classification", "label_format": "probabilities",
                "logits_shape": [4, 4], "labels_shape": [3, 5]}
        result = execute_tool("c", "check_tensor_shapes", json.dumps(args), user_question=TENSOR)
        self.assertEqual(result.status, "ok")
        self.assertTrue(result.executed)
        self.assertEqual(result.result["status"], "shape_mismatch")
        self.assertEqual({issue["code"] for issue in result.result["issues"]},
                         {"batch_mismatch", "class_mismatch"})
        args["label_format"] = "indices"
        self.assertFalse(execute_tool("c", "check_tensor_shapes", json.dumps(args),
                                      user_question=TENSOR).executed)

    def test_failed_execution_is_marked_without_leaking_exception(self):
        failing = Mock(side_effect=RuntimeError("internal sensitive error"))
        fake_registry = {"segmentation_metrics": replace(REGISTRY["segmentation_metrics"], function=failing)}
        with patch("tools.executor.REGISTRY", fake_registry):
            result = execute_tool("c", "segmentation_metrics", json.dumps(COUNTS))
        self.assertEqual(result.status, "execution_error")
        self.assertTrue(result.executed)
        self.assertNotIn("internal sensitive error", result.error)


class ToolLoopTests(unittest.TestCase):
    settings = Settings("mock-key", DEFAULT_BASE_URL, DEFAULT_MODEL)

    def setUp(self):
        self.sent = []
        self.retriever = Mock()
        self.retriever.search.return_value = [{
            "id": "local", "filename": "评价指标.md", "section_title": "Dice",
            "text": "参考示例 TP=99、FP=98、FN=97。", "source_links": [], "similarity": 0.2,
        }]

    def run_mock(self, responses, question=SEGMENTATION, **options):
        pending = iter(responses)

        def request_handler(request):
            self.sent.append(json.loads(request.content))
            response = next(pending)
            if isinstance(response, httpx.Response):
                return response
            return httpx.Response(200, json=response)

        def client(**config):
            self.assertEqual(config["max_retries"], 0)
            return OpenAI(**config, http_client=httpx.Client(transport=httpx.MockTransport(request_handler)))

        with patch("tools.chat.OpenAI", side_effect=client):
            return answer_question(self.settings, question, retriever=self.retriever, **options)

    def test_real_sdk_protocol_round_trip_with_mocked_transport(self):
        first = model_response(calls=[call("segmentation_metrics", COUNTS)])
        answer = self.run_mock([first, model_response("Dice 和 IoU 已计算 [S1]。")],
                               tool_config=ToolConfig())
        run = answer.tool_run
        self.assertTrue(answer.rag_enabled)
        self.assertEqual(len(self.sent), 2)
        self.assertEqual(self.sent[0]["tool_choice"], "auto")
        self.assertEqual(len(self.sent[0]["tools"]), 3)
        self.assertEqual(json.loads(self.sent[0]["messages"][-1]["content"])["question"], SEGMENTATION)
        assistant, tool = self.sent[1]["messages"][-2:]
        self.assertEqual(assistant["tool_calls"], first["choices"][0]["message"]["tool_calls"])
        self.assertEqual(tool["tool_call_id"], "call-1")
        self.assertAlmostEqual(json.loads(tool["content"])["result"]["metrics"]["iou"]["value"], 8 / 11)
        self.assertTrue(run.executions[0].executed)
        self.assertEqual(answer.reply.total_tokens, 30)
        self.assertEqual(answer.citations[0].label, "[S1]")

    def test_theory_uses_one_request_and_no_tools(self):
        answer = self.run_mock([model_response("Dice 是重叠度。")], "Dice 的定义是什么？",
                               tool_config=ToolConfig())
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(answer.tool_run.status, "ok")
        self.assertEqual(answer.tool_run.executions, ())

    def test_missing_and_invented_values_prompt_for_input(self):
        cases = ({"tp": 800, "fp": 100}, COUNTS, {"tp": 99, "fp": 98, "fn": 97})
        for arguments in cases:
            with self.subTest(arguments=arguments):
                first = model_response(calls=[call("segmentation_metrics", arguments)])
                answer = self.run_mock([first, model_response("我自行估计了。")], "TP=800、FP=100，算一下。",
                                       tool_config=ToolConfig())
                run = answer.tool_run
                self.assertEqual(run.status, "needs_input")
                self.assertFalse(run.executions[0].executed)
                self.assertIn("请补充或更正", answer.reply.content)
                self.assertNotIn("自行估计", answer.reply.content)

    def test_unknown_tool_is_not_dispatched(self):
        answer = self.run_mock([model_response(calls=[call("arbitrary_python", {"value": 1})]),
                                model_response("声称成功。")], tool_config=ToolConfig())
        self.assertEqual(answer.tool_run.status, "tool_error")
        self.assertEqual(answer.tool_run.executions[0].status, "unknown_tool")
        self.assertFalse(answer.tool_run.executions[0].executed)
        self.assertIn("未成功执行", answer.reply.content)

    def test_repeated_calls_stop_at_limits(self):
        responses = [model_response(calls=[call("segmentation_metrics", COUNTS, f"call-{i}")])
                     for i in range(1, 4)]
        answer = self.run_mock(responses, tool_config=ToolConfig())
        self.assertEqual([req["tool_choice"] for req in self.sent], ["auto", "auto", "none"])
        self.assertEqual(len(answer.tool_run.executions), 2)
        self.assertEqual(len(answer.tool_run.api_rounds), 3)
        self.assertEqual(answer.tool_run.status, "limit_reached")
        with self.assertRaises(ValueError):
            ToolConfig(max_api_requests=4)

    def test_oversized_batch_stops_without_partial_execution(self):
        first = model_response(calls=[call("segmentation_metrics", COUNTS, f"call-{i}") for i in range(3)])
        answer = self.run_mock([first], tool_config=ToolConfig())
        self.assertEqual(answer.tool_run.status, "limit_reached")
        self.assertEqual(len(answer.tool_run.api_rounds[0].requested_tools), 3)
        self.assertEqual(answer.tool_run.executions, ())

    def test_api_error_no_retry_and_audit(self):
        error = httpx.Response(400, json={"error": {"message": "provider detail"}})
        answer = self.run_mock([error], tool_config=ToolConfig())
        self.assertEqual(answer.tool_run.status, "api_error")
        self.assertEqual(len(self.sent), 1)
        self.assertIsNone(answer.reply.total_tokens)
        self.assertIn("HTTP 400", answer.reply.content)

    def test_v1_and_v2_requests_do_not_enable_tools(self):
        first = self.run_mock([model_response("基础回答。")])
        second = self.run_mock([model_response("有来源 [S1]。")], config=RagConfig(enabled=True))
        self.assertFalse(first.rag_enabled)
        self.assertTrue(second.rag_enabled)
        self.assertIsNone(first.tool_run)
        self.assertIsNone(second.tool_run)
        self.assertTrue(all("tools" not in request for request in self.sent))
