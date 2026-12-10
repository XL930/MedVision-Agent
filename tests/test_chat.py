import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import httpx2 as httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI
from streamlit.testing.v1 import AppTest

from tools.chat import DEFAULT_BASE_URL, DEFAULT_MODEL, SYSTEM_PROMPT_FILE, ChatError, Reply, Settings, ask


class ChatTests(TestCase):
    settings = Settings("unit-test-only", DEFAULT_BASE_URL, DEFAULT_MODEL)

    @patch("tools.chat.OpenAI")
    def test_sdk_arguments_and_response(self, sdk):
        create = sdk.return_value.__enter__.return_value.chat.completions.create
        create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="回答"), finish_reason="stop")],
            model=DEFAULT_MODEL,
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )
        reply = ask(self.settings, [], "问题", max_tokens=200)
        create.assert_called_once_with(
            model=DEFAULT_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_FILE.read_bytes().decode("utf-8")},
                {"role": "user", "content": "问题"},
            ],
            max_tokens=200,
            extra_body={"thinking": {"type": "disabled"}},
        )
        self.assertEqual(sdk.call_args.kwargs["max_retries"], 0)
        self.assertEqual((reply.content, reply.total_tokens), ("回答", 15))

    def test_sdk_serializes_full_prompt_on_every_turn(self):
        requests = []

        def handle(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={
                "id": "local-test", "object": "chat.completion", "created": 0,
                "model": DEFAULT_MODEL,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "回答"},
                             "finish_reason": "stop"}],
            })

        def client(**options):
            return OpenAI(**options, http_client=httpx.Client(transport=httpx.MockTransport(handle)))

        history = [
            {"role": "user", "content": "第一问"},
            {"role": "assistant", "content": "回答", "reply": object()},
        ]
        with patch("tools.chat.OpenAI", side_effect=client):
            ask(self.settings, [], "第一问")
            ask(self.settings, history, "第二问")

        system = {"role": "system", "content": SYSTEM_PROMPT_FILE.read_bytes().decode("utf-8")}
        self.assertEqual([request["max_tokens"] for request in requests], [2048, 2048])
        self.assertEqual(requests[0]["messages"], [system, {"role": "user", "content": "第一问"}])
        self.assertEqual(requests[1]["messages"], [
            system,
            {"role": "user", "content": "第一问"},
            {"role": "assistant", "content": "回答"},
            {"role": "user", "content": "第二问"},
        ])

    @patch("tools.chat.OpenAI")
    def test_api_errors_are_sanitized(self, sdk):
        create = sdk.return_value.__enter__.return_value.chat.completions.create
        request = httpx.Request("POST", DEFAULT_BASE_URL)
        errors = [(APITimeoutError(request=request), "超时"),
                  (APIConnectionError(request=request), "无法连接")]
        for status in (400, 401, 402, 403, 404, 429, 500):
            response = httpx.Response(status, request=request)
            errors.append((APIStatusError("provider-detail", response=response, body=None), str(status)))
        for error, expected in errors:
            with self.subTest(expected=expected):
                create.reset_mock(side_effect=True)
                create.side_effect = error
                with self.assertRaisesRegex(ChatError, expected) as caught:
                    ask(self.settings, [], "问题")
                self.assertNotIn("provider-detail", str(caught.exception))
                create.assert_called_once()

    @patch("tools.cloud_access.require_access")
    @patch("tools.chat.Settings.from_env_file")
    @patch("tools.chat.ask")
    def test_page_multiturn_failure_and_reset(self, mock_ask, load_settings, access):
        load_settings.return_value = self.settings
        sent = []

        def answer(settings, history, question):
            sent.append([{k: msg[k] for k in ("role", "content")} for msg in history]
                        + [{"role": "user", "content": question}])
            if question == "失败的问题":
                raise ChatError("API 返回 HTTP 429。")
            return Reply("回答", DEFAULT_MODEL, 0.1, 10, 5, 15, "length")

        mock_ask.side_effect = answer
        from tools.cloud_budget import ApiBudget
        limiter = patch("tools.cloud_access.configured_budget", return_value=ApiBudget(50, 500_000))
        limiter.start()
        self.addCleanup(limiter.stop)
        page = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
        page.sidebar.radio[0].set_value("V1.0 基础问答").run()
        mock_ask.assert_not_called()
        page.chat_input[0].set_value("第一问").run()
        self.assertTrue(any("耗时 0.10 秒 · 输入 Token 10 · 输出 Token 5" in item.value
                            for item in page.caption))
        self.assertTrue(any("可能不完整" in item.value for item in page.caption))
        page.chat_input[0].set_value("第二问").run()
        self.assertEqual(sum("可能不完整" in item.value for item in page.caption), 2)
        self.assertEqual(sent[1], [
            {"role": "user", "content": "第一问"},
            {"role": "assistant", "content": "回答"},
            {"role": "user", "content": "第二问"},
        ])
        page.chat_input[0].set_value("失败的问题").run()
        self.assertIn("429", page.error[0].value)
        self.assertEqual(len(page.session_state["history"]), 4)
        page.sidebar.button[0].click().run()
        self.assertEqual(page.session_state["history"], [])
        self.assertEqual(mock_ask.call_count, 3)
        self.assertFalse(page.exception)
