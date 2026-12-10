import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from tools.chat import ChatError, Settings, request_completion
from tools.cloud_budget import ApiBudget, BudgetExceeded, limit_api_requests, service_budget


APP = Path(__file__).resolve().parents[1] / "app.py"


class CloudBudgetTests(unittest.TestCase):
    def test_secrets_mapping_loads_without_env_file(self):
        with patch.dict(os.environ, {}, clear=True):
            result = Settings.from_env_file(Path("no-test-env"), cloud_values={
                "OPENAI_API_KEY": "dummy-from-secrets",
                "OPENAI_MODEL": "deepseek-flash",
            })
            self.assertEqual(result.api_key, "dummy-from-secrets")
        with patch.dict(os.environ, {"OPENAI_API_KEY": "dummy-from-process"}, clear=True):
            self.assertEqual(Settings.from_env_file(Path("no-test-env")).api_key, "dummy-from-process")

    def test_parallel_reservations_cannot_exceed_budget(self):
        budget = ApiBudget(4, 1700)
        ready = Barrier(2)

        def competing_request():
            try:
                reservation = budget.reserve([], 1024, {})
            except BudgetExceeded:
                reservation = None
            ready.wait(timeout=5)
            if reservation is not None:
                budget.settle(reservation, Mock(prompt_tokens=20, completion_tokens=30, total_tokens=50))
            return reservation is not None

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sum(pool.map(lambda _: competing_request(), range(2))), 1)
        self.assertEqual(budget.snapshot(), (3, 1650))

    def test_shared_quota_blocks_before_sdk_on_next_transport_request(self):
        budget = ApiBudget(1, 10_000)
        with patch("tools.chat.OpenAI") as sdk, limit_api_requests(budget):
            create = sdk.return_value.__enter__.return_value.chat.completions.create
            create.return_value.usage = Mock(prompt_tokens=55, completion_tokens=20, total_tokens=75)
            settings = Settings("dummy", "https://api.deepseek.com", "deepseek-flash")
            request_completion(settings, [{"role": "user", "content": "test"}], 256)
            with self.assertRaisesRegex(ChatError, "请求次数"):
                request_completion(settings, [{"role": "user", "content": "tool follow-up"}], 256)
        create.assert_called_once()
        self.assertEqual(budget.snapshot(), (0, 9925))

    def test_process_budget_is_shared_and_requires_restart_to_reconfigure(self):
        with patch("tools.cloud_budget._service_budget", None):
            first = service_budget(1, 10_000)
            hold = first.reserve([], 100, {})
            first.settle(hold, None)
            second = service_budget(1, 10_000)
            self.assertIs(first, second)
            self.assertEqual(second.snapshot(), (0, 10_000 - hold))
            with self.assertRaisesRegex(ValueError, "重启"):
                service_budget(2, 10_000)

    def test_missing_usage_keeps_reservation_and_overestimate_failure_closes_budget(self):
        budget = ApiBudget(3, 10_000)
        first = budget.reserve([], 100, {})
        budget.settle(first, None)
        self.assertEqual(budget.snapshot(), (2, 10_000 - first))
        second = budget.reserve([], 100, {})
        budget.settle(second, Mock(prompt_tokens=second + 1, completion_tokens=1, total_tokens=second + 2))
        self.assertEqual(budget.snapshot(), (1, 0))
        with self.assertRaises(BudgetExceeded):
            budget.reserve([], 100, {})


class CloudAccessTests(unittest.TestCase):
    @patch("tools.chat.OpenAI")
    @patch("tools.cloud_access.cloud_settings", return_value={})
    def test_missing_password_is_closed(self, config, sdk):
        page = AppTest.from_file(str(APP)).run()
        self.assertTrue(any("尚未配置" in note.value for note in page.error))
        self.assertFalse(page.chat_input)
        sdk.assert_not_called()

    @patch("tools.chat.OpenAI")
    def test_wrong_password_cannot_reach_api_then_login_and_logout(self, sdk):
        page = AppTest.from_file(str(APP))
        page.secrets["APP_ACCESS_PASSWORD"] = "demo-test-password"
        page.secrets["OPENAI_API_KEY"] = "dummy-test-key"
        page.run()
        self.assertFalse(page.chat_input)
        page.text_input[0].set_value("wrong")
        page.button[0].click().run()
        self.assertFalse(page.chat_input)
        self.assertTrue(any("不正确" in note.value for note in page.error))
        page.text_input[0].set_value("demo-test-password")
        page.button[0].click().run()
        self.assertFalse(page.exception)
        self.assertTrue(page.chat_input)
        self.assertTrue(any("尚未验证连接" in note.value for note in page.sidebar.caption))
        page.sidebar.button(key="cloud_logout").click().run()
        self.assertFalse(page.chat_input)
        sdk.assert_not_called()
