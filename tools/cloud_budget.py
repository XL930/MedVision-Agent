"""Process-wide accounting for authenticated web requests."""

import json
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock

DEFAULT_MAX_CALLS = 20
DEFAULT_TOKEN_BUDGET = 60_000


class BudgetExceeded(Exception):
    pass


class ApiBudget:
    def __init__(self, max_calls: int, max_tokens: int):
        self.max_calls = max_calls
        self.max_tokens = max_tokens
        self._calls = 0
        self._charged = 0
        self._pending = 0
        self._estimate_breached = False
        self._lock = Lock()

    def reserve(self, messages: list[dict], max_output: int, options: dict) -> int:
        envelope = json.dumps({"messages": messages, **options}, ensure_ascii=True)
        requested = len(envelope.encode("utf-8")) + 512 + 64 * len(messages) + max_output
        with self._lock:
            if self._calls >= self.max_calls:
                raise BudgetExceeded("本服务进程的 API 请求次数已达上限。")
            if self._estimate_breached or self._charged + self._pending + requested > self.max_tokens:
                raise BudgetExceeded("本服务进程的 Token 预算不足，未发出该请求。")
            self._calls += 1
            self._pending += requested
        return requested

    def settle(self, reserved: int, usage) -> None:
        prompt = getattr(usage, "prompt_tokens", None)
        completion = getattr(usage, "completion_tokens", None)
        total = getattr(usage, "total_tokens", None)
        if type(prompt) is int and type(completion) is int and min(prompt, completion) >= 0:
            spent = prompt + completion
            if type(total) is int:
                spent = max(spent, total)
        elif type(total) is int and total >= 0:
            spent = total
        else:
            spent = reserved
        with self._lock:
            self._pending -= reserved
            self._charged += spent
            if spent > reserved:
                self._estimate_breached = True

    def snapshot(self) -> tuple[int, int]:
        with self._lock:
            return (max(0, self.max_calls - self._calls),
                    0 if self._estimate_breached else max(0, self.max_tokens - self._charged - self._pending))


_service_lock = Lock()
_service_budget = None
active_budget: ContextVar[ApiBudget | None] = ContextVar("active_api_budget", default=None)


def service_budget(max_calls: int, max_tokens: int) -> ApiBudget:
    global _service_budget
    with _service_lock:
        if _service_budget is None:
            _service_budget = ApiBudget(max_calls, max_tokens)
        if (_service_budget.max_calls, _service_budget.max_tokens) != (max_calls, max_tokens):
            raise ValueError("API 预算配置已更改，请重启服务后生效。")
        return _service_budget


@contextmanager
def limit_api_requests(budget: ApiBudget):
    token = active_budget.set(budget)
    try:
        yield
    finally:
        active_budget.reset(token)
