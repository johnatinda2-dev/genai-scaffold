import concurrent.futures
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import urllib.error

from src.handlers.error_handler import ConfigError, InputError, RateLimitError, BudgetError, ProviderError
from src.llm.claude_client import ClaudeClient
from src.llm.gpt_client import GPTClient
from src.llm.utils import get_llm_client, load_model_config
from src.llm.transport import HTTPSJSONTransport
from src.prompt_engineering.templates import render_template, load_templates
from src.prompt_engineering.chainer import PromptChain
from src.prompt_engineering.few_shot import build_few_shot_prompt
from src.utils.cache import ResponseCache
from src.utils.rate_limiter import RateLimiter
from src.utils.budget import BudgetGuard, Quote, DailyLimits, SQLiteBudgetLedger
from src.utils.token_counter import estimate_tokens, estimate_cost, estimate_text_request

FAKE_OPENAI = {"GENAI_ALLOW_LIVE": "1", "OPENAI_API_KEY": "fixture-test-key"}
FAKE_ANTHROPIC = {"GENAI_ALLOW_LIVE": "1", "ANTHROPIC_API_KEY": "fixture-test-key"}

OPENAI_RESPONSE = {"choices": [{"finish_reason": "stop", "message": {"content": "Mock transport result"}}]}
CLAUDE_RESPONSE = {"stop_reason": "end_turn", "content": [
    {"type": "text", "text": "one"},
    {"type": "text", "text": "two"},
]}


class CaptureTransport:
    def __init__(self, result):
        self.result = result
        self.requests = []

    def post(self, endpoint, headers, body, **kwargs):
        self.requests.append((endpoint, headers, body, kwargs))
        return self.result


class ClientTests(unittest.TestCase):
    def guard(self, provider):
        path = tempfile.TemporaryDirectory()
        self.addCleanup(path.cleanup)
        model = "gpt-4o" if provider == "gpt" else "claude-sonnet-4-20250514"
        return BudgetGuard(SQLiteBudgetLedger(Path(path.name)/"budget.sqlite", initialize=True), "a"*32,
                           Quote(provider, model, 1_000_000, 2_000_000, 100_000),
                           DailyLimits(100,100_000_000), DailyLimits(1000,1_000_000_000))

    def test_default_factory_no_transport(self):
        with patch.dict(os.environ, FAKE_ANTHROPIC, clear=True), patch.object(HTTPSJSONTransport, "post", side_effect=AssertionError("No network")):
            client = get_llm_client()
            self.assertIsInstance(client, ClaudeClient)
            self.assertEqual(client.timeout, 30)
            result = client.complete("private fixture")
            self.assertIn("OFFLINE DEMO", result)
            self.assertNotIn("private fixture", result)
            self.assertNotIn("fixture-test-key", repr(client))

    def test_offline_does_not_construct_transport_or_load_key(self):
        with patch.dict(os.environ, {}, clear=True), patch("src.llm.base.HTTPSJSONTransport", side_effect=AssertionError):
            client = GPTClient()
            self.assertEqual(client.complete("source"), client.complete("source"))

    def test_live_flag_and_credentials(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "dummy"}, clear=True):
            with self.assertRaises(ConfigError):
                GPTClient(live=True)
        with patch.dict(os.environ, {"GENAI_ALLOW_LIVE": "1"}, clear=True):
            with self.assertRaises(ConfigError):
                GPTClient(live=True)
        with patch.dict(os.environ, {"GENAI_ALLOW_LIVE": "1", "OPENAI_API_KEY": "your_example"}, clear=True):
            with self.assertRaises(ConfigError):
                GPTClient(live=True)

    @patch.dict(os.environ, FAKE_OPENAI, clear=True)
    def test_gpt_request_contract(self):
        tx = CaptureTransport(OPENAI_RESPONSE)
        client = GPTClient(live=True, budget=self.guard("gpt"), transport=tx, max_tokens=120, temperature=0.2)
        self.assertEqual(client.complete("question", system="system", max_tokens=100), "Mock transport result")
        endpoint, headers, body, opts = tx.requests[0]
        self.assertEqual(endpoint, "https://api.openai.com/v1/chat/completions")
        self.assertEqual(headers["Authorization"], "Bearer fixture-test-key")
        self.assertEqual(body["messages"], [{"role": "system", "content": "system"}, {"role": "user", "content": "question"}])
        self.assertEqual(body["max_completion_tokens"], 100)
        self.assertEqual(body["temperature"], 0.2)
        self.assertIs(body["store"], False)
        self.assertEqual(opts["timeout"], 30)

    @patch.dict(os.environ, FAKE_ANTHROPIC, clear=True)
    def test_claude_request_contract(self):
        tx = CaptureTransport(CLAUDE_RESPONSE)
        client = ClaudeClient(live=True, budget=self.guard("claude"), transport=tx, max_tokens=120)
        dialogue = [{"role": "system", "content": "be concise"}, {"role": "user", "content": "question"},
                    {"role": "assistant", "content": "answer"}, {"role": "user", "content": "follow up"}]
        self.assertEqual(client.chat(dialogue), "one\ntwo")
        endpoint, headers, body, _ = tx.requests[0]
        self.assertEqual(endpoint, "https://api.anthropic.com/v1/messages")
        self.assertEqual(headers["anthropic-version"], "2023-06-01")
        self.assertEqual(headers["x-api-key"], "fixture-test-key")
        self.assertEqual(body["system"], "be concise")
        self.assertEqual(body["messages"], dialogue[1:])
        self.assertEqual(body["max_tokens"], 120)

    @patch.dict(os.environ, FAKE_OPENAI, clear=True)
    def test_flag_revocation_before_request(self):
        tx = CaptureTransport(OPENAI_RESPONSE)
        client = GPTClient(live=True, budget=self.guard("gpt"), transport=tx)
        os.environ["GENAI_ALLOW_LIVE"] = "0"
        with self.assertRaises(ConfigError):
            client.complete("synthetic")
        self.assertEqual(tx.requests, [])

    @patch.dict(os.environ, FAKE_OPENAI, clear=True)
    def test_bounded_requests_and_failure_budget(self):
        tx = CaptureTransport({"choices": []})
        client = GPTClient(live=True, budget=self.guard("gpt"), transport=tx, max_calls_per_client=1)
        with self.assertRaises(ProviderError):
            client.complete("synthetic")
        with self.assertRaises(BudgetError):
            client.complete("synthetic")
        self.assertEqual(len(tx.requests), 1)

    @patch.dict(os.environ, FAKE_ANTHROPIC, clear=True)
    def test_live_concurrent_client_budget(self):
        tx = CaptureTransport(CLAUDE_RESPONSE)
        client = ClaudeClient(live=True, budget=self.guard("claude"), transport=tx, max_calls_per_client=2)
        def call(_):
            try:
                client.complete("synthetic")
                return "ok"
            except BudgetError:
                return "limit"
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            statuses = list(executor.map(call, range(10)))
        self.assertEqual(statuses.count("ok"), 2)
        self.assertEqual(statuses.count("limit"), 8)
        self.assertEqual(len(tx.requests), 2)

    @patch.dict(os.environ, FAKE_OPENAI, clear=True)
    def test_input_and_output_boundaries(self):
        tx = CaptureTransport(OPENAI_RESPONSE)
        client = GPTClient(live=True, budget=self.guard("gpt"), transport=tx, max_input_bytes=128, max_tokens=10)
        for fn in [lambda: client.complete("é"*65), lambda: client.complete("   "),
                   lambda: client.complete("ok", max_tokens=11),
                   lambda: client.complete("ok", temperature=float("nan")),
                   lambda: client.complete("ok", tools=["bad"]),
                   lambda: client.chat([{"role": "assistant", "content": "hello"}]),
                   lambda: client.chat([{"role": "user", "content": [{"type": "text"}]}]),
                   lambda: client.chat([{"role": "user", "content": "x"}, {"role": "system", "content": "late"}]),
                   lambda: client.chat([{"role": "user", "content": "x"}, {"role": "assistant", "content": "last"}])]:
            with self.assertRaises((InputError, ConfigError)):
                fn()
        self.assertEqual(tx.requests, [])

    @patch.dict(os.environ, FAKE_OPENAI, clear=True)
    def test_gpt_truncated_refusal_and_invalid_results(self):
        for response in [
            {"choices": [{"finish_reason": "length", "message": {"content": "partial"}}]},
            {"choices": [{"finish_reason": "stop", "message": {"content": None, "refusal": "refused"}}]},
            {"choices": [{"finish_reason": "stop", "message": {"content": ""}}]},
            {"choices": [{"finish_reason": "stop", "message": {"content": 1}}]},
            {"error": {"message": "sensitive"}},
        ]:
            with self.assertRaises(ProviderError):
                GPTClient(live=True, budget=self.guard("gpt"), transport=CaptureTransport(response)).complete("fixture")

    @patch.dict(os.environ, FAKE_ANTHROPIC, clear=True)
    def test_claude_truncated_tool_and_invalid_results(self):
        for response in [
            {"stop_reason": "max_tokens", "content": [{"type": "text", "text": "partial"}]},
            {"stop_reason": "end_turn", "content": [{"type": "tool_use"}]},
            {"stop_reason": "end_turn", "content": []},
            {"stop_reason": "end_turn", "content": [{"type": "text", "text": None}]},
        ]:
            with self.assertRaises(ProviderError):
                ClaudeClient(live=True, budget=self.guard("claude"), transport=CaptureTransport(response)).complete("fixture")

    @patch.dict(os.environ, FAKE_OPENAI, clear=True)
    def test_safe_errors_and_logging(self):
        tx = MagicMock()
        tx.post.side_effect = RuntimeError("provider body secret fixture-test-key")
        with self.assertLogs("src.handlers.error_handler", "WARNING") as logs:
            with self.assertRaises(ProviderError) as error:
                GPTClient(live=True, budget=self.guard("gpt"), transport=tx).complete("unshared fixture")
        self.assertNotIn("fixture-test-key", str(error.exception))
        self.assertNotIn("unshared fixture", "\n".join(logs.output))
        self.assertNotIn("provider body secret", "\n".join(logs.output))

    def test_config_switch_and_invalids(self):
        self.assertEqual(load_model_config()["active_model"], "claude")
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "model.yaml"
            p.write_text("active_model: gpt\ngpt: {model: fixture-gpt}\nclaude: {model: fixture-claude}\ndefaults: {timeout: 5}")
            client = get_llm_client(p)
            self.assertIsInstance(client, GPTClient)
            self.assertEqual(client.timeout, 5)
            for invalid in ["[]", "active_model: other", "active_model: [gpt]",
                            "active_model: gpt\ngpt: {model: fixture-gpt}\nclaude: {model: fixture-claude}\ndefaults: {max_retries: 3}",
                            "active_model: gpt\ngpt: {model: fixture-gpt}\nclaude: {model: fixture-claude}\ndefaults: {timeout: -1}",
                            "active_model: gpt\ngpt: {model: fixture-gpt, password: secret}\nclaude: {model: fixture-claude}"]:
                p.write_text(invalid)
                with self.assertRaises(ConfigError):
                    get_llm_client(p)


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.tx = HTTPSJSONTransport()
        self.tx._opener = MagicMock()
        self.url = "https://api.openai.com/v1/chat/completions"

    def post(self, max_bytes=1024):
        return self.tx.post(self.url, {"Authorization": "fixture-test-key"}, {"model": "fixture"},
                            timeout=2, max_response_bytes=max_bytes)

    def test_http_serialization_and_timeout(self):
        response = self.tx._opener.open.return_value.__enter__.return_value
        response.status = 200
        response.read.return_value = b'{"choices":[]}'
        self.assertEqual(self.post(), {"choices": []})
        request = self.tx._opener.open.call_args.args[0]
        self.assertEqual(request.method, "POST")
        self.assertEqual(json.loads(request.data), {"model": "fixture"})
        self.assertEqual(self.tx._opener.open.call_args.kwargs["timeout"], 2)
        response.read.assert_called_once_with(1025)

    def test_sanitized_transport_error(self):
        for error in [socket.timeout("private"), urllib.error.URLError("private"),
                      urllib.error.HTTPError(self.url, 429, "private", {}, None),
                      urllib.error.HTTPError(self.url, 302, "private", {}, None)]:
            self.tx._opener.open.side_effect = error
            with self.assertRaises(ProviderError) as failure:
                self.post()
            self.assertNotIn("private", str(failure.exception))
        self.assertEqual(self.tx._opener.open.call_count, 4)

    def test_size_and_json_validation(self):
        response = self.tx._opener.open.return_value.__enter__.return_value
        response.status = 200
        for data in [b"x"*1025, b"{}", b"[]", b"bad xml"]:
            response.read.return_value = data
            if data == b"{}":
                self.assertEqual(self.post(), {})
            else:
                with self.assertRaises(ProviderError):
                    self.post()
        with self.assertRaises(ProviderError):
            self.tx.post("https://example.com", {}, {}, timeout=2, max_response_bytes=1024)


class UtilityTests(unittest.TestCase):
    def test_rate_limiter_is_nonblocking_and_expires(self):
        now = [100]
        limiter = RateLimiter(2, period=60, clock=lambda: now[0])
        limiter.acquire()
        limiter.acquire()
        with self.assertRaises(RateLimitError):
            limiter.acquire()
        now[0] += 60
        limiter.acquire()

    def test_scoped_cache_default_disabled_and_eviction(self):
        disabled = ResponseCache()
        disabled.set("secret", "model", "answer")
        self.assertIsNone(disabled.get("secret", "model"))
        with self.assertRaises(ValueError):
            ResponseCache(enabled=True)
        with self.assertRaises(ValueError):
            ResponseCache("disk")
        cache = ResponseCache(enabled=True, scope="fixture", max_entries=1)
        cache.set("prompt", "model", "first", options={"provider": "gpt"})
        self.assertIsNone(cache.get("prompt", "model", options={"provider": "claude"}))
        self.assertEqual(cache.get("prompt", "model", options={"provider": "gpt"}), "first")
        cache.set("second", "model", "second")
        self.assertIsNone(cache.get("prompt", "model", options={"provider": "gpt"}))
        cache.clear()
        self.assertIsNone(cache.get("second", "model"))

    def test_cache_ttl(self):
        with patch("src.utils.cache.time.monotonic", return_value=10):
            cache = ResponseCache(enabled=True, scope="fixture", ttl_seconds=1)
            cache.set("prompt", "model", "answer")
        with patch("src.utils.cache.time.monotonic", return_value=11):
            self.assertIsNone(cache.get("prompt", "model"))

    def test_token_and_cost_estimate_explicit_rates(self):
        self.assertEqual(estimate_tokens(""), 0)
        self.assertEqual(estimate_tokens("abcd"), 1)
        self.assertGreater(estimate_tokens("🐼🐼"), 0)
        with self.assertRaises(ValueError):
            estimate_cost(10)
        self.assertEqual(estimate_cost(1000, 0.5), 0.5)
        self.assertTrue(estimate_text_request("abcd", 50, input_price_per_1k=1, output_price_per_1k=2)["estimate_only"])

    def test_templates_validation_and_literal_user_text(self):
        result = render_template("summarize", text="{not_recursive}")
        self.assertIn("{not_recursive}", result["user"])
        with self.assertRaises(InputError):
            render_template("summarize", other="wrong")
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "templates.yaml"
            for field in ("{obj.__class__}", "{obj[secret]}", "{obj!r}", "{obj:{width}}", "{}"):
                p.write_text("bad:\n  system: 'sys'\n  user: '" + field + "'\n")
                with self.assertRaises(ConfigError):
                    load_templates(p)

    def test_chain_and_few_shot(self):
        self.assertEqual(PromptChain([str.upper, lambda s: s + "!"]).run("hello"), "HELLO!")
        with self.assertRaises(ValueError):
            PromptChain([])
        with self.assertRaises(InputError):
            PromptChain([lambda s: 2]).run("hello")
        self.assertIn("Example 1:", build_few_shot_prompt("instruction", [{"input":"in","output":"out"}], "query"))


class EntrypointTests(unittest.TestCase):
    def test_all_offline_examples(self):
        for module in ("basic_completion", "chat_session", "chain_prompts"):
            result = subprocess.run([sys.executable, "-m", f"examples.{module}"],
                                    env={"PYTHONDONTWRITEBYTECODE": "1"},
                                    text=True, capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("OFFLINE DEMO", result.stdout)
            self.assertIn("Mode: offline", result.stdout)

    def test_live_cli_without_authorization_fails(self):
        result = subprocess.run([sys.executable, "-m", "examples.basic_completion", "--live"],
                                env={"PYTHONDONTWRITEBYTECODE": "1"}, text=True, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 1)
        self.assertIn("Live requests disabled", result.stdout)


if __name__ == "__main__":
    unittest.main()
