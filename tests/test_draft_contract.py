import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.handlers.error_handler import BudgetError, ConfigError, InputError, ProviderError
from src.llm.claude_client import ClaudeClient
from src.llm.gpt_client import GPTClient
from src.llm.transport import HTTPSJSONTransport
from src.prompt_engineering.draft_contract import DraftContract, TextField
from src.utils.budget import BudgetGuard, Quote, DailyLimits, SQLiteBudgetLedger


class FixtureTransport:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def post(self, endpoint, headers, body, **opts):
        self.calls.append((endpoint, body))
        return self.result


class DraftTests(unittest.TestCase):
    def setUp(self):
        self.contract = DraftContract({"headline": TextField(120), "steps": TextField(60, 3)})
        self.raw = '{"headline":"Fictional draft","steps":["Review first"]}'
        self.task = "Prepare an original fictional brief."

    def guard(self, provider, model):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        ledger = SQLiteBudgetLedger(Path(folder.name)/"fixture.sqlite", initialize=True)
        return BudgetGuard(ledger, "a"*32, Quote(provider,model,1_000_000,2_000_000,100_000),
                           DailyLimits(1,1_000_000),DailyLimits(1,1_000_000))

    def test_valid_unicode(self):
        self.assertEqual(self.contract.validate(self.raw), {"headline":"Fictional draft","steps":["Review first"]})
        self.assertEqual(self.contract.validate('{"headline":"中文","steps":["á"]}')["headline"], "中文")

    def test_reject_contract_errors_without_raw_content(self):
        malformed = [
            '', 'private fixture text', self.raw+' trailing', '~~~'+self.raw,
            '[]', 'null', '{"headline":"missing"}',
            '{"headline":"a","headline":"b","steps":["x"]}',
            '{"headline":"a","steps":["x"],"send":true}',
            '{"headline":1,"steps":["x"]}',
            '{"headline":"a","steps":"x"}', '{"headline":"a","steps":[]}',
            '{"headline":"a","steps":["x","y","z","extra"]}',
            '{"headline":"a","steps":[{"text":"x"}]}',
            '{"headline":"a","steps":[NaN]}', '{"headline":"a","steps":[null]}',
            '{"headline":"a","steps":["  "]}',
            json.dumps({"headline":"x"*121,"steps":["x"]}),
            json.dumps({"headline":"a","steps":["x"*61]}),
            '{"headline":"a","steps":["\\u0000"]}',
            '{"headline":"a","steps":["\\ud800"]}',
            "["*2000+"]"*2000,
            "x"*16385,
        ]
        for value in malformed:
            with self.subTest(value=str(value)[:20]):
                with self.assertRaises(ProviderError) as err:
                    self.contract.validate(value)
                self.assertEqual(str(err.exception), "Draft does not match the required text contract.")

    def test_multibyte_limit(self):
        c = DraftContract({"text":TextField(200)}, max_bytes=128)
        with self.assertRaises(ProviderError):
            c.validate('{"text":"'+"é"*65+'"}')

    def test_bad_configuration(self):
        for make in [lambda: TextField(True), lambda: TextField(0),
                     lambda: TextField(2, 13), lambda: DraftContract({}),
                     lambda: DraftContract({"bad\nkey": TextField(12)}),
                     lambda: DraftContract({"ok":"not-field"}),
                     lambda: DraftContract({"ok":TextField(12)}, max_bytes=127)]:
            with self.assertRaises(ConfigError):
                make()

    def test_offline_never_makes_provider_request(self):
        with patch.dict(os.environ,{"GENAI_ALLOW_LIVE":"1","OPENAI_API_KEY":"fixture-only"},clear=True), \
             patch.object(HTTPSJSONTransport, "post", side_effect=AssertionError("no network")):
            outcome = self.contract.request(GPTClient(), "Fictional source.", task=self.task)
            self.assertEqual(outcome, {"mode":"offline_demo","draft":None,"review_required":True})
            with self.assertRaises(InputError):
                self.contract.request(GPTClient(), "", task=self.task)
            with self.assertRaises(InputError):
                self.contract.request(GPTClient(), "source", task="")

    def test_both_mock_provider_adapters(self):
        for cls, provider, key, model, response in [
            (GPTClient,"gpt","OPENAI_API_KEY","gpt-4o",
             {"choices":[{"finish_reason":"stop","message":{"content":self.raw}}]}),
            (ClaudeClient,"claude","ANTHROPIC_API_KEY","claude-sonnet-4-20250514",
             {"stop_reason":"end_turn","content":[{"type":"text","text":self.raw}]}),
        ]:
            with self.subTest(provider=provider), patch.dict(os.environ,{"GENAI_ALLOW_LIVE":"1",key:"fixture-only"},clear=True):
                transport = FixtureTransport(response)
                client = cls(model,live=True,budget=self.guard(provider,model),transport=transport)
                outcome = self.contract.request(client,"Fictional source",task=self.task)
                self.assertEqual(outcome, {"mode":"provider_draft","draft":{"headline":"Fictional draft","steps":["Review first"]},"review_required":True})
                self.assertEqual(len(transport.calls),1)
                _, requested = transport.calls[0]
                self.assertIn("Field constraints", requested.get("system") or requested["messages"][0]["content"])
                with self.assertRaises(BudgetError):
                    self.contract.request(client,"Fictional source",task=self.task)
                self.assertEqual(len(transport.calls),1)

    @patch.dict(os.environ,{"GENAI_ALLOW_LIVE":"1","OPENAI_API_KEY":"fixture-only"},clear=True)
    def test_invalid_provider_response_no_retry_or_budget_refund(self):
        transport = FixtureTransport({"choices":[{"finish_reason":"stop","message":{"content":"not JSON"}}]})
        client = GPTClient(live=True,budget=self.guard("gpt","gpt-4o"),transport=transport)
        with self.assertRaises(ProviderError):
            self.contract.request(client,"Fictional source",task=self.task)
        with self.assertRaises(BudgetError):
            self.contract.request(client,"Fictional source",task=self.task)
        self.assertEqual(len(transport.calls),1)
