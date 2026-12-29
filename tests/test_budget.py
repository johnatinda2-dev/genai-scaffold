import concurrent.futures
from dataclasses import replace
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.handlers.error_handler import BudgetError, ConfigError, ProviderError
from src.llm.gpt_client import GPTClient
from src.llm.transport import HTTPSJSONTransport
from src.llm.utils import get_llm_client
from src.utils.budget import BudgetGuard, DailyLimits, Quote, SQLiteBudgetLedger
from src.utils.evaluation import evaluate_offline

SCOPE_A="a"*32
SCOPE_B="b"*32
QUOTE=Quote("gpt","gpt-4o",1_000_000,2_000_000,40_000)

class NoNetworkTransport:
    def __init__(self, fail=False):
        self.calls=0
        self.fail=fail
    def post(self,*args,**kwargs):
        self.calls+=1
        if self.fail:
            raise ProviderError("Fixture failure.")
        return {"choices":[{"finish_reason":"stop","message":{"content":"Synthetic contract output"}}]}


# Separate processes and file connections, not merely a shared thread lock.
def reserve_process(path, scope):
    try:
        ledger=SQLiteBudgetLedger(path)
        ledger.reserve(scope, QUOTE, DailyLimits(5, 1_000_000), DailyLimits(7, 1_000_000), output_tokens=1)
        return True
    except BudgetError:
        return False


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.directory=tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path=Path(self.directory.name)/"budget.sqlite"
        self.ledger=SQLiteBudgetLedger(self.path, initialize=True)

    def guard(self, scope=SCOPE_A, tenant=None, global_limit=None, quote=QUOTE):
        return BudgetGuard(self.ledger,scope,quote,tenant or DailyLimits(3,500_000),global_limit or DailyLimits(5,500_000))

    def counters(self):
        with sqlite3.connect(self.path) as conn:
            return (conn.execute("select attempts,reserved from budget_global").fetchall(),
                    conn.execute("select scope,attempts,reserved from budget_tenant order by scope").fetchall())

    def test_integer_rounding_and_validation(self):
        tiny=Quote("gpt","example-model",1,1,1)
        self.assertEqual(tiny.reserve_micro_usd(1),1)
        self.assertEqual(QUOTE.reserve_micro_usd(100),40_200)
        for bad in (True,0,-1,1.5,float("inf")):
            with self.assertRaises(ConfigError):
                Quote("gpt","test",bad,1,1)
        with self.assertRaises(ConfigError):
            DailyLimits(1,0)
        with self.assertRaises(ConfigError):
            self.ledger.reserve("person@example.org",QUOTE,DailyLimits(1,100),DailyLimits(3,100),output_tokens=1)

    def test_cross_process_concurrency_and_global_caps(self):
        scopes=[SCOPE_A]*12+[SCOPE_B]*12
        with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
            result=list(pool.map(reserve_process,[str(self.path)]*len(scopes),scopes))
        self.assertEqual(sum(result),7)
        overall,tenants=self.counters()
        self.assertEqual(overall,[(7,7*40_002)])
        self.assertEqual(sum(x[1] for x in tenants),7)
        self.assertTrue(all(row[1]<=5 for row in tenants))
        self.assertEqual(sum(row[2] for row in tenants),7*40_002)
        # State survives a new instance and a client/process restart.
        with self.assertRaises(BudgetError):
            SQLiteBudgetLedger(self.path).reserve(SCOPE_B,QUOTE,DailyLimits(5,1_000_000),DailyLimits(7,1_000_000),output_tokens=1)

    def test_exact_budget_and_policy_change_roll_back(self):
        cost=QUOTE.reserve_micro_usd(1)
        tenant=DailyLimits(4,cost)
        overall=DailyLimits(5,cost*2)
        first=self.ledger.reserve(SCOPE_A,QUOTE,tenant,overall,output_tokens=1)
        self.assertEqual(first.tenant_reserved_micro_usd,cost)
        with self.assertRaises(BudgetError):
            self.ledger.reserve(SCOPE_A,QUOTE,tenant,overall,output_tokens=1)
        with self.assertRaises(BudgetError):
            self.ledger.reserve(SCOPE_A,QUOTE,DailyLimits(4,cost*2),overall,output_tokens=1)
        with self.assertRaises(BudgetError):
            self.ledger.reserve(SCOPE_B,replace(QUOTE,input_micro_usd_per_million=2_000_000),tenant,overall,output_tokens=1)
        with self.assertRaises(BudgetError):
            self.ledger.reserve(SCOPE_B,QUOTE,tenant,DailyLimits(10,cost*4),output_tokens=1)
        self.assertEqual(self.counters(), ([(1,cost)],[(SCOPE_A,1,cost)]))
        # Another exact model quote still spends this same global/tenant cap.
        c=replace(QUOTE,provider="claude",model="claude-fixture")
        self.ledger.reserve(SCOPE_B,c,tenant,overall,output_tokens=1)
        with self.assertRaises(BudgetError):
            self.ledger.reserve("c"*32,c,tenant,overall,output_tokens=1)
        self.assertEqual(self.counters()[0],[(2,cost*2)])

    def test_utc_day_resets_not_same_day(self):
        with patch("src.utils.budget._utc_day",return_value="2030-01-01"):
            self.ledger.reserve(SCOPE_A,QUOTE,DailyLimits(1,100_000),DailyLimits(1,100_000),output_tokens=1)
            with self.assertRaises(BudgetError):
                self.ledger.reserve(SCOPE_A,QUOTE,DailyLimits(1,100_000),DailyLimits(1,100_000),output_tokens=1)
        with patch("src.utils.budget._utc_day",return_value="2030-01-02"):
            r=self.ledger.reserve(SCOPE_A,QUOTE,DailyLimits(2,200_000),DailyLimits(2,200_000),output_tokens=1)
        self.assertEqual(r.tenant_attempts,1)
        self.assertEqual(r.utc_day,"2030-01-02")

    @patch.dict(os.environ,{"GENAI_ALLOW_LIVE":"1","OPENAI_API_KEY":"synthetic-fixture"},clear=True)
    def test_live_requires_guard_and_exact_model(self):
        tx=NoNetworkTransport()
        with self.assertRaises(ConfigError):
            GPTClient(live=True,transport=tx)
        with self.assertRaises(ConfigError):
            GPTClient(live=True,model="different-model",budget=self.guard(),transport=tx)
        with self.assertRaises(ConfigError):
            GPTClient(live=True,budget=self.guard(quote=replace(QUOTE,input_token_reservation=4000)),transport=tx)
        self.assertEqual(tx.calls,0)
        client=GPTClient(live=True,budget=self.guard(),transport=tx)
        self.assertIn("Synthetic contract output",client.complete("confidential-fixture-not-stored",max_tokens=20))
        self.assertEqual(tx.calls,1)
        for file in self.path.parent.iterdir():
            self.assertNotIn(b"confidential-fixture-not-stored",file.read_bytes())
            self.assertNotIn(b"Synthetic contract output",file.read_bytes())
            self.assertNotIn(b"synthetic-fixture",file.read_bytes())

    @patch.dict(os.environ,{"GENAI_ALLOW_LIVE":"1","OPENAI_API_KEY":"synthetic-fixture"},clear=True)
    def test_transport_failure_keeps_reservation_across_clients(self):
        limit=DailyLimits(1,100_000)
        guard=self.guard(tenant=limit,global_limit=limit)
        tx=NoNetworkTransport(fail=True)
        with self.assertRaises(ProviderError):
            GPTClient(live=True,budget=guard,transport=tx).complete("synthetic",max_tokens=1)
        other=NoNetworkTransport()
        with self.assertRaises(BudgetError):
            GPTClient(live=True,budget=guard,transport=other).complete("synthetic",max_tokens=1)
        self.assertEqual(tx.calls,1)
        self.assertEqual(other.calls,0)
        self.assertEqual(self.counters()[0],[(1,40_002)])

    def test_explicit_one_time_initialization(self):
        with self.assertRaises(ConfigError):
            SQLiteBudgetLedger(self.path,initialize=True)
        missing=Path(self.directory.name)/"missing.sqlite"
        with self.assertRaises(ConfigError):
            SQLiteBudgetLedger(missing)
        self.assertFalse(missing.exists())
        blank=Path(self.directory.name)/"legacy.sqlite"
        blank.touch(mode=0o600)
        with self.assertRaises(ConfigError):
            SQLiteBudgetLedger(blank)

    @patch.dict(os.environ,{"GENAI_ALLOW_LIVE":"1","OPENAI_API_KEY":"synthetic-fixture"},clear=True)
    def test_flag_revoked_after_reservation_and_missing_ledger_never_send(self):
        tx=NoNetworkTransport()
        guard=self.guard()
        orig=self.ledger.reserve
        def reserve_then_revoke(*args, **kwargs):
            result=orig(*args,**kwargs)
            os.environ["GENAI_ALLOW_LIVE"]="0"
            return result
        with patch.object(self.ledger,"reserve",side_effect=reserve_then_revoke):
            with self.assertRaises(ConfigError):
                GPTClient(live=True,budget=guard,transport=tx).complete("Synthetic",max_tokens=1)
        self.assertEqual(self.counters()[0],[(1,40_002)])
        os.environ["GENAI_ALLOW_LIVE"]="1"
        self.path.unlink()
        with self.assertRaises(BudgetError):
            GPTClient(live=True,budget=guard,transport=tx).complete("Synthetic",max_tokens=1)
        self.assertEqual(tx.calls,0)

    def test_unavailable_file_denies_and_offline_ignores_guard(self):
        # Delete only the synthetic, temporary ledger.
        self.path.unlink()
        with self.assertRaises(BudgetError):
            self.ledger.reserve(SCOPE_A,QUOTE,DailyLimits(1,100_000),DailyLimits(1,100_000),output_tokens=1)
        self.assertFalse(self.path.exists())
        with patch.object(HTTPSJSONTransport,"post",side_effect=AssertionError("no network")):
            self.assertIn("OFFLINE DEMO",get_llm_client(budget=self.guard()).complete("synthetic"))
        self.assertFalse(self.path.exists())

    @unittest.skipUnless(os.name=="posix","POSIX private file permissions")
    def test_reject_insecure_existing_file_permissions(self):
        self.path.chmod(0o644)
        with self.assertRaises(ConfigError):
            SQLiteBudgetLedger(self.path)
        with self.assertRaises(BudgetError):
            self.ledger.reserve(SCOPE_A,QUOTE,DailyLimits(1,100_000),DailyLimits(1,100_000),output_tokens=1)


class OfflineEvaluationTests(unittest.TestCase):
    def test_evaluation_never_calls_provider_or_echoes_fixtures(self):
        with patch.dict(os.environ,{"GENAI_ALLOW_LIVE":"1","OPENAI_API_KEY":"fixture","ANTHROPIC_API_KEY":"fixture"},clear=True), patch("src.llm.base.HTTPSJSONTransport",side_effect=AssertionError("no transport")):
            result=evaluate_offline()
        self.assertTrue(result["passed"])
        self.assertEqual(result["provider_requests"],0)
        self.assertEqual(result["model_quality"],"not_evaluated")
        self.assertEqual(sum(len(x["cases"]) for x in result["providers"]),12)
        self.assertNotIn("Synthetic",json.dumps(result))
        for provider in result["providers"]:
            self.assertTrue(all(case["passed"] for case in provider["cases"]))

    def test_cli_fixture_only(self):
        result=subprocess.run([sys.executable,"-m","examples.readiness"],capture_output=True,text=True,check=True,timeout=15)
        report=json.loads(result.stdout)
        self.assertTrue(report["passed"])
        self.assertTrue(report["fixture_budget"]["rates_are_fictional"])
        self.assertTrue(report["fixture_budget"]["second_attempt_blocked"])
        self.assertEqual(report["fixture_budget"]["actual_billing"],"not_tested")
