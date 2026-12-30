"""Offline contract and durable reservation demonstration."""
import argparse
import json
from pathlib import Path
import tempfile

from src.handlers.error_handler import ConfigError, LLMError, BudgetError
from src.utils.budget import SQLiteBudgetLedger, Quote, DailyLimits
from src.utils.evaluation import evaluate_offline


def main():
    parser=argparse.ArgumentParser(description="Network-free contract and fixture-budget demonstration; no model quality or actual cost assessment.")
    parser.add_argument("--config", default=None)
    args=parser.parse_args()
    try:
        report=evaluate_offline(args.config)
        # Fictional prices and fictional opaque tenant IDs; never provider prices
        # or actual charges. Ledger files exist only in a temporary directory.
        with tempfile.TemporaryDirectory() as path:
            ledger=SQLiteBudgetLedger(Path(path)/"fixture.sqlite", initialize=True)
            from src.llm.utils import load_model_config
            cfg=load_model_config(args.config)
            provider=cfg["active_model"]
            quote=Quote(provider,cfg[provider]["model"],1_000_000,2_000_000,1000)
            limits=DailyLimits(1,2000)
            first=ledger.reserve("a"*32,quote,limits,limits,output_tokens=100)
            denied=False
            try:
                ledger.reserve("a"*32,quote,limits,limits,output_tokens=100)
            except BudgetError:
                denied=True
            report["fixture_budget"]={"rates_are_fictional":True,"actual_billing":"not_tested",
                                      "reserved_micro_usd":first.amount_micro_usd,
                                      "second_attempt_blocked":denied}
            report["passed"]=report["passed"] and denied
        print(json.dumps(report,indent=2))
        return 0 if report["passed"] else 1
    except ConfigError as error:
        print(json.dumps({"mode":"offline_contract_only","passed":False,"provider_requests":0,"error_code":"configuration_invalid","error":str(error)}))
        return 1
    except LLMError:
        print(json.dumps({"mode":"offline_contract_only","passed":False,"error":"Local readiness check failed"}))
        return 1


if __name__=="__main__":
    raise SystemExit(main())
