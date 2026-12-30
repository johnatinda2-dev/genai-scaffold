"""Network-free example of a strict draft-output contract."""
import argparse
import json

from src.handlers.error_handler import ConfigError, LLMError, ProviderError
from src.llm.utils import get_llm_client
from src.prompt_engineering.draft_contract import DraftContract, TextField


def main():
    parser = argparse.ArgumentParser(description="Validate fictional review-only draft fixtures; no provider calls.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    contract = DraftContract({"headline": TextField(120), "steps": TextField(200, 3)})
    fixtures = [
        ("valid", '{"headline":"Fictional guide","steps":["First","Second"]}', True),
        ("unknown_key", '{"headline":"Draft","steps":["First"],"send":true}', False),
        ("missing_key", '{"headline":"Draft"}', False),
        ("duplicate_key", '{"headline":"Draft","headline":"Other","steps":["First"]}', False),
        ("wrong_type", '{"headline":"Draft","steps":"First"}', False),
        ("trailing_text", '{"headline":"Draft","steps":["First"]} done', False),
        ("empty_item", '{"headline":"Draft","steps":["  "]}', False),
        ("overlong", json.dumps({"headline":"x" * 121,"steps":["First"]}), False),
    ]
    cases = []
    try:
        offline = contract.request(get_llm_client(args.config), "Synthetic source.", task="Draft a short guide.")
        for name, raw, expected in fixtures:
            try:
                contract.validate(raw)
                accepted = True
            except ProviderError:
                accepted = False
            cases.append({"case":name,"passed":accepted == expected})
        passed = offline["draft"] is None and offline["mode"] == "offline_demo" and all(c["passed"] for c in cases)
        print(json.dumps({"mode":"offline_draft_contract_only","provider_requests":0,
                          "model_quality":"not_evaluated","review_required":True,
                          "offline_generated_draft":False,"cases":cases,"passed":passed},indent=2))
        return 0 if passed else 1
    except ConfigError as error:
        print(json.dumps({"mode":"offline_draft_contract_only","passed":False,"provider_requests":0,"error_code":"configuration_invalid","error":str(error)}))
        return 1
    except LLMError:
        print(json.dumps({"mode":"offline_draft_contract_only","passed":False,"error":"Local draft check failed"}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
