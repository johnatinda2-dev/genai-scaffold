"""Offline contract checks, never model quality evaluation or provider calls."""
from src.handlers.error_handler import InputError
from src.llm.utils import PROVIDERS, load_model_config


def evaluate_offline(config_path=None) -> dict:
    config = load_model_config(config_path)
    reports = []
    for provider, factory in sorted(PROVIDERS.items()):
        client = factory(**config.get("defaults", {}), **config[provider], live=False)
        # All inputs are original, deliberately synthetic fixtures. Only case
        # identifiers, pass/fail and configured model identifiers are returned.
        cases = (
            ("valid_text", lambda: client.complete("Synthetic record."), True),
            ("valid_system_turn", lambda: client.complete("Synthetic question.", system="Reply briefly."), True),
            ("reject_empty", lambda: client.complete("  "), False),
            ("reject_unrecognized_role", lambda: client.chat([{"role":"tool", "content":"Synthetic"}]), False),
            ("reject_assistant_final", lambda: client.chat([{"role":"user","content":"Synthetic"},{"role":"assistant","content":"Synthetic"}]), False),
            ("reject_oversize", lambda: client.complete("x"*(client.max_input_bytes+1)), False),
        )
        results = []
        for case, invoke, should_accept in cases:
            try:
                response=invoke()
                passed=should_accept and response == f"[OFFLINE DEMO | {client.model}] Request validated; no model called."
            except InputError:
                passed=not should_accept
            except Exception:
                passed=False
            results.append({"case":case,"passed":bool(passed)})
        reports.append({"provider":provider,"model":client.model,"cases":results})
    return {"mode":"offline_contract_only", "provider_requests":0, "model_quality": "not_evaluated",
            "providers":reports, "passed":all(c["passed"] for r in reports for c in r["cases"])}
