# GenAI Scaffold

A reusable, text-first Python foundation for applications that need to switch
between OpenAI and Anthropic without changing their business logic.

This release implements both provider adapters, but **starts offline**.
The included examples validate requests and return a clearly labelled deterministic
demo, not generated content. The readiness command evaluates contract behavior, not model quality or actual cost. No account, API key or paid request is needed.

## Project layout

```text
config/                # model parameters, prompt templates, logging
src/
  llm/                 # shared client, factory, GPT/Claude adapters, HTTPS transport
  prompt_engineering/  # template validation, few-shot helper, bounded chains
  utils/               # local rate limiting, explicit durable budgets, offline evaluation
  handlers/            # safe public errors
examples/              # completion, chat and two-stage chain
tests/                 # offline + mocked provider contract tests
```

## Offline quick start

Python 3.10 or later; Python 3.12 used for verification.

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m examples.basic_completion
python -m examples.chat_session
python -m examples.chain_prompts
python -m examples.readiness
python -m examples.draft_check
```

Install the package with `python -m pip install .` for the reusable
`genai-complete`, `genai-chat`, `genai-chain`, `genai-readiness` and `genai-draft-check` commands. Its default YAML
resources are included in the wheel. The example modules also work without
installing the package when launched from the repository root. Provide
`--config /path/to/model_config.yaml` to choose your own model settings.

Change `active_model: claude` to `active_model: gpt` in
`config/model_config.yaml`; the common client interface stays the same.

```python
from src.llm.utils import get_llm_client
from src.prompt_engineering.templates import render_template

client = get_llm_client()
rendered = render_template("summarize", text="Here is source text to review.")
print(client.complete(rendered["user"], system=rendered["system"]))
```

A template may contain named text placeholders only. Both text inputs and
outputs are bounded. Review actual generated outputs before using them for
decisions. No tools, embeddings, images, file uploads or agents execute here.

## Reviewable draft outputs

For application workflows which need structured text rather than an arbitrary
answer, define a small flat JSON contract. The same contract validates both
providers after the existing request guard. It is independent of any provider's
structured-output API and never silently repairs invalid output, retries a failed
call, or publishes a draft.

```python
from src.prompt_engineering.draft_contract import DraftContract, TextField

contract = DraftContract({"headline": TextField(120), "steps": TextField(200, 3)})
result = contract.request(client, "Fictional source text.", task="Draft a short guide.")
# Offline: {"mode": "offline_demo", "draft": None, "review_required": True}
# An operator-authorized live response must pass exact shape/length validation.
# It is always a review-only draft, never a factual guarantee or outbound action.
```

The contract accepts required keys containing nonempty bounded strings or bounded
arrays of nonempty strings. It rejects duplicate/unknown/missing keys, malformed
or trailing content, wrong types, oversized payloads and invalid text encodings.
It is not a general JSON Schema implementation. Task instructions and field
definitions must be trusted application code; send only selected authorized source
text. Validation is syntactic, not proof of accuracy, source grounding, safety,
rights or absence of prompt injection. Consumers must escape text on rendering,
validate domain-specific claims, and require explicit human approval before use.
An invalid live response consumes its existing reservation, with no extra call.

Run `genai-draft-check` (or `python -m examples.draft_check`) to replay eight
fictional accepted/rejected fixtures with no providers or actual generated content.
The CLI reports only case IDs, pass/fail, and explicit evaluation limitations.

## Optional live provider use (not activated)

1. Review the provider's current model availability, pricing, data terms and API
   account billing. The supplied model identifiers are editable examples, not a
   promise of availability or cost.
2. Configure account-level spending controls. Set the selected provider's API
   key in your environment securely, never in source or shell history.
3. Explicitly authorize outbound model calls by setting
   `GENAI_ALLOW_LIVE=1` in the process environment.
4. A future authorized application must supply an explicit durable budget guard:
   `get_llm_client(live=True, budget=guard)`, after the operator provisions the
   ledger and approves the exact provider/model rates and limits. **Both live
   opt-ins, the selected provider credential and a valid durable budget guard
   are required.** If any is missing, live calls fail closed (offline clients
   never inspect credentials). The example CLI remains offline: its legacy
   `--live` option cannot submit without a programmatically configured guard.
   There is no automatic provider switching, retry, background activity or spend.

The code does not automatically load .env files; .env.example shows required
variable names only. A live call sends the provided text to the selected
provider, which processes it under its own data terms; don't pass sensitive
customer data without authorization. OpenAI uses `store: false`, which is
not a zero-retention guarantee. No provider outputs are automatically logged
or persisted locally.

### Bounds and observability

- Each client has a finite request count and sliding-window rate limit;
  a failed request still consumes one reserved call. These limits are
  **per client instance in one process**. In addition, every live request must
  commit a durable tenant/global daily reservation before transport. The
  included SQLite adapter is single-host, not a distributed database or a real
  provider-account spending guarantee. Applications must enforce authenticated
  tenant identity, consent and privacy review before live use.
- Input UTF-8 byte limit, output token request limit and response byte limit
  are configured and validated. Timeout is an HTTPS socket-operation timeout,
  not a hard wall-clock deadline. No retries are attempted.
- Errors expose only safe generic messages/status; the HTTP transport rejects
  redirects/proxies and uses fixed provider HTTPS endpoints.
- Token counts and USD estimates in `src.utils.token_counter` are rough
  planning estimates; the caller supplies current explicit input/output
  rates. The durable guard separately uses an explicit fixed input token
  reservation and requested output token cap; it does not use this heuristic to
  approve live calls. Neither is actual token usage, billed cost or a hard
  provider account spend limit.
- The response cache is disabled by default, bounded memory-only and not
  automatically used. Only enable it for suitable content with an explicit
  ownership scope and complete request options. No prompt or response is
  written to disk by the scaffold. Treat cached outputs as sensitive.

### API contract references

- [OpenAI Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)
- [Anthropic Messages](https://platform.claude.com/docs/en/api/messages/create)

Tests use injected in-memory transport responses and verify request shapes,
failure handling, timeouts, credential gates, limits and no outbound HTTP in
offline mode. No real provider response or credentials were used for release
verification. Provider availability, billing, and actual live results remain
unverified until the owner approves a controlled live smoke test.

The Dockerfile packages only source, config and example files; it runs the
offline demo as an unprivileged user. Environment files and common private-key file types are excluded; do not place secrets in source or YAML resources.

## Durable reservation guard and offline evaluation

Run `python -m examples.readiness` (or `genai-readiness` after package installation).
Only original synthetic fixtures are used. The JSON report checks bounded text,
roles, conversation ordering, invalid inputs, and the deterministic offline
marker against both exact configured model IDs. It reports case IDs and
pass/fail, not prompts, outputs, model quality, latency benchmarks or actual
billing. The temporary ledger's budget simulation uses fictional rates, reserves
one call and proves the next attempt is blocked. It never contacts a provider.

The reusable guard has three separate responsibilities:

- `SQLiteBudgetLedger(path, initialize=True)`: explicit one-time provisioning
  by the operator, creating a new owner-only file in an already-private directory.
  Restart workers using `SQLiteBudgetLedger(path)`; missing, invalid, inaccessible
  or corrupt ledgers fail closed rather than silently recreating budget state.
- `Quote(provider, model, input_micro_usd_per_million, output_micro_usd_per_million,
  input_token_reservation)`: exact operator-approved model identifier and
  explicit rates, in **integer micro-USD per million tokens** (one USD is one
  million micro-USD). The fixed input reservation must cover configured maximum
  input bytes plus a 2,048-token framing margin; this is a conservative planning
  policy, not a proven tokenizer upper bound. Rate/model changes must be
  reviewed; no prices or models are silently selected.
- `BudgetGuard(ledger, scope, quote, tenant_limits, global_limits)`: bind an
  authenticated tenant to a stable, random opaque hex ID (32–64 lowercase hex
  characters; generated once by trusted application code, never a raw email
  address or client-provided arbitrary scope) and separate `DailyLimits` for
  attempts and reserved micro-USD. All providers share the global counters;
  one transaction validates policy and reserves both counters before any live
  transport. Reservations use integer ceiling arithmetic; failed/ambiguous
  provider calls retain the reservation. A policy change during a UTC day
  fails closed; a new day uses newly approved policy. Do not delete, recreate
  or restore stale ledgers to increase the budget.

Example of wiring the **offline demo** (no actual model or price claim):

```python
from tempfile import TemporaryDirectory
from pathlib import Path
from src.utils.budget import SQLiteBudgetLedger, Quote, DailyLimits, BudgetGuard
from src.llm.utils import get_llm_client

with TemporaryDirectory() as directory:
    ledger = SQLiteBudgetLedger(Path(directory) / "example.sqlite", initialize=True)
    client = get_llm_client()  # still offline; no reservation and no provider access
    # Fictional demonstration quote only, never use these as actual prices.
    quote = Quote("claude", client.model, 1_000_000, 2_000_000, 100_000)
    limit = DailyLimits(1, 200_000)
    guard = BudgetGuard(ledger, "a" * 32, quote, limit, limit)
    # Fixture reservation exercises accounting; not an actual charge.
    reservation = guard.reserve("claude", client.model, client.max_input_bytes, 100)
    print(reservation.amount_micro_usd)
    print(client.complete("Synthetic test"))
```

For actual future live use select the exact configured provider/model, confirm
pricing for that model and workload and provision a stable durable host path
(not a temporary directory, ephemeral runtime or network-mounted SQLite file).
Trusted workers must use the same path, same stable tenant IDs and the same
approved policy; restrict filesystem and clock access, maintain backups,
monitor ledger failures and rollovers and document retention/deletion. The
ledger stores only UTC-day counters, opaque scopes, exact model/provider IDs,
approved rates and caps. No prompt, response, credential or recipient is
recorded. Protect the metadata as application data. Distributed deployments
must implement an equivalent transaction-safe authoritative shared store, not
copy a SQLite file to multiple serverless workers. No new server/database is
provisioned by this repository.

### Adoption by the five JavaScript apps

Keep existing languages, provider adapters and database authorization. Port
the reservation contract to the app's existing PostgreSQL transaction layer:
lock one global UTC-day row before its scoped tenant row in a consistent order,
validate exact model/quoted rates/caps, atomically reserve both attempts and
money in integer units, commit before transport, never refund on ambiguous
failure, reject missing or changed policy, and return only safe metadata. Use
authenticated server-side account/workspace scope, bounded approved inputs,
explicit human consent, disabled-by-default live flags, exact model selection
and no automatic retries or fallback. The Python SQLite class is a reference
for local durable deployments, **not** a required shared service or a proposed
JavaScript stack migration.

| App | First fixture/evaluation gate (not a quality claim) |
|---|---|
| NutriLens | Known fictional nutrition-label inputs, required numeric fields, missing/invalid-value rejection; no medical or diet recommendation without review. |
| StudySpark | Original synthetic source material, source-grounded question/answer validation and refusal on absent evidence; no fabricated citations. |
| PortraitForge | Text planning/preset metadata only in this toolkit; no actual image/model output or rights claim. Evaluate approved original inputs with consent separately. |
| CreatorVault | Fictional campaign brief and bounded draft structure, no false factual claim or media/music generation. Human review before publication. |
| Dispatch | Explicitly selected synthetic email excerpt, draft/classification schema and human review; never automatically send or transfer private mail. |

After actual provider access is separately approved, compare real outputs with
a documented held-out approved test set and human rubric, review refusal,
safety, hallucinations and privacy, measure actual usage/cost and latency, and
reconcile provider invoices against reservations. Verify current pricing,
account-level spending controls, cost alerts, quotas, model availability,
data retention/processing terms and an approved bounded pilot. The fixture
pass does **not** establish accuracy, alignment, model quality, real-world
cost, provider availability or production safety. Do not activate external
calls or release actual customer data until those controls and approvals are
in place.

## License

MIT (as described in the original scaffold).
