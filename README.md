# GenAI Scaffold

A reusable, text-first Python foundation for applications that need to switch
between OpenAI and Anthropic without changing their business logic.

This release implements both provider adapters, but **starts offline**.
The included examples validate requests and return a clearly labelled deterministic
demo, not generated content. No account, API key or paid request is needed.

## Project layout

```text
config/                # model parameters, prompt templates, logging
src/
  llm/                 # shared client, factory, GPT/Claude adapters, HTTPS transport
  prompt_engineering/  # template validation, few-shot helper, bounded chains
  utils/               # local rate limiting, estimates, optional memory cache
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
```

Install the package with `python -m pip install .` for the reusable
`genai-complete`, `genai-chat` and `genai-chain` commands. Its default YAML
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

## Optional live provider use (not activated)

1. Review the provider's current model availability, pricing, data terms and API
   account billing. The supplied model identifiers are editable examples, not a
   promise of availability or cost.
2. Configure account-level spending controls. Set the selected provider's API
   key in your environment securely, never in source or shell history.
3. Explicitly authorize outbound model calls by setting
   `GENAI_ALLOW_LIVE=1` in the process environment.
4. Run the example with `--live`, or create a client with
   `get_llm_client(live=True)`. **Both the live option and environment
   flag plus the selected provider credential are required.** If either flag
   is missing, live calls fail closed (offline clients never inspect credentials).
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
  **per client instance in one process**, not distributed quotas or a real
  account spending guarantee. Applications must add persistent tenant-level
  quotas, permission checks, and privacy review before live production usage.
- Input UTF-8 byte limit, output token request limit and response byte limit
  are configured and validated. Timeout is an HTTPS socket-operation timeout,
  not a hard wall-clock deadline. No retries are attempted.
- Errors expose only safe generic messages/status; the HTTP transport rejects
  redirects/proxies and uses fixed provider HTTPS endpoints.
- Token counts and USD estimates in `src.utils.token_counter` are rough
  planning estimates; the caller supplies current explicit input/output
  rates. They are not actual token usage or billing and not hard budgets.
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

## License

MIT (as described in the original scaffold).
