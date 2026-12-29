# GenAI Scaffold

**Clean, production-ready Generative AI project structure**

A modular, maintainable folder layout for building real Generative AI applications.  
Switch between models (Claude → GPT, etc.) by changing **one line** in config.

> Inspired by modern AI engineering best practices.

## Project Structure

```
genai-scaffold/
├── config/                     # Settings (not code)
│   ├── model_config.yaml       # Which model + parameters
│   ├── prompt_templates.yaml   # Reusable prompt templates
│   └── logging_config.yaml     # Logging settings
├── src/
│   ├── llm/                    # One client per model
│   │   ├── base.py             # Shared base class
│   │   ├── claude_client.py
│   │   ├── gpt_client.py
│   │   └── utils.py
│   ├── prompt_engineering/     # What the model is asked
│   │   ├── templates.py
│   │   ├── few_shot.py
│   │   └── chainer.py
│   ├── utils/                  # Cheap, safe API calls
│   │   ├── rate_limiter.py
│   │   ├── token_counter.py
│   │   ├── cache.py
│   │   └── logger.py
│   └── handlers/               # One place for failures
│       └── error_handler.py
├── data/                       # Storage by type
│   ├── cache/
│   ├── prompts/
│   ├── outputs/
│   └── embeddings/
├── examples/                   # How to run it
│   ├── basic_completion.py
│   ├── chat_session.py
│   └── chain_prompts.py
├── notebooks/                  # Experiments
│   ├── prompt_testing.ipynb
│   ├── response_analysis.ipynb
│   └── model_experimentation.ipynb
├── requirements.txt
├── setup.py
├── Dockerfile
└── README.md
```

## Why this structure?

- **Config over code** — change models without touching business logic
- **One client per model** — clean abstraction
- **Prompt engineering isolated** — templates, few-shot, chains live together
- **Utils for safety** — rate limiting, token counting, caching, logging
- **Central error handling** — one failed call doesn't crash everything
- **Data organized by type** — easy to manage cache, prompts, outputs, embeddings

## Quick Start

```bash
git clone https://github.com/johnatinda2-dev/genai-scaffold.git
cd genai-scaffold
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your API keys.

Then run an example:

```bash
python examples/basic_completion.py
```

## Switching Models

Edit only this line in `config/model_config.yaml`:

```yaml
model: claude   # change to "gpt"
```

Everything else stays the same.

## License

MIT
