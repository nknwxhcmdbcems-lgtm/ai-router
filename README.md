# AI Router

**Local-first OpenAI-compatible LLM gateway with per-provider circuit breakers, paid-fallback cost guard, PII/business-data guards, and smart task scheduling.**

English | [简体中文](README.zh-CN.md)

[![CI](https://github.com/nknwxhcmdbcems-lgtm/ai-router/actions/workflows/ci.yml/badge.svg)](https://github.com/nknwxhcmdbcems-lgtm/ai-router/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

AI Router sits on `127.0.0.1:8890` as a single OpenAI-compatible endpoint (`/v1/chat/completions`) for all your local coding agents and automation scripts. Instead of hardcoding API keys and fallback logic in every tool, AI Router handles routing, retries, failover, cost protection, PII redaction, and operational telemetry in one place.

---

## Key Features

- **Per-Provider Circuit Breakers**: Tracks consecutive failures per upstream (`429` / `5xx` / timeout / connection error). Trips `OPEN` at threshold, skips failing upstreams immediately, and auto-recovers via background `HALF_OPEN` probes.
- **Paid Fallback Cost Guard**: Hard hourly/daily request caps on automatic failovers to paid providers (`PAID_FALLBACK_BUDGET_EXCEEDED`, HTTP 429) while allowing explicit user-requested models.
- **Smart Role & Task Scheduler**: Virtual models (`router-auto`, `router-coder`, `router-brain`, `router-fast`) classify user requests and score candidates across capability, historical success rate, latency, cost, health, and inflight load.
- **PII & Sensitive Business-Data Guards**:
  - Automatic reversible redaction of phone numbers, ID cards, bank cards, emails, and credentials before sending prompts to external providers (`app/pii_guard.py`).
  - Configurable sensitive business-data detector (`app/business_guard.py`) that routes commercial/pricing prompts exclusively to trusted/local providers.
- **Hardened Config & Secret Scrubbing**:
  - Rejects duplicate YAML keys explicitly (`ConfigError`).
  - Never falls back to sending a missing `api_key_file` path as a literal Bearer token.
  - Multi-pattern log & error scrubbing (`sk-*`, `ghp_*`, `xox*`, `Bearer`, `api_key=`, `Cookie:`).
- **Lightweight Local Observability**: Logs metadata (never raw secrets) to `logs/usage.jsonl` and `logs/calls.db` (SQLite), exposed via `/health`, `/providers`, `/metrics/summary`, and `/router/stats`.

---

## Quick Start

```bash
git clone https://github.com/nknwxhcmdbcems-lgtm/ai-router.git
cd ai-router

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -e .

cp config.example.yaml config.yaml
export OPENAI_API_KEY="sk-..."
export DEEPSEEK_API_KEY="sk-..."

python -m app.main
```

Point any OpenAI-compatible client or coding agent at `http://127.0.0.1:8890/v1`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8890/v1", api_key="sk-local")
resp = client.chat.completions.create(
    model="router-auto",
    messages=[{"role": "user", "content": "Write a concise Python CSV aggregator"}],
)
print(resp.choices[0].message.content)
```

---

## Endpoints

| Endpoint | Description |
| --- | --- |
| `POST /v1/chat/completions` | Unified OpenAI-compatible chat endpoint (supports `stream`, `tools`, `routing`) |
| `GET /v1/models` | Available aliases, virtual models, and provider models |
| `GET /health` | Gateway status, per-provider circuit state, and cost-guard usage |
| `GET /providers` | Detailed provider latency, consecutive failures, and circuit status |
| `GET /metrics/summary?period=24h` | Aggregated request volume, fallback ratio, P95 latency, and circuit opens |
| `GET /router/status` / `/router/stats` | Scheduler roles, model profiles, and incremental per-task stats |

---

## Testing

```bash
python -m unittest discover -s tests -t . -v
```

---

## License

[MIT](LICENSE)
