# arXiv Research Agent

A multi-agent research assistant that searches arXiv, reads papers, and generates structured analysis reports.

## Architecture

```
User Query
    ↓
┌─────────────┐
│ Orchestrator │ ← Plans the research workflow
└──────┬──────┘
       ↓
┌─────────────┐     ┌────────┐     ┌──────────┐
│  Searcher   │ ──→ │ Reader │ ──→ │ Analyzer │
│ arxiv+web   │     │abstract│     │  report  │
└─────────────┘     └────────┘     └──────────┘
```

## Quick Start

```bash
# 1. Clone & install
pip install -e ".[dev]"

# 2. Configure
cp .env.example .env
# Edit .env — set LLM_API_KEY and LLM_MODEL

# 3. Run
python main.py

# 4. Test
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "attention mechanisms in transformers", "max_papers": 5}'
```

## API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/query` | POST | Full research pipeline → report |
| `/query/stream` | POST | Streaming version (SSE) |

### Request body

```json
{
  "query": "mixture of experts for LLMs",
  "max_papers": 5,
  "model": "gpt-4o-mini"  // optional override
}
```

## Agents

| Agent | Tools | Role |
|-------|-------|------|
| **Orchestrator** | none | Plans and coordinates |
| **Searcher** | `arxiv_search`, `web_search` | Finds relevant papers |
| **Reader** | `arxiv_fetch_abstract` | Reads and summarizes |
| **Analyzer** | none | Synthesizes final report |

## Adding a new tool

1. Define the function in `app/tools.py`
2. Add its schema to `TOOL_REGISTRY`
3. Grant access in `app/agents.py` → `allowed_tools`

## Adding a new agent

1. Define an `AgentSpec` in `app/agents.py`
2. Register it in the `AGENTS` dict
3. Call it from `app/orchestrator.py` via `_run_agent()`

## Docker

```bash
docker build -t arxiv-agent .
docker run -p 8000:8000 --env-file .env arxiv-agent
```

## Tests

```bash
# Unit tests (no LLM needed)
pytest tests/ -k "not test_query"

# Full e2e (needs LLM_API_KEY + running server)
export LLM_API_KEY=sk-...
python main.py &
pytest tests/test_e2e.py -v -s
```

## License

MIT
