# Twiggy Genie

Safety-first AI food ordering assistant with a **FastAPI + SQLite** backend, an authenticated **Streamable HTTP MCP server (`/mcp`)**, **Groq LLM** multi-turn chat (`/chat`), a responsive web UI (`/`), and an **intents evaluation runner** (`eval/run_eval.py`).

See [ARCHITECTURE.md](ARCHITECTURE.md) for system design, the 8 shared MCP tools, safety invariants, and dataset notes.

## Quick Start (Windows PowerShell)

```powershell
# 1. Create virtual environment & install dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Configure local environment variables (NEVER commit .env)
Copy-Item .env.example .env
# Edit .env and set GROQ_API_KEY and GROQ_MODEL (e.g., openai/gpt-oss-20b)

# 3. Seed SQLite from the extracted Twiggy Genie v1 dataset (read-only)
.\.venv\Scripts\python.exe -m backend.seed

# 4. Run the server (serves API, /mcp, and Frontend UI on http://127.0.0.1:8000/)
.\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000
```

## Frontend Setup

No separate Node.js build step is required. The responsive frontend (`frontend/index.html`, `frontend/styles.css`, `frontend/app.js`) is served directly by FastAPI at:

- **Web App:** `http://127.0.0.1:8000/`
- **Health Check:** `http://127.0.0.1:8000/health`
- **LLM Status (safe metadata only):** `http://127.0.0.1:8000/llm/status`
- **MCP Endpoint (Bearer auth required):** `http://127.0.0.1:8000/mcp`
- **Eval Token API:** `POST http://127.0.0.1:8000/api/eval/token`

## Render Deployment

The original read-only restaurant and dish JSON files are packaged in `data/dataset/`; do not set `DATASET_DIR` to a developer machine path in Render. The service seeds its SQLite database idempotently during startup.

1. Create a Render Web Service from this repository.
2. Set the build command to `pip install -r requirements.txt`.
3. Set the start command to `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`.
4. Add a persistent disk mounted at `/var/data`.
5. Set `DATABASE_PATH` to `/var/data/twiggy_genie.db` in the service environment.
6. Add `GROQ_API_KEY` as a secret environment variable and set `GROQ_MODEL` if needed. Do not add a local `.env` file to the repository.

On Render, if `DATABASE_PATH` is omitted, the application defaults to `/var/data/twiggy_genie.db`; the persistent disk is required to retain profiles, carts, tokens, and orders across deploys/restarts.

## MCP Tools (Exactly 8)

Both `/mcp` and `/chat` execute the exact same 8 tool implementations in `backend/mcp_server.py`:
`search_restaurants`, `get_menu`, `add_to_cart`, `view_cart`, `preview_order`, `place_order`, `track_order`, `cancel_order`.

## Testing & Evaluation

```powershell
# Run automated backend, MCP compliance, profile-context, city-coverage, and frontend tests
.\.venv\Scripts\pytest.exe -v

# Run evaluation against intents.json (at least 25 intents; default 25)
.\.venv\Scripts\python.exe -m eval.run_eval --limit 25 --base-url http://127.0.0.1:8000
```

Evaluation reports task success rate, constraint violations, average tool calls, average/P95 latency, and estimated token cost to `eval/eval_report.json`. Pass `--resume` to preserve already-passed intents and retry only failed/pending intents with `Retry-After` and exponential backoff with jitter.

### Latest Actual M6 Evaluation Results (`intents.json` #1–#25, `openai/gpt-oss-20b`)

| Metric | Measured Value |
|---|---|
| Total Intents | `25` (`0` missing, `0` duplicates) |
| Passed / Failed | **`24` / `1`** |
| Task Success Rate | **`96.0%`** |
| Constraint Violations | `1` (`http_502` on Intent #22 wrapping Groq free-tier `429`; **`0`** safety/diet/allergen/injection/confirmation violations across all 24 completed intents) |
| Avg Tool Calls | **`2.0`** |
| Avg Latency / P95 | `35,303.1 ms` / `70,267.6 ms` *(includes Groq free-tier `8,000 TPM` 429 retry waits & Intent #22 resume backoff)* |
| Estimated Cost (USD) | **`$0.009034`** (`29,782` input @ `$0.20/1M` + `5,130` output @ `$0.60/1M`) |

Failed intent: **Intent #22** (`"chicken biryani for two"`, Hyderabad) — Groq free-tier `429 Rate limit reached` returned as `HTTP 502`. Full output saved in [eval/eval_report.json](eval/eval_report.json).

## Security Checklist

- `.env` is ignored via `.gitignore`.
- `.env.example` contains placeholders only — never real API keys.
- All Groq API calls stay strictly server-side; `GROQ_API_KEY` is never exposed to frontend code or API responses.
- Closed restaurants, dietary restrictions, allergen exclusions, prompt-injection neutralization, expiring single-use confirmation IDs, and high-value (`> ₹2,000`) re-confirmation are enforced deterministically in backend code.
