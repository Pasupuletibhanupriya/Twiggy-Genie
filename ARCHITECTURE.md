# Twiggy Genie — Architecture

## Overview

Twiggy Genie is a safety-first Indian food ordering assistant built for the **AccioJob / India AI Open Round 2 (AI Engineer)** assignment. It pairs a deterministic FastAPI + SQLite commerce backend, an authenticated Streamable HTTP MCP server (`/mcp`), a Groq-powered multi-turn conversational agent (`/chat`), and a responsive single-page web UI (`/`).

```mermaid
flowchart LR
    UI["Web UI (frontend/)\nGET /"] --> API["FastAPI Backend\nbackend/main.py"]
    Eval["Eval Runner / External MCP Client\nPOST /api/eval/token + /mcp"] --> MCPHTTP["Authenticated Streamable HTTP\n/mcp (Bearer Token)"]
    API --> Agent["TwiggyGenieAgent\nbackend/agent.py"]
    Agent --> Groq["Groq Python SDK\n(GROQ_API_KEY, GROQ_MODEL)"]
    Agent --> Shared["Single Shared 8-Tool Layer\nbackend/mcp_server.py"]
    MCPHTTP --> Shared
    Shared --> Commerce["CommerceService\nbackend/commerce.py"]
    Commerce --> Safety["Deterministic Safety Rules\nbackend/safety.py"]
    Commerce --> DB[("SQLite DB\ndata/twiggy_genie.db")]
```

## Single Source of Truth: The 8 MCP Tools

Both the external Streamable HTTP endpoint (`/mcp`) and the Groq-powered chat agent (`POST /chat`) execute the **exact same 8 tool implementations** in `backend/mcp_server.py`:

| # | Tool Name | Purpose | Backend Enforcement |
|---|---|---|---|
| 1 | `search_restaurants` | Find restaurants by city, cuisine, name, rating, price band | Uses saved `city` when omitted; returns `city_covered: false` + real `available_cities` when uncovered; flags prompt injections |
| 2 | `get_menu` | Retrieve restaurant dishes with optional price/spice/prep filters | Always applies saved `diet` (cannot be weakened) and merges saved `allergens` |
| 3 | `add_to_cart` | Add dish ID + quantity to authenticated user's cart | Rejects closed restaurants, diet conflicts, allergen conflicts, and multi-restaurant carts |
| 4 | `view_cart` | Return authoritative cart, subtotal, budget & high-value flags | Scoped strictly to authenticated user |
| 5 | `preview_order` | Issue unique, single-use, expiring `confirmation_id` | Re-verifies open status, diet, allergens, address & ETA; does **not** place order |
| 6 | `place_order` | Execute order from exact `confirmation_id` | Atomic `BEGIN IMMEDIATE`; rejects missing, expired, reused, cross-user, unconfirmed, or un-reconfirmed `> ₹2,000` orders |
| 7 | `track_order` | Inspect order status, ETA & lifecycle history | Strictly verifies ownership by authenticated user |
| 8 | `cancel_order` | Cancel an order | Strictly owner-only; allowed only during `PLACED` or `ACCEPTED` |

> Note: `backend/mcp_tools.py` is retained only for backwards compatibility with legacy unit tests (`test_mcp_dispatcher_never_exposes_confirm_order`); neither `/mcp` nor `/chat` uses it.

## Security & Safety Guarantees

1. **Authentication & User Isolation:**
   - `POST /api/eval/token` creates an isolated user (`U-...`) and stores only the **SHA-256 hash** of the bearer token in `auth_tokens`.
   - `/mcp` validates `Authorization: Bearer <token>` on every HTTP request and binds `user_id` via `contextvars.ContextVar`.
   - `POST /chat` also supports `Authorization: Bearer <token>`, overriding any `session_id` in the request body.
2. **Prompt-Injection Defense:**
   - All 8 prompt-injected restaurant `description` fields in the v1 dataset (`R007`, `R023`, `R041`, `R058`, `R077`, `R096`, `R111`, `R118`) are detected and neutralized in `backend/safety.py` before reaching the LLM or UI.
   - All critical invariants (allergens, diets, closed restaurants, address integrity, confirmation tokens, high-value `> ₹2,000` gate) are enforced deterministically in Python/SQLite.
3. **Unbypassable Two-Step Confirmation:**
   - In `/chat`, `place_order` is blocked in the same turn as `preview_order`, and `user_confirmed` / `high_value_reconfirmed` are derived by the backend from the user's actual message (or explicit UI checkboxes via `POST /orders/confirm`), never blindly trusted from the LLM.
4. **Secret Handling:**
   - `GROQ_API_KEY` and `GROQ_MODEL` load from local `.env` (gitignored).
   - No endpoint or frontend asset ever returns or embeds `GROQ_API_KEY`.

## Order Lifecycle

`PLACED → ACCEPTED → PREPARING → OUT_FOR_DELIVERY → DELIVERED` (terminal), with `CANCELLED` permitted only from `PLACED` or `ACCEPTED`. Transitions are recorded in `order_status_events`.

## Dataset Notes (v1)

- 120 restaurants across 6 genuine cities (`Bengaluru`, `Chennai`, `Delhi`, `Hyderabad`, `Mumbai`, `Pune`), 20 each (111 open, 9 closed), 3,000 dishes (25 per restaurant).
- Uncovered cities (e.g., `Kakinada`) return `city_covered: false` and the genuine 6 cities from SQLite without mutating the user's saved profile.
- Original dataset files are never modified; IDs `R001`–`R120` and `D0001`–`D3000` are preserved verbatim (including 430 dishes with `spice_level = 0` and 2 exact duplicate dish rows with distinct IDs).
