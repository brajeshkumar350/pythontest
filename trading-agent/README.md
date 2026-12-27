# India Trading Agent

A modular Streamlit + LangGraph prototype for Indian market research and supervised paper trading.

## Safety

- Default mode is paper trading.
- Live broker placement is intentionally not implemented.
- This is research software, not SEBI-registered investment advice.
- NSE's Streamable HTTP MCP endpoints are used first; the legacy NSE web JSON endpoint is a fallback.
- Verify NSE's current terms and attribution/data-use restrictions before production use.
- Groq, Tavily, and hosted Qdrant have account/rate limits and may require keys. Check each provider's current free-tier terms.

## Setup

Install UV, then:

```powershell
cd trading-agent
copy .env.example .env
uv sync
uv run streamlit run src/trading_agent/ui/app.py
```

### Streamlit Community Cloud

The repository has root and project `requirements.txt` files because Streamlit Cloud
may use requirements found outside a nested UV project.

1. Deploy the repository and set the main file to `trading-agent/src/trading_agent/ui/app.py`.
2. In Streamlit Cloud, open **Manage app -> Settings -> Secrets** and add the
   values needed by the app, for example:

```toml
GROQ_API_KEY = "..."
GROQ_MODEL = "openai/gpt-oss-120b"
TAVILY_API_KEY = "..."
QDRANT_URL = ""
TRADING_MODE = "paper"
NSE_MCP_CM_URL = "https://mcp.nseindia.in/cmmkt/mcp"
NSE_MCP_BHAVCOPY_URL = "https://mcp.nseindia.in/bhavcopy/cm/mcp"
```

Do not commit `.env`, `.streamlit/secrets.toml`, or real API keys.
A commit-safe TOML template is available at
`.streamlit/secrets.toml.example`; copy it to
`.streamlit/secrets.toml` for local Streamlit use.

Add provider keys to `.env` only for features you want to enable. The app has deterministic demo fallbacks when keys or network access are unavailable.

Configuration keys:

- `GROQ_API_KEY`, `GROQ_MODEL` (SDK default Groq endpoint)
- `TAVILY_API_KEY`, `TAVILY_API_BASE_URL`
- `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_LOCAL_LOCATION`
- `NSE_MCP_CM_URL`, `NSE_MCP_BHAVCOPY_URL`, `NSE_BASE_URL` (legacy fallback)
- `TRADING_MODE`

Keep real credentials in `trading-agent/.env` (gitignored). Commit only `.env.example`.

## Architecture

- `domain`: typed market and decision models
- `data`: NSE and web-research adapters
- `memory`: Qdrant-backed memory
- `llm`: Groq adapter
- `brokers`: paper broker and future live-broker boundary
- `graph`: LangGraph orchestration
- `ui`: Streamlit interface

The graph flow is: market snapshot -> optional research -> optional memory retrieval -> Groq analysis -> deterministic risk gate -> final decision.

## Live brokerage

Zerodha and Paytm Money adapters are not implemented. The `Broker` interface is the boundary for future integrations. Broker APIs and account eligibility may be paid or have additional terms; do not assume a free or public API.
