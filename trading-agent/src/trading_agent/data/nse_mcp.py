import json

import anyio

from trading_agent.config import get_settings


async def _get_stock_quote(symbol: str) -> dict:
    from mcp.client.session import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    settings = get_settings()
    async with streamable_http_client(settings.nse_mcp_cm_url) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.call_tool(
                "cm_get_stock_quote",
                {"symbol": symbol.upper()},
            )

    if getattr(result, "is_error", False):
        raise RuntimeError("NSE MCP returned an error")

    for item in result.content:
        text = getattr(item, "text", None)
        if text:
            payload = json.loads(text)
            if isinstance(payload, dict):
                return payload
    raise RuntimeError("NSE MCP quote response did not contain JSON text")


def get_stock_quote(symbol: str) -> dict:
    return anyio.run(_get_stock_quote, symbol)
