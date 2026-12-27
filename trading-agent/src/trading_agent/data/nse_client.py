import httpx

from trading_agent.config import get_settings
from trading_agent.data.nse_mcp import get_stock_quote as get_mcp_stock_quote
from trading_agent.domain.models import MarketSnapshot


class NSEClient:
    """NSE MCP quote client with a legacy web-endpoint fallback."""

    def __init__(self) -> None:
        self._client = httpx.Client(
            headers={
                "User-Agent": "Mozilla/5.0",
                "Accept": "application/json,text/plain,*/*",
            },
            timeout=15,
        )

    def get_quote(self, symbol: str) -> MarketSnapshot:
        try:
            payload = get_mcp_stock_quote(symbol)
            stock = payload.get("stock", payload)
            if not isinstance(stock, dict):
                raise ValueError("Unexpected NSE MCP quote structure")
            last_price = stock.get("lastTradedPrice")
            pre_close = stock.get("preClosePrice")
            change_percent = stock.get("perChange")
            if change_percent is None and isinstance(last_price, (int, float)) and isinstance(pre_close, (int, float)) and pre_close:
                change_percent = ((last_price - pre_close) / pre_close) * 100
            return MarketSnapshot(
                symbol=stock.get("symbol", symbol.upper()),
                last_price=last_price,
                change_percent=change_percent,
                source="NSE CM MCP (1-3 minute delayed; educational/research)",
                raw=payload,
            )
        except Exception as mcp_exc:
            return self._get_web_quote(symbol, mcp_exc)

    def _get_web_quote(self, symbol: str, mcp_exc: Exception) -> MarketSnapshot:
        try:
            settings = get_settings()
            base_url = settings.nse_base_url.rstrip("/")
            self._client.get(base_url, timeout=15)
            response = self._client.get(
                f"{base_url}/api/quote-equity",
                params={"symbol": symbol.upper()},
                timeout=15,
            )
            response.raise_for_status()
            payload = response.json()
            price_info = payload.get("priceInfo", {})
            return MarketSnapshot(
                symbol=symbol.upper(),
                last_price=price_info.get("lastPrice"),
                change_percent=price_info.get("pChange"),
                source=f"NSE web fallback after MCP failure ({type(mcp_exc).__name__})",
                raw=payload,
            )
        except (httpx.HTTPError, ValueError) as exc:
            return MarketSnapshot(
                symbol=symbol.upper(),
                source=f"MCP and NSE web fallback failed ({type(mcp_exc).__name__}; {type(exc).__name__})",
            )
