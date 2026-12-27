from trading_agent.config import get_settings


def tavily_search(query: str) -> list[dict[str, str]]:
    settings = get_settings()
    if not settings.tavily_api_key:
        return [{"title": "Research disabled", "content": "Set TAVILY_API_KEY to enable web research.", "url": ""}]

    try:
        from tavily import TavilyClient

        result = TavilyClient(
            api_key=settings.tavily_api_key,
            api_base_url=settings.tavily_api_base_url,
        ).search(
            query=query,
            max_results=3,
            include_answer=False,
            topic="news",
        )
        return [
            {
                "title": item.get("title", ""),
                "content": item.get("content", ""),
                "url": item.get("url", ""),
            }
            for item in result.get("results", [])
        ]
    except Exception as exc:
        return [{"title": "Research unavailable", "content": str(exc), "url": ""}]
