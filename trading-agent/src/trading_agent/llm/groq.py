from trading_agent.config import get_settings


def groq_analysis(prompt: str) -> str:
    settings = get_settings()
    if not settings.groq_api_key:
        return "Groq not configured. Add GROQ_API_KEY to enable LLM analysis."

    try:
        from langchain_groq import ChatGroq

        llm = ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            temperature=0,
        )
        return str(llm.invoke(prompt).content)
    except Exception as exc:
        return f"Groq analysis unavailable: {exc}"
