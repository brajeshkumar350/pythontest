import json
import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from trading_agent.data.nse_client import NSEClient
from trading_agent.data.research import tavily_search
from trading_agent.domain.models import AgentDecision, Action
from trading_agent.llm.groq import groq_analysis
from trading_agent.memory.vector_store import VectorMemory


class AgentState(TypedDict, total=False):
    symbol: str
    snapshot: dict
    research: list[dict[str, str]]
    memories: list[str]
    analysis: str
    decision: dict


def _parse_decision(text: str) -> tuple[Action, float, str]:
    """Parse only an explicit JSON decision or final-action label."""
    if not text or text.startswith(("Groq not configured", "Groq analysis unavailable")):
        return Action.HOLD, 0.0, "LLM decision unavailable; defaulting to HOLD."

    candidates = re.findall(r"\{[^{}]*\}", text, flags=re.DOTALL)
    for candidate in reversed(candidates):
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        action = str(payload.get("action", "")).upper()
        if action in {"BUY", "SELL", "HOLD"}:
            try:
                if "confidence" not in payload:
                    confidence = 0
                elif isinstance(payload["confidence"], bool):
                    confidence = 0
                else:
                    confidence = float(payload["confidence"])
            except (TypeError, ValueError):
                confidence = 0
            confidence = max(0.0, min(1.0, confidence))
            rationale = str(payload.get("rationale", "")).strip()
            return Action(action), confidence, rationale or "No rationale provided."

    match = re.search(
        r"(?:final\s+)?(?:action|decision)\s*[:=]\s*(BUY|SELL|HOLD)\b",
        text,
        flags=re.IGNORECASE,
    )
    if match:
        return Action(match.group(1).upper()), 0.0, "Action label found, but no model confidence was provided."
    return Action.HOLD, 0.0, "No explicit, valid decision was returned; defaulting to HOLD."


def build_workflow():
    nse = NSEClient()
    memory = VectorMemory()

    def market(state: AgentState) -> AgentState:
        snapshot = nse.get_quote(state["symbol"])
        snapshot_data = snapshot.model_dump()
        raw = snapshot_data.get("raw", {})
        stock = raw.get("stock", raw) if isinstance(raw, dict) else {}
        if isinstance(stock, dict):
            last = stock.get("lastTradedPrice")
            low = stock.get("fiftyTwoWeekLow")
            high = stock.get("fiftyTwoWeekHigh")
            if all(isinstance(value, (int, float)) for value in (last, low, high)) and high > low:
                snapshot_data["52_week_range_position_pct"] = round((last - low) / (high - low) * 100, 2)
            snapshot_data["30_day_change_pct"] = stock.get("perChange30d")
            snapshot_data["day_change"] = stock.get("change")
            snapshot_data["volume"] = stock.get("volume")
            snapshot_data["open"] = stock.get("openPrice")
            snapshot_data["high"] = stock.get("highPrice")
            snapshot_data["low"] = stock.get("lowPrice")
        return {"snapshot": snapshot_data}

    def research(state: AgentState) -> AgentState:
        return {"research": tavily_search(f"{state['symbol']} NSE latest news fundamentals")}

    def retrieve(state: AgentState) -> AgentState:
        return {"memories": memory.search(state["symbol"])}

    def reason(state: AgentState) -> AgentState:
        prompt = (
            f"Act as a cautious Indian-market research analyst for {state['symbol']}.\n"
            f"Snapshot: {state.get('snapshot')}\n"
            f"Research: {state.get('research')}\n"
            f"Memory: {state.get('memories')}\n"
            "Assess the comparative evidence in the snapshot: day change, 30-day change, "
            "52-week range position, volume, open/high/low, research, and memory. "
            "Calibrate confidence for this share from 0.0 to 1.0: use low confidence when "
            "evidence is stale or conflicting, higher only for consistent supporting evidence. "
            "Do not use a default percentage or copy a prior answer. "
            "Do not claim to execute trades. Return exactly one JSON object and no prose: "
            '{"action":"BUY|SELL|HOLD","confidence":0.0,"rationale":"one concise sentence"}.'
        )
        return {"analysis": groq_analysis(prompt)}

    def risk_gate(state: AgentState) -> AgentState:
        action, confidence, rationale = _parse_decision(state.get("analysis", ""))
        decision = AgentDecision(
            action=action,
            confidence=confidence,
            rationale=rationale,
            risk_notes=["Default is HOLD when the model or evidence is not explicit.", "No real order will be placed."],
        )
        return {"decision": decision.model_dump(mode="json")}

    graph = StateGraph(AgentState)
    graph.add_node("market", market)
    graph.add_node("research", research)
    graph.add_node("retrieve", retrieve)
    graph.add_node("reason", reason)
    graph.add_node("risk", risk_gate)
    graph.add_edge(START, "market")
    graph.add_edge("market", "research")
    graph.add_edge("research", "retrieve")
    graph.add_edge("retrieve", "reason")
    graph.add_edge("reason", "risk")
    graph.add_edge("risk", END)
    return graph.compile()
