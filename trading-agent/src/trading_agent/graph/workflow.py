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


def build_workflow():
    nse = NSEClient()
    memory = VectorMemory()

    def market(state: AgentState) -> AgentState:
        snapshot = nse.get_quote(state["symbol"])
        return {"snapshot": snapshot.model_dump()}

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
            "Provide concise factors and clearly state uncertainty. "
            "Do not claim to execute trades."
        )
        return {"analysis": groq_analysis(prompt)}

    def risk_gate(state: AgentState) -> AgentState:
        text = state.get("analysis", "").lower()
        action = Action.HOLD
        if "buy" in text and "no" not in text[:20]:
            action = Action.BUY
        elif "sell" in text and "no" not in text[:20]:
            action = Action.SELL
        decision = AgentDecision(
            action=action,
            confidence=0.35,
            rationale=state.get("analysis", ""),
            risk_notes=["Default HOLD unless evidence is strong.", "No real order will be placed."],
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
