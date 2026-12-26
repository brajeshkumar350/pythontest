from trading_agent.brokers.base import Broker
from trading_agent.domain.models import AgentDecision


class PaperBroker(Broker):
    def place(self, decision: AgentDecision, symbol: str, quantity: int) -> dict:
        return {
            "status": "paper-filled",
            "symbol": symbol,
            "quantity": quantity,
            "action": decision.action.value,
            "message": "No real order was sent.",
        }
