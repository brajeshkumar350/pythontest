from trading_agent.brokers.paper import PaperBroker
from trading_agent.domain.models import AgentDecision, Action


def test_paper_broker_does_not_report_a_real_order():
    decision = AgentDecision(action=Action.HOLD, confidence=0.5, rationale="test")
    result = PaperBroker().place(decision, "RELIANCE", 1)
    assert result["status"] == "paper-filled"
    assert result["message"] == "No real order was sent."
