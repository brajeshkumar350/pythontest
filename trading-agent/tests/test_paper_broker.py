from trading_agent.brokers.paper import PaperBroker
from trading_agent.domain.models import AgentDecision, Action
from trading_agent.graph.workflow import _parse_decision


def test_paper_broker_does_not_report_a_real_order():
    decision = AgentDecision(action=Action.HOLD, confidence=0.5, rationale="test")
    result = PaperBroker().place(decision, "RELIANCE", 1)
    assert result["status"] == "paper-filled"
    assert result["message"] == "No real order was sent."


def test_decision_parser_defaults_to_hold_when_json_is_missing():
    action, confidence, _ = _parse_decision("The market has buy and sell factors.")
    assert action is Action.HOLD
    assert confidence == 0


def test_decision_parser_reads_explicit_json():
    action, confidence, rationale = _parse_decision(
        '```json\n{"action":"SELL","confidence":0.72,"rationale":"Weak breadth."}\n```'
    )
    assert action is Action.SELL
    assert confidence == 0.72
    assert rationale == "Weak breadth."


def test_explicit_action_without_confidence_has_no_fixed_confidence():
    action, confidence, _ = _parse_decision("Final action: BUY")
    assert action is Action.BUY
    assert confidence == 0
