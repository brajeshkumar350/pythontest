from trading_agent.brokers.paper import PaperBroker
from trading_agent.domain.models import AgentDecision, Action
from trading_agent.graph.workflow import _parse_decision, _performance_confidence
from trading_agent.data.symbol_search import _cosine, _embedding, _normalize
from trading_agent.alerts.sms import news_fingerprint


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


def test_confidence_uses_share_performance_and_is_not_fixed():
    snapshot = {
        "day_change": 2.5,
        "30_day_change_pct": 8.0,
        "52_week_range_position_pct": 72,
    }
    bullish = _performance_confidence(snapshot, Action.BUY, 0.35)
    bearish_snapshot = {
        "day_change": -2.5,
        "30_day_change_pct": -8.0,
        "52_week_range_position_pct": 28,
    }
    bearish = _performance_confidence(bearish_snapshot, Action.SELL, 0.35)
    assert bullish != bearish
    assert 0 <= bullish <= 1
    assert 0 <= bearish <= 1


def test_symbol_embedding_normalization_and_similarity():
    assert _normalize("Reliance Industries Ltd.") == "reliance industries ltd"
    assert _cosine(_embedding("reliance"), _embedding("reliance industries")) > 0.3


def test_news_fingerprint_changes_with_news():
    one = [{"title": "First", "url": "https://example.com/1"}]
    two = [{"title": "Second", "url": "https://example.com/2"}]
    assert news_fingerprint("INFY", one) != news_fingerprint("INFY", two)
