from abc import ABC, abstractmethod

from trading_agent.domain.models import AgentDecision


class Broker(ABC):
    @abstractmethod
    def place(self, decision: AgentDecision, symbol: str, quantity: int) -> dict:
        raise NotImplementedError
