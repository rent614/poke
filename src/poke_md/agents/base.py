"""Abstract base class for Pokemon Singles battle agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from poke_md.showdown.protocol import BattleState, RequestState


class BattleAgent(ABC):
    """Interface implemented by all rule-based, search, and RL battle agents."""

    def __init__(self, name: Optional[str] = None) -> None:
        self.name = name or self.__class__.__name__
        self.side_id: str = "p1"

    def reset(self, side_id: str) -> None:
        """Called before each battle starts."""
        self.side_id = side_id

    @abstractmethod
    def choose_team_preview(self, state: BattleState, req: RequestState) -> str:
        """Return a Showdown team-preview command such as `'team 123'`."""

    @abstractmethod
    def choose_action(self, state: BattleState, req: RequestState) -> str:
        """Return a legal Showdown choice such as `'move 1'`, `'move 2 mega'`, or `'switch 3'`."""
