"""Random legal battle agent for sanity checks and baseline comparisons."""

from __future__ import annotations

import random
from typing import Optional

from poke_md.agents.base import BattleAgent
from poke_md.showdown.protocol import BattleState, RequestState, extract_legal_actions


class RandomAgent(BattleAgent):
    """Selects uniformly at random among legal team-preview orders and turn actions."""

    def __init__(self, seed: Optional[int] = None, name: str = "RandomAgent") -> None:
        super().__init__(name=name)
        self._rng = random.Random(seed)

    def choose_team_preview(self, state: BattleState, req: RequestState) -> str:
        total = len(req.party)
        pick = min(req.max_team_size, total)
        slots = list(range(1, total + 1))
        chosen = self._rng.sample(slots, k=pick)
        return "team " + "".join(str(s) for s in chosen)

    def choose_action(self, state: BattleState, req: RequestState) -> str:
        legal = extract_legal_actions(req)
        if not legal:
            return "default"
        return self._rng.choice(legal)
