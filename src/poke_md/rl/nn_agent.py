"""Neural battle agent with optional belief-aware tactical search reranking."""

from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING, Optional, Sequence

from poke_md.agents.base import BattleAgent
from poke_md.agents.expectimax import ExpectimaxAgent
from poke_md.agents.heuristic_agent import HeuristicAgent
from poke_md.agents.tactical_agent import TacticalSearchAgent
from poke_md.rl.encoder import (
    ALL_PREVIEW_ORDERS,
    StateEncoder,
    action_to_index,
    index_to_action,
    index_to_preview,
)
from poke_md.rl.models import HAS_TORCH, BattlePolicyValueNet, TeamPreviewNet
from poke_md.showdown.protocol import BattleState, RequestState, extract_legal_actions

if TYPE_CHECKING:
    from poke_md.mechanics.team import PokemonSet

if HAS_TORCH:
    import torch


def _softmax(scores: list[float], temperature: float) -> list[float]:
    if not scores:
        return []
    t = max(1e-4, temperature)
    m = max(scores)
    exps = [math.exp((s - m) / t) for s in scores]
    z = sum(exps) or 1.0
    return [e / z for e in exps]


class NeuralBattleAgent(BattleAgent):
    """Combines TeamPreviewNet + BattlePolicyValueNet with optional heuristic/tactical reranking."""

    def __init__(
        self,
        preview_model: Optional[TeamPreviewNet] = None,
        battle_model: Optional[BattlePolicyValueNet] = None,
        meta_sets: Optional[Sequence[PokemonSet]] = None,
        temperature: float = 0.05,
        search_rerank: bool = True,
        use_expectimax: bool = True,
        use_tactical: bool = True,
        rerank_weight: float = 0.65,
        device: str = "cpu",
        seed: Optional[int] = None,
        name: str = "NeuralBattleAgent",
    ) -> None:
        super().__init__(name=name)
        self.preview_model = preview_model
        self.battle_model = battle_model
        self.temperature = temperature
        self.search_rerank = search_rerank
        self.use_expectimax = use_expectimax
        self.use_tactical = use_tactical
        self.rerank_weight = rerank_weight
        self.device = device
        self._rng = random.Random(seed)
        self.encoder = StateEncoder(meta_sets=meta_sets)
        self._heuristic = HeuristicAgent(meta_sets=meta_sets, seed=seed)
        self._expectimax = ExpectimaxAgent(meta_sets=meta_sets, seed=seed)
        self._tactical = TacticalSearchAgent(meta_sets=meta_sets, seed=seed)

    def reset(self, side_id: str) -> None:
        super().reset(side_id)
        self._heuristic.reset(side_id)
        self._expectimax.reset(side_id)
        self._tactical.reset(side_id)

    def _sample_idx(self, probs: list[float]) -> int:
        if self.temperature <= 0.05:
            return max(range(len(probs)), key=lambda i: probs[i])
        r = self._rng.random()
        acc = 0.0
        for i, p in enumerate(probs):
            acc += p
            if r <= acc:
                return i
        return len(probs) - 1

    def score_team_previews(self, state: BattleState, req: RequestState) -> list[tuple[str, float]]:
        """Return all 60 canonical 6->3 preview commands with predicted probabilities."""
        if self.preview_model is None or not HAS_TORCH:
            if self.use_tactical:
                t_scored = self._tactical.score_team_previews(state, req)
                probs = _softmax([s for _, s in t_scored], temperature=0.35)
                return [(cmd, p) for (cmd, _), p in zip(t_scored, probs)]
            best = self._heuristic.choose_team_preview(state, req)
            return [(best, 1.0)]

        obs = self.encoder.encode_team_preview(state, req, self.side_id)
        self.preview_model.eval()
        with torch.no_grad():
            x = torch.tensor([obs], dtype=torch.float32, device=self.device)
            logits, _ = self.preview_model(x)
            logit_list = logits[0].detach().cpu().tolist()

        probs = _softmax(logit_list, temperature=max(0.1, self.temperature))
        if self.search_rerank and self.use_tactical and self.rerank_weight > 0.0:
            t_scored = self._tactical.score_team_previews(state, req)
            t_probs = _softmax([s for _, s in t_scored], temperature=0.35)
            t_map = {cmd: p for (cmd, _), p in zip(t_scored, t_probs)}
            scored = [
                (
                    index_to_preview(i),
                    (1.0 - self.rerank_weight) * probs[i] + self.rerank_weight * t_map.get(index_to_preview(i), 0.0),
                )
                for i in range(len(ALL_PREVIEW_ORDERS))
            ]
        else:
            scored = [(index_to_preview(i), probs[i]) for i in range(len(ALL_PREVIEW_ORDERS))]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored

    def preview_probabilities(self, state: BattleState, req: RequestState) -> list[float]:
        """Return a length-60 probability distribution aligned with ALL_PREVIEW_ORDERS."""
        n = len(ALL_PREVIEW_ORDERS)
        if self.preview_model is None or not HAS_TORCH:
            return [1.0 / n] * n
        obs = self.encoder.encode_team_preview(state, req, self.side_id)
        self.preview_model.eval()
        with torch.no_grad():
            x = torch.tensor([obs], dtype=torch.float32, device=self.device)
            logits, _ = self.preview_model(x)
            logit_list = logits[0].detach().cpu().tolist()
        return _softmax(logit_list, temperature=max(0.1, self.temperature))

    def action_probabilities(self, state: BattleState, req: RequestState) -> list[float]:
        """Return a length-14 probability distribution over discrete battle actions."""
        from poke_md.rl.encoder import NUM_BATTLE_ACTIONS

        probs = [0.0] * NUM_BATTLE_ACTIONS
        _, scored = self.score_actions(state, req)
        for act, score in scored:
            idx = action_to_index(act)
            if 0 <= idx < NUM_BATTLE_ACTIONS:
                probs[idx] = max(0.0, float(score))
        total = sum(probs)
        if total > 0.0:
            probs = [p / total for p in probs]
        return probs

    def choose_team_preview(self, state: BattleState, req: RequestState) -> str:
        if self.preview_model is None or not HAS_TORCH or len(req.party) < 6:
            if self.use_tactical:
                return self._tactical.choose_team_preview(state, req)
            return self._heuristic.choose_team_preview(state, req)

        scored = self.score_team_previews(state, req)
        if not scored:
            return self._tactical.choose_team_preview(state, req) if self.use_tactical else "team 123"
        if self.temperature <= 0.05:
            return scored[0][0]
        probs = [max(0.0, p) for _, p in scored]
        z = sum(probs) or 1.0
        probs = [p / z for p in probs]
        return scored[self._sample_idx(probs)][0]

    def score_actions(self, state: BattleState, req: RequestState) -> tuple[float, list[tuple[str, float]]]:
        """Return `(win_value_estimate, [(action, score), ...])` sorted best-first."""
        legal = extract_legal_actions(req)
        if not legal:
            return 0.5, [("default", 1.0)]

        if self.battle_model is None or not HAS_TORCH:
            if self.use_tactical:
                t_scored = self._tactical.score_actions(state, req)
                probs = _softmax([s for _, s in t_scored], temperature=25.0)
                return 0.5, [(a, p) for (a, _), p in zip(t_scored, probs)]
            if self.use_expectimax:
                ex_scored = self._expectimax.score_actions(state, req)
                probs = _softmax([s for _, s in ex_scored], temperature=25.0)
                return 0.5, [(a, p) for (a, _), p in zip(ex_scored, probs)]
            best = self._heuristic.choose_action(state, req)
            return 0.5, [(best, 1.0)] + [(a, 0.0) for a in legal if a != best]

        obs = self.encoder.encode_battle_state(state, req, self.side_id)
        mask = self.encoder.encode_legal_mask(req)
        self.battle_model.eval()
        with torch.no_grad():
            x = torch.tensor([obs], dtype=torch.float32, device=self.device)
            m = torch.tensor([mask], dtype=torch.bool, device=self.device)
            logits, value = self.battle_model(x, legal_mask=m)
            logit_list = logits[0].detach().cpu().tolist()
            win_val = float(value[0].item())

        legal_indices = [action_to_index(a) for a in legal]
        legal_indices = [i for i in legal_indices if 0 <= i < len(logit_list)]
        if not legal_indices:
            return win_val, [(legal[0], 1.0)]

        raw_scores = [logit_list[i] for i in legal_indices]
        probs = _softmax(raw_scores, temperature=max(0.1, self.temperature))

        # Optional tactical rerank: blend NN policy probability with 2-ply TacticalSearch (or 1-ply Expectimax)
        if self.search_rerank and self.rerank_weight > 0.0:
            if self.use_tactical:
                t_scored = self._tactical.score_actions(state, req)
                t_probs_list = _softmax([s for _, s in t_scored], temperature=25.0)
                t_map = {action_to_index(a): p for (a, _), p in zip(t_scored, t_probs_list)}
                blended = [
                    (index_to_action(idx), (1.0 - self.rerank_weight) * p + self.rerank_weight * t_map.get(idx, 0.0))
                    for idx, p in zip(legal_indices, probs)
                ]
            elif self.use_expectimax:
                ex_scored = self._expectimax.score_actions(state, req)
                ex_probs_list = _softmax([s for _, s in ex_scored], temperature=25.0)
                ex_map = {action_to_index(a): p for (a, _), p in zip(ex_scored, ex_probs_list)}
                blended = [
                    (index_to_action(idx), (1.0 - self.rerank_weight) * p + self.rerank_weight * ex_map.get(idx, 0.0))
                    for idx, p in zip(legal_indices, probs)
                ]
            else:
                h_choice = self._heuristic.choose_action(state, req)
                h_idx = action_to_index(h_choice)
                blended = [
                    (index_to_action(idx), (1.0 - self.rerank_weight) * p + (self.rerank_weight if idx == h_idx else 0.0))
                    for idx, p in zip(legal_indices, probs)
                ]
            blended.sort(key=lambda item: item[1], reverse=True)
            return win_val, blended

        ranked = [(index_to_action(i), p) for i, p in zip(legal_indices, probs)]
        ranked.sort(key=lambda item: item[1], reverse=True)
        return win_val, ranked

    def choose_action(self, state: BattleState, req: RequestState) -> str:
        legal = extract_legal_actions(req)
        if not legal:
            return "default"
        if len(legal) == 1:
            return legal[0]
        if self.battle_model is None or not HAS_TORCH:
            if self.use_tactical:
                return self._tactical.choose_action(state, req)
            if self.use_expectimax:
                return self._expectimax.choose_action(state, req)
            return self._heuristic.choose_action(state, req)

        _, scored = self.score_actions(state, req)
        if not scored:
            return legal[0]
        if self.temperature <= 0.05:
            return scored[0][0]
        probs = [max(0.0, s) for _, s in scored]
        z = sum(probs) or 1.0
        probs = [p / z for p in probs]
        return scored[self._sample_idx(probs)][0]
