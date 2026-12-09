"""Parallel Showdown battle evaluator and round-robin matchup matrix generator."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

from poke_md.showdown.bridge import BattleResult, ShowdownBridge

if TYPE_CHECKING:
    from poke_md.agents.base import BattleAgent
    from poke_md.mechanics.team import Team


@dataclass
class MatchupStats:
    """Aggregated outcome statistics for team1 vs team2."""

    team1_name: str
    team2_name: str
    games: int
    p1_wins: int
    p2_wins: int
    ties: int
    errors: int
    avg_turns: float
    p1_slot_picks: dict[str, int] = field(default_factory=dict)

    @property
    def p1_winrate(self) -> float:
        valid = self.p1_wins + self.p2_wins + self.ties
        if valid <= 0:
            return 0.0
        return (self.p1_wins + 0.5 * self.ties) / valid

    @property
    def p2_winrate(self) -> float:
        valid = self.p1_wins + self.p2_wins + self.ties
        if valid <= 0:
            return 0.0
        return (self.p2_wins + 0.5 * self.ties) / valid

    def to_dict(self) -> dict[str, Any]:
        return {
            "team1_name": self.team1_name,
            "team2_name": self.team2_name,
            "games": self.games,
            "p1_wins": self.p1_wins,
            "p2_wins": self.p2_wins,
            "ties": self.ties,
            "errors": self.errors,
            "p1_winrate": round(self.p1_winrate, 4),
            "p2_winrate": round(self.p2_winrate, 4),
            "avg_turns": round(self.avg_turns, 2),
        }


def _team_name(team: str | Team, default: str) -> str:
    if isinstance(team, str):
        return default
    return getattr(team, "name", default) or default


def _make_seed(base_seed: int, game_idx: int) -> list[int]:
    # Showdown PRNG expects 4 16-bit unsigned integers
    s = (base_seed * 10007 + game_idx * 7919) & 0xFFFFFFFF
    return [
        (s >> 0) & 0xFFFF or 1,
        (s >> 8) & 0xFFFF or 2,
        ((s * 31) >> 4) & 0xFFFF or 3,
        ((s * 127) >> 12) & 0xFFFF or 4,
    ]


def evaluate_matchup(
    bridge: ShowdownBridge,
    team1: str | Team,
    team2: str | Team,
    agent1_factory: Callable[[], BattleAgent],
    agent2_factory: Callable[[], BattleAgent],
    n_games: int = 10,
    num_workers: int = 4,
    swap_sides: bool = True,
    base_seed: int = 42,
    team1_packed: Optional[str] = None,
    team2_packed: Optional[str] = None,
) -> MatchupStats:
    """Run ``n_games`` Showdown battles in parallel across OS Node subprocesses.

    Uses ``ThreadPoolExecutor`` because each battle runs in its own Node.js process,
    giving true multi-core parallelism while avoiding pickling issues with closures in Colab.
    """
    t1_name = _team_name(team1, "Team1")
    t2_name = _team_name(team2, "Team2")

    packed1 = team1_packed if team1_packed is not None else bridge.pack_team(team1)
    packed2 = team2_packed if team2_packed is not None else bridge.pack_team(team2)

    def _run_one(game_idx: int) -> tuple[bool, BattleResult]:
        swapped = swap_sides and (game_idx % 2 == 1)
        seed = _make_seed(base_seed, game_idx)
        a1 = agent1_factory()
        a2 = agent2_factory()
        if not swapped:
            res = bridge.run_battle(
                team1=team1,
                team2=team2,
                agent1=a1,
                agent2=a2,
                seed=seed,
                team1_packed=packed1,
                team2_packed=packed2,
            )
            return False, res
        res = bridge.run_battle(
            team1=team2,
            team2=team1,
            agent1=a2,
            agent2=a1,
            seed=seed,
            team1_packed=packed2,
            team2_packed=packed1,
        )
        return True, res

    p1_wins = 0
    p2_wins = 0
    ties = 0
    errors = 0
    total_turns = 0
    p1_slot_picks: dict[str, int] = {}

    workers = max(1, min(num_workers, n_games))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run_one, i) for i in range(n_games)]
        for fut in as_completed(futures):
            try:
                swapped, res = fut.result()
            except Exception:
                errors += 1
                continue
            total_turns += res.turns
            if res.error:
                errors += 1
                continue
            brought = res.p2_brought if swapped else res.p1_brought
            for sp in brought:
                p1_slot_picks[sp] = p1_slot_picks.get(sp, 0) + 1
            if res.winner_side is None:
                ties += 1
            elif (res.winner_side == "p1" and not swapped) or (res.winner_side == "p2" and swapped):
                p1_wins += 1
            else:
                p2_wins += 1

    valid_games = p1_wins + p2_wins + ties
    avg_turns = total_turns / max(1, valid_games)
    return MatchupStats(
        team1_name=t1_name,
        team2_name=t2_name,
        games=n_games,
        p1_wins=p1_wins,
        p2_wins=p2_wins,
        ties=ties,
        errors=errors,
        avg_turns=avg_turns,
        p1_slot_picks=p1_slot_picks,
    )


def evaluate_pool_matrix(
    bridge: ShowdownBridge,
    teams: Sequence[Team],
    agent_factory: Callable[[], BattleAgent],
    games_per_pair: int = 6,
    num_workers: int = 4,
    base_seed: int = 100,
) -> dict[str, Any]:
    """Run a round-robin evaluation across a pool of teams and return a winrate matrix."""
    names = [_team_name(t, f"Team_{i+1}") for i, t in enumerate(teams)]
    packed = [bridge.pack_team(t) for t in teams]

    matrix: dict[str, dict[str, float]] = {n: {m: 0.5 for m in names} for n in names}
    pairs: list[dict[str, Any]] = []

    pair_idx = 0
    for i in range(len(teams)):
        for j in range(i + 1, len(teams)):
            stats = evaluate_matchup(
                bridge=bridge,
                team1=teams[i],
                team2=teams[j],
                agent1_factory=agent_factory,
                agent2_factory=agent_factory,
                n_games=games_per_pair,
                num_workers=num_workers,
                swap_sides=True,
                base_seed=base_seed + pair_idx * 97,
                team1_packed=packed[i],
                team2_packed=packed[j],
            )
            matrix[names[i]][names[j]] = round(stats.p1_winrate, 4)
            matrix[names[j]][names[i]] = round(stats.p2_winrate, 4)
            pairs.append(stats.to_dict())
            pair_idx += 1

    overall: dict[str, float] = {}
    for n in names:
        opponents = [v for k, v in matrix[n].items() if k != n]
        overall[n] = round(sum(opponents) / len(opponents), 4) if opponents else 0.5

    return {
        "teams": names,
        "matrix": matrix,
        "overall_winrate": overall,
        "pairs": pairs,
    }
