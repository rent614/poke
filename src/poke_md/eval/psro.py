"""Phase 4 PSRO (Policy-Space Response Oracles) co-evolution for Regulation M-D teambuilding."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from poke_md.agents.base import BattleAgent
from poke_md.agents.heuristic_agent import HeuristicAgent
from poke_md.eval.runner import MatchupStats, evaluate_matchup, evaluate_pool_matrix
from poke_md.eval.teambuilder import EvaluatedTeam, EvolutionaryTeamBuilder, MatchupEvalFn
from poke_md.mechanics.team import PokemonSet, Team
from poke_md.showdown.bridge import ShowdownBridge


def solve_meta_nash(
    winrate_matrix: Sequence[Sequence[float]],
    iterations: int = 2000,
    lr: float = 0.05,
) -> list[float]:
    """Approximate a symmetric Nash equilibrium mixture over meta teams via replicator dynamics.

    ``winrate_matrix[i][j]`` is team ``i``'s winrate against team ``j`` in ``[0, 1]``.
    """
    n = len(winrate_matrix)
    if n == 0:
        return []
    if n == 1:
        return [1.0]

    # Convert [0, 1] winrates to zero-sum payoffs in [-1, 1]
    payoff = [[2.0 * winrate_matrix[i][j] - 1.0 for j in range(n)] for i in range(n)]
    weights = [1.0 / n] * n

    for _ in range(iterations):
        # Expected payoff of each pure strategy against current mixture
        expected = [sum(payoff[i][j] * weights[j] for j in range(n)) for i in range(n)]
        avg_payoff = sum(weights[i] * expected[i] for i in range(n))
        updated = [
            max(1e-6, weights[i] * (1.0 + lr * (expected[i] - avg_payoff)))
            for i in range(n)
        ]
        total = sum(updated)
        weights = [w / total for w in updated]

    return [round(w, 6) for w in weights]


class PSROCoEvolver:
    """Alternates finding counter-teams to the current Nash meta and expanding the meta pool."""

    def __init__(
        self,
        bridge: Optional[ShowdownBridge],
        candidate_sets: Sequence[PokemonSet],
        initial_meta_teams: Sequence[Team],
        agent_factory: Optional[Callable[[], BattleAgent]] = None,
        population_size: int = 10,
        games_per_benchmark: int = 4,
        num_workers: int = 4,
        seed: int = 42,
        species_pools: Optional[dict[str, dict[str, Any]]] = None,
        matchup_evaluator: Optional[MatchupEvalFn] = None,
    ) -> None:
        self.bridge = bridge
        self.candidate_sets = list(candidate_sets)
        self.meta_teams: list[Team] = [copy.deepcopy(t) for t in initial_meta_teams]
        self.population_size = population_size
        self.games_per_benchmark = games_per_benchmark
        self.num_workers = num_workers
        self.seed = seed
        self.species_pools = species_pools
        self._matchup_evaluator = matchup_evaluator

        if agent_factory is not None:
            self.agent_factory = agent_factory
        else:
            meta_copy = list(self.candidate_sets)
            self.agent_factory = lambda: HeuristicAgent(meta_sets=meta_copy)

        self.round_idx = 0
        self.nash_weights: list[float] = [1.0 / max(1, len(self.meta_teams))] * len(self.meta_teams)
        self.winrate_matrix: list[list[float]] = []

    def _compute_matrix(self) -> list[list[float]]:
        n = len(self.meta_teams)
        if self._matchup_evaluator is not None:
            mat = [[0.5] * n for _ in range(n)]
            for i in range(n):
                for j in range(i + 1, n):
                    st = self._matchup_evaluator(self.meta_teams[i], self.meta_teams[j], self.seed + i * 31 + j)
                    mat[i][j] = st.p1_winrate
                    mat[j][i] = st.p2_winrate
            return mat

        assert self.bridge is not None
        res = evaluate_pool_matrix(
            bridge=self.bridge,
            teams=self.meta_teams,
            agent_factory=self.agent_factory,
            games_per_pair=self.games_per_benchmark,
            num_workers=self.num_workers,
            base_seed=self.seed + self.round_idx * 500,
        )
        names = res["teams"]
        return [[res["matrix"][r][c] for c in names] for r in names]

    def step(
        self,
        generations: int = 3,
        checkpoint_dir: Optional[str | Path] = None,
        verbose: bool = True,
    ) -> dict[str, Any]:
        """Run one PSRO outer iteration: solve current meta Nash -> evolve best-response counter-team -> update pool."""
        # 1. Solve current meta Nash weights
        self.winrate_matrix = self._compute_matrix()
        self.nash_weights = solve_meta_nash(self.winrate_matrix)

        # 2. Select active benchmark opponents weighted by Nash support (skip near-zero teams if pool grows large)
        active_benchmarks = [
            team for team, w in zip(self.meta_teams, self.nash_weights) if w >= 0.03
        ] or list(self.meta_teams)

        ckpt_file: Optional[Path] = None
        if checkpoint_dir is not None:
            ckpt_root = Path(checkpoint_dir)
            ckpt_root.mkdir(parents=True, exist_ok=True)
            ckpt_file = ckpt_root / f"psro_round_{self.round_idx:02d}_tb.json"

        builder = EvolutionaryTeamBuilder(
            bridge=self.bridge,
            candidate_sets=self.candidate_sets,
            benchmark_teams=active_benchmarks,
            agent_factory=self.agent_factory,
            population_size=self.population_size,
            games_per_benchmark=self.games_per_benchmark,
            num_workers=self.num_workers,
            seed=self.seed + self.round_idx * 101,
            species_pools=self.species_pools,
            matchup_evaluator=self._matchup_evaluator,
        )
        ranked = builder.run(generations=generations, checkpoint_path=ckpt_file, verbose=verbose)
        best_eval: EvaluatedTeam = ranked[0]

        counter_team = copy.deepcopy(best_eval.team)
        counter_team.name = f"psro_r{self.round_idx:02d}_counter"
        counter_team.archetype = "psro_counter"
        self.meta_teams.append(counter_team)

        # 3. Recompute updated meta matrix & Nash distribution
        self.winrate_matrix = self._compute_matrix()
        self.nash_weights = solve_meta_nash(self.winrate_matrix)
        self.round_idx += 1

        counter_idx = len(self.meta_teams) - 1
        counter_vs_meta = {
            self.meta_teams[j].name: round(self.winrate_matrix[counter_idx][j], 4)
            for j in range(counter_idx)
        }
        top_performing = builder.top_performing_sets(min_trials=2, top_k=20)

        summary = {
            "round": self.round_idx,
            "meta_teams": [copy.deepcopy(t) for t in self.meta_teams],
            "meta_team_names": [t.name for t in self.meta_teams],
            "nash_weights": [round(w, 4) for w in self.nash_weights],
            "nash_weights_by_name": {t.name: round(w, 4) for t, w in zip(self.meta_teams, self.nash_weights)},
            "winrate_matrix": self.winrate_matrix,
            "best_counter_team": counter_team,
            "best_counter_winrate": round(best_eval.winrate, 4),
            "best_counter_min_winrate": round(best_eval.min_matchup_winrate, 4),
            "counter_vs_meta": counter_vs_meta,
            "top_performing_sets": top_performing,
        }

        if checkpoint_dir is not None:
            out_path = Path(checkpoint_dir) / f"psro_round_{self.round_idx:02d}_summary.json"
            serializable = dict(summary)
            serializable["meta_teams"] = [t.to_dict() for t in self.meta_teams]
            serializable["best_counter_team"] = counter_team.to_dict()
            out_path.write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")

        if verbose:
            print(f"[PSRO Round {self.round_idx}] added {counter_team.name} (wr={best_eval.winrate:.1%})")
            for name, w in summary["nash_weights_by_name"].items():
                print(f"  Nash weight {name:30s}: {w:.1%}")

        return summary
