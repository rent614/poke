"""Persistent open-ended Elo league, strict hold-out validation and the UniversalTeamOptimizer.

The optimizer keeps a *growing, rotating* opponent league (benchmarks + empirical meta teams +
public replay teams + evolved champions + adversarial Nemesis teams).  Every round the
evolutionary teambuilder is evaluated against a fresh stratified sample of that league, so the
search never over-fits a fixed handful of benchmark teams.  A separate hold-out set, generated
with an independent RNG and never inserted into the league, measures true generalization.
"""

from __future__ import annotations

import copy
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from poke_md.agents import BattleAgent, TacticalSearchAgent
from poke_md.eval.runner import MatchupStats, evaluate_matchup
from poke_md.eval.teambuilder import EvaluatedTeam, EvolutionaryTeamBuilder, MatchupEvalFn
from poke_md.league.meta_generator import EmpiricalMetaGenerator
from poke_md.league.nemesis import NemesisFinder, WeaknessReport
from poke_md.mechanics.team import PokemonSet, Team
from poke_md.showdown.bridge import ShowdownBridge
from poke_md.showdown.protocol import normalize_id

LEAGUE_FILENAME = "league_pool.json"
HOLDOUT_FILENAME = "holdout_teams.json"
BANDIT_FILENAME = "bandit_state.json"


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def team_signature(team: Team) -> str:
    """Canonical, order-independent ``species@item`` signature used for deduplication."""
    parts = sorted(f"{normalize_id(p.species)}@{normalize_id(p.item or '')}" for p in team.pokemon)
    return "|".join(parts)


# ----------------------------------------------------------------------
# League entries
# ----------------------------------------------------------------------
@dataclass
class LeagueEntry:
    team_id: str
    team: Team
    elo: float = 1500.0
    games: int = 0
    wins: int = 0
    losses: int = 0
    ties: int = 0
    origin: str = "benchmark"
    created_round: int = 0

    @property
    def winrate(self) -> float:
        if self.games <= 0:
            return 0.5
        return (self.wins + 0.5 * self.ties) / self.games

    def to_dict(self) -> dict[str, Any]:
        return {
            "team_id": self.team_id,
            "team": self.team.to_dict(),
            "elo": round(self.elo, 3),
            "games": self.games,
            "wins": self.wins,
            "losses": self.losses,
            "ties": self.ties,
            "winrate": round(self.winrate, 4),
            "origin": self.origin,
            "created_round": self.created_round,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LeagueEntry":
        return cls(
            team_id=str(data["team_id"]),
            team=Team.from_dict(data["team"]),
            elo=float(data.get("elo", 1500.0)),
            games=int(data.get("games", 0)),
            wins=int(data.get("wins", 0)),
            losses=int(data.get("losses", 0)),
            ties=int(data.get("ties", 0)),
            origin=str(data.get("origin", "benchmark")),
            created_round=int(data.get("created_round", 0)),
        )


# ----------------------------------------------------------------------
# Ranked league
# ----------------------------------------------------------------------
class RankedLeague:
    """Open-ended Elo-rated opponent pool with stratified sampling and capacity pruning."""

    def __init__(self, max_active_teams: int = 200, k_factor: float = 24.0, seed: int = 42) -> None:
        self.max_active_teams = max(1, int(max_active_teams))
        self.k_factor = float(k_factor)
        self.seed = seed
        self.entries: dict[str, LeagueEntry] = {}
        self.archived: list[LeagueEntry] = []
        self.round_idx: int = 0
        self._next_id: int = 0
        self._sig_index: dict[str, str] = {}
        self._rng = random.Random(seed)

    # -- identity ------------------------------------------------------
    @staticmethod
    def team_signature(team: Team) -> str:
        return team_signature(team)

    def find_by_team(self, team: Team) -> Optional[LeagueEntry]:
        tid = self._sig_index.get(team_signature(team))
        return self.entries.get(tid) if tid is not None else None

    def __len__(self) -> int:
        return len(self.entries)

    def __contains__(self, team_id: object) -> bool:
        return team_id in self.entries

    def add_team(
        self,
        team: Team,
        origin: str = "evolved",
        elo: float = 1500.0,
        created_round: int = 0,
    ) -> LeagueEntry:
        """Add ``team`` (deep-copied) unless an identical species+item team is already active."""
        sig = team_signature(team)
        existing_id = self._sig_index.get(sig)
        if existing_id is not None and existing_id in self.entries:
            return self.entries[existing_id]
        self._next_id += 1
        slug = normalize_id(team.name)[:24] or "team"
        team_id = f"{origin}_{self._next_id:05d}_{slug}"
        entry = LeagueEntry(
            team_id=team_id,
            team=copy.deepcopy(team),
            elo=float(elo),
            origin=origin,
            created_round=int(created_round),
        )
        self.entries[team_id] = entry
        self._sig_index[sig] = team_id
        return entry

    # -- ratings -------------------------------------------------------
    def update_elo(
        self,
        id_a: str,
        id_b: str,
        score_a: float,
        n_games: int = 1,
        wins_a: int = 0,
        losses_a: int = 0,
        ties: int = 0,
    ) -> tuple[float, float]:
        """Standard Elo update for a (multi-game) match; ``score_a`` is A's score in [0, 1].

        The K-factor is scaled by ``sqrt(n_games)`` so a 4-game series moves ratings more than a
        single game without letting long series swing them wildly.
        """
        a = self.entries[id_a]
        b = self.entries[id_b]
        n = max(1, int(n_games))
        score_a = min(1.0, max(0.0, float(score_a)))
        expected_a = 1.0 / (1.0 + 10.0 ** ((b.elo - a.elo) / 400.0))
        delta = self.k_factor * math.sqrt(n) * (score_a - expected_a)
        a.elo += delta
        b.elo -= delta

        if wins_a + losses_a + ties <= 0:
            wins_a = int(round(score_a * n))
            losses_a = n - wins_a
            ties = 0
        a.games += n
        b.games += n
        a.wins += wins_a
        a.losses += losses_a
        a.ties += ties
        b.wins += losses_a
        b.losses += wins_a
        b.ties += ties
        return a.elo, b.elo

    # -- sampling ------------------------------------------------------
    def sample_opponents(self, n: int, exclude_ids: set[str] | None = None) -> list[LeagueEntry]:
        """Stratified draw: ~50% top Elo third, ~30% middle third, ~20% bottom third (wildcards)."""
        exclude = exclude_ids or set()
        pool = sorted(
            (e for tid, e in self.entries.items() if tid not in exclude),
            key=lambda e: e.elo,
            reverse=True,
        )
        n = max(0, int(n))
        if n == 0 or not pool:
            return []
        if n >= len(pool):
            return list(pool)

        third = len(pool) / 3.0
        tiers = [
            pool[: int(round(third))],
            pool[int(round(third)): int(round(2 * third))],
            pool[int(round(2 * third)):],
        ]
        n_top = int(round(0.5 * n))
        n_mid = int(round(0.3 * n))
        quotas = [n_top, n_mid, n - n_top - n_mid]

        chosen: list[LeagueEntry] = []
        leftovers: list[LeagueEntry] = []
        for tier, quota in zip(tiers, quotas):
            tier = list(tier)
            self._rng.shuffle(tier)
            chosen.extend(tier[:quota])
            leftovers.extend(tier[quota:])
        if len(chosen) < n:  # a tier was too small: backfill from whatever is left
            self._rng.shuffle(leftovers)
            chosen.extend(leftovers[: n - len(chosen)])
        return chosen

    # -- capacity ------------------------------------------------------
    def prune_to_capacity(self) -> list[LeagueEntry]:
        """Archive the lowest-Elo entries beyond capacity, sparing under-evaluated newcomers."""
        excess = len(self.entries) - self.max_active_teams
        if excess <= 0:
            return []
        by_elo = sorted(self.entries.values(), key=lambda e: e.elo)
        seasoned = [e for e in by_elo if e.games >= 2]
        newcomers = [e for e in by_elo if e.games < 2]
        victims = (seasoned + newcomers)[:excess]
        for e in victims:
            del self.entries[e.team_id]
            sig = team_signature(e.team)
            if self._sig_index.get(sig) == e.team_id:
                del self._sig_index[sig]
            self.archived.append(e)
        return victims

    def leaderboard(self, top_k: int = 20) -> list[LeagueEntry]:
        return sorted(self.entries.values(), key=lambda e: e.elo, reverse=True)[: max(0, top_k)]

    # -- persistence ---------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "max_active_teams": self.max_active_teams,
            "k_factor": self.k_factor,
            "seed": self.seed,
            "round_idx": self.round_idx,
            "next_id": self._next_id,
            "entries": [e.to_dict() for e in self.entries.values()],
            "archived": [e.to_dict() for e in self.archived],
        }

    def save(self, path: str | Path) -> None:
        _atomic_write_json(Path(path), self.to_dict())

    @classmethod
    def load(cls, path: str | Path) -> "RankedLeague":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        league = cls(
            max_active_teams=int(raw.get("max_active_teams", 200)),
            k_factor=float(raw.get("k_factor", 24.0)),
            seed=int(raw.get("seed", 42)),
        )
        league.round_idx = int(raw.get("round_idx", 0))
        league._next_id = int(raw.get("next_id", 0))
        for d in raw.get("entries", []):
            e = LeagueEntry.from_dict(d)
            league.entries[e.team_id] = e
            league._sig_index[team_signature(e.team)] = e.team_id
        league.archived = [LeagueEntry.from_dict(d) for d in raw.get("archived", [])]
        # Fresh but reproducible sampling stream after resume
        league._rng = random.Random(league.seed + 7919 * league.round_idx)
        return league


# ----------------------------------------------------------------------
# Hold-out validation
# ----------------------------------------------------------------------
@dataclass
class HoldoutResult:
    team: Team
    league_elo: float
    holdout_winrate: float
    holdout_min_winrate: float
    holdout_games: int
    nemesis_winrate: float
    weakness_report: WeaknessReport
    generalization_score: float

    def to_dict(self) -> dict[str, Any]:
        report = self.weakness_report
        return {
            "team": self.team.to_dict(),
            "league_elo": round(self.league_elo, 2),
            "holdout_winrate": round(self.holdout_winrate, 4),
            "holdout_min_winrate": round(self.holdout_min_winrate, 4),
            "holdout_games": self.holdout_games,
            "nemesis_winrate": round(self.nemesis_winrate, 4),
            "weakness_report": report.to_dict() if report is not None else None,
            "generalization_score": round(self.generalization_score, 4),
        }


def _elo_term(elo: float) -> float:
    return min(1.0, max(0.0, (elo - 1300.0) / 400.0))


def _stats_games(stats: MatchupStats) -> int:
    return int(stats.p1_wins + stats.p2_wins + stats.ties)


# ----------------------------------------------------------------------
# Universal optimizer
# ----------------------------------------------------------------------
class UniversalTeamOptimizer:
    """League-driven evolutionary optimizer with Nemesis hole-checks and strict hold-out validation."""

    def __init__(
        self,
        bridge: ShowdownBridge | None,
        candidate_sets: Sequence[PokemonSet],
        initial_teams: Sequence[Team],
        species_pools: dict[str, dict[str, Any]] | None = None,
        agent_factory: Callable[[], BattleAgent] | None = None,
        work_dir: str | Path | None = None,
        holdout_size: int = 60,
        initial_meta_teams_count: int = 40,
        opponents_per_eval: int = 16,
        games_per_opponent: int = 2,
        population_size: int = 14,
        max_league_size: int = 200,
        num_workers: int = 4,
        seed: int = 42,
        matchup_evaluator: MatchupEvalFn | None = None,
    ) -> None:
        self.bridge = bridge
        self.candidate_sets: list[PokemonSet] = list(candidate_sets)
        self.initial_teams: list[Team] = list(initial_teams)
        self.species_pools = species_pools
        if agent_factory is None:
            meta_copy = list(candidate_sets)
            agent_factory = lambda: TacticalSearchAgent(meta_sets=meta_copy)  # noqa: E731
        self.agent_factory: Callable[[], BattleAgent] = agent_factory
        self.work_dir: Optional[Path] = Path(work_dir) if work_dir is not None else None
        if self.work_dir is not None:
            self.work_dir.mkdir(parents=True, exist_ok=True)
        self.holdout_size = max(0, int(holdout_size))
        self.initial_meta_teams_count = max(0, int(initial_meta_teams_count))
        self.opponents_per_eval = max(1, int(opponents_per_eval))
        self.games_per_opponent = max(1, int(games_per_opponent))
        self.population_size = max(2, int(population_size))
        self.max_league_size = max(1, int(max_league_size))
        self.num_workers = max(1, int(num_workers))
        self.seed = seed
        self.matchup_evaluator = matchup_evaluator
        self._packed_cache: dict[str, str] = {}
        self.history: list[dict[str, Any]] = []

        self.meta_gen = EmpiricalMetaGenerator(
            self.candidate_sets, benchmark_teams=self.initial_teams, seed=seed
        )
        self.nemesis_finder = NemesisFinder(self.candidate_sets, seed=seed)

        # Hold-out first so the league can be kept strictly disjoint from it.
        self.holdout_teams: list[Team] = self._load_or_create_holdout()
        self._holdout_sigs: set[str] = {team_signature(t) for t in self.holdout_teams}

        self.bandit_state: dict[str, Any] = self._load_bandit_state()

        league_path = self._path(LEAGUE_FILENAME)
        if league_path is not None and league_path.exists():
            self.league = RankedLeague.load(league_path)
            self.league.max_active_teams = self.max_league_size
            # Defensive: purge anything that collides with the hold-out set.
            for entry in list(self.league.entries.values()):
                if team_signature(entry.team) in self._holdout_sigs:
                    del self.league.entries[entry.team_id]
                    self.league._sig_index.pop(team_signature(entry.team), None)
        else:
            self.league = RankedLeague(max_active_teams=self.max_league_size, seed=seed)
            for team in self.initial_teams:
                self._add_to_league(team, origin="benchmark", created_round=0)
            if self.initial_meta_teams_count > 0:
                for team in self.meta_gen.sample_teams(self.initial_meta_teams_count, prefix="meta_seed"):
                    self._add_to_league(team, origin="meta_gen", created_round=0)
            self.save_league()

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------
    def _path(self, name: str) -> Optional[Path]:
        return self.work_dir / name if self.work_dir is not None else None

    def save_league(self) -> None:
        path = self._path(LEAGUE_FILENAME)
        if path is not None:
            self.league.save(path)

    def _load_or_create_holdout(self) -> list[Team]:
        path = self._path(HOLDOUT_FILENAME)
        if path is not None and path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            return [Team.from_dict(d) for d in raw.get("teams", [])]

        teams: list[Team] = []
        if self.holdout_size > 0:
            # Independent RNG stream: hold-out teams are never produced by the league's generator.
            holdout_gen = EmpiricalMetaGenerator(
                self.candidate_sets, benchmark_teams=self.initial_teams, seed=self.seed + 77777
            )
            seen = {team_signature(t) for t in self.initial_teams}
            attempts = 0
            while len(teams) < self.holdout_size and attempts < self.holdout_size * 6:
                attempts += 1
                team = holdout_gen.sample_team(name=f"holdout_{len(teams) + 1:03d}")
                sig = team_signature(team)
                if sig in seen:
                    continue
                seen.add(sig)
                teams.append(team)
        if path is not None:
            _atomic_write_json(
                path,
                {"seed": self.seed + 77777, "count": len(teams), "teams": [t.to_dict() for t in teams]},
            )
        return teams

    def _load_bandit_state(self) -> dict[str, Any]:
        path = self._path(BANDIT_FILENAME)
        if path is not None and path.exists():
            try:
                return dict(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                return {}
        return {}

    def _save_bandit_state(self) -> None:
        path = self._path(BANDIT_FILENAME)
        if path is not None:
            _atomic_write_json(path, self.bandit_state)

    def _add_to_league(self, team: Team, origin: str, created_round: int) -> Optional[LeagueEntry]:
        """Add to the league unless the team collides with the hold-out set (strict isolation)."""
        if team_signature(team) in self._holdout_sigs:
            return None
        return self.league.add_team(team, origin=origin, created_round=created_round)

    # ------------------------------------------------------------------
    # Battles
    # ------------------------------------------------------------------
    def _packed(self, team: Team) -> str:
        assert self.bridge is not None
        key = team.to_showdown_paste()
        if key not in self._packed_cache:
            self._packed_cache[key] = self.bridge.pack_team(team)
        return self._packed_cache[key]

    def _play(self, team_a: Team, team_b: Team, seed: int, n_games: Optional[int] = None) -> MatchupStats:
        if self.matchup_evaluator is not None:
            return self.matchup_evaluator(team_a, team_b, seed)
        if self.bridge is None:
            raise RuntimeError("ShowdownBridge is required when matchup_evaluator is not provided.")
        return evaluate_matchup(
            bridge=self.bridge,
            team1=team_a,
            team2=team_b,
            agent1_factory=self.agent_factory,
            agent2_factory=self.agent_factory,
            n_games=n_games or self.games_per_opponent,
            num_workers=self.num_workers,
            swap_sides=True,
            base_seed=seed,
            team1_packed=self._packed(team_a),
            team2_packed=self._packed(team_b),
        )

    def _elo_from_stats(self, id_a: str, id_b: str, stats: MatchupStats) -> None:
        n = _stats_games(stats)
        if n <= 0 or id_a not in self.league.entries or id_b not in self.league.entries:
            return
        self.league.update_elo(
            id_a, id_b, stats.p1_winrate, n_games=n,
            wins_a=stats.p1_wins, losses_a=stats.p2_wins, ties=stats.ties,
        )

    def _nemesis(self, team: Team, n_games: int, seed: int) -> WeaknessReport:
        return self.nemesis_finder.evaluate_against_nemesis(
            team,
            self.bridge,
            self.agent_factory,
            n_games=n_games,
            num_workers=self.num_workers,
            seed=seed,
            matchup_evaluator=self.matchup_evaluator,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def ingest_public_replays(self, format_id: str, max_replays: int = 30) -> int:
        """Pull teams from public Showdown replays into the league; returns the number newly added."""
        teams = self.meta_gen.fetch_replay_teams(format_id, max_replays=max_replays)
        before = set(self.league.entries)
        added = 0
        for team in teams:
            entry = self._add_to_league(team, origin="replay", created_round=self.league.round_idx)
            if entry is not None and entry.team_id not in before:
                before.add(entry.team_id)
                added += 1
        if teams:
            self.meta_gen.update_weights_from_teams(teams, boost=1.0)
        self.save_league()
        return added

    def run_round(
        self,
        generations: int = 5,
        nemesis_top_k: int = 4,
        dynamic_opponents_per_round: int = 8,
        verbose: bool = True,
    ) -> dict[str, Any]:
        r = self.league.round_idx
        round_seed = self.seed + 1013 * (r + 1)

        # 1. Inject fresh empirical-meta opponents
        if dynamic_opponents_per_round > 0:
            for team in self.meta_gen.sample_teams(dynamic_opponents_per_round, prefix=f"meta_r{r:03d}"):
                self._add_to_league(team, origin="meta_gen", created_round=r)

        # 2. Stratified opponent batch (names rewritten to unique league ids for the builder)
        opponents = self.league.sample_opponents(self.opponents_per_eval)
        opp_teams: list[Team] = []
        for entry in opponents:
            t = copy.deepcopy(entry.team)
            t.name = entry.team_id
            opp_teams.append(t)
        if verbose:
            tiers = {}
            for e in opponents:
                tiers[e.origin] = tiers.get(e.origin, 0) + 1
            print(f"[League r{r:03d}] league={len(self.league)} sampled {len(opponents)} opponents {tiers}")

        # 3. Evolutionary search against the sampled league
        builder = EvolutionaryTeamBuilder(
            bridge=self.bridge,
            candidate_sets=self.candidate_sets,
            benchmark_teams=opp_teams,
            agent_factory=self.agent_factory,
            population_size=self.population_size,
            games_per_benchmark=self.games_per_opponent,
            num_workers=self.num_workers,
            seed=round_seed,
            species_pools=self.species_pools,
            sampling_mode="ucb",
            seed_from_benchmarks=True,
            matchup_evaluator=self.matchup_evaluator,
        )
        saved_stats = self.bandit_state.get("set_stats")
        if isinstance(saved_stats, dict) and saved_stats:
            for sid, st in saved_stats.items():
                if sid in builder.set_stats:
                    builder.set_stats[sid].update(st)
            builder.total_set_trials = int(self.bandit_state.get("total_set_trials", 0))
        ckpt = self._path(f"round_{r:03d}_tb_checkpoint.json")
        evaluated = builder.run(generations=generations, checkpoint_path=ckpt, verbose=verbose)
        self.bandit_state = {"set_stats": builder.set_stats, "total_set_trials": builder.total_set_trials}

        # Unique evolved teams, best first
        unique: list[EvaluatedTeam] = []
        seen_sigs: set[str] = set()
        for ev in sorted(evaluated, key=lambda x: x.fitness, reverse=True):
            sig = team_signature(ev.team)
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            unique.append(ev)

        # 4. Nemesis hole-check on the top-k evolved teams
        k = max(1, int(nemesis_top_k))
        checked: list[tuple[float, EvaluatedTeam, WeaknessReport]] = []
        for idx, ev in enumerate(unique[:k]):
            report = self._nemesis(ev.team, n_games=max(2, 2 * self.games_per_opponent), seed=round_seed + 31 * idx)
            combined = 0.70 * ev.fitness + 0.30 * (report.nemesis_winrate or 0.0)
            checked.append((combined, ev, report))
            if verbose:
                print(
                    f"[Nemesis r{r:03d}] {ev.team.name}: fitness={ev.fitness:.3f} "
                    f"vs-nemesis={(report.nemesis_winrate or 0.0):.1%} combined={combined:.3f} "
                    f"holes={report.unresisted_attack_types}"
                )
        checked.sort(key=lambda x: x[0], reverse=True)

        # Nemesis teams that beat (or tie) their target join the league; always keep the most dangerous one.
        nemesis_ids: dict[int, str] = {}
        by_danger = sorted(
            [c for c in checked if c[2].nemesis_team is not None],
            key=lambda c: c[2].nemesis_winrate or 0.0,
        )
        for rank, (_, ev, report) in enumerate(by_danger):
            if rank > 0 and (report.nemesis_winrate or 0.0) > 0.5:
                continue
            entry = self._add_to_league(report.nemesis_team, origin="nemesis", created_round=r)
            if entry is not None:
                nemesis_ids[id(ev)] = entry.team_id

        # 5. Add top diverse evolved teams and rate them
        chosen: list[EvaluatedTeam] = []
        for ev in [c[1] for c in checked] + unique[k:]:
            species = {normalize_id(p.species) for p in ev.team.pokemon}
            if any(len(species & {normalize_id(p.species) for p in c.team.pokemon}) >= 5 for c in chosen):
                continue
            chosen.append(ev)
            if len(chosen) >= k:
                break

        evolved_ids: list[str] = []
        for idx, ev in enumerate(chosen):
            entry = self._add_to_league(ev.team, origin="evolved", created_round=r)
            if entry is None:
                continue
            evolved_ids.append(entry.team_id)
            # Free signal: matches already played inside the builder
            for opp_name, stats in ev.details.items():
                if opp_name in self.league.entries and opp_name != entry.team_id:
                    self._elo_from_stats(entry.team_id, opp_name, stats)
            # Fresh stratified sample for an independent rating signal
            fresh = self.league.sample_opponents(
                max(4, self.opponents_per_eval // 2),
                exclude_ids={entry.team_id} | set(ev.details.keys()),
            )
            for j, opp in enumerate(fresh):
                stats = self._play(entry.team, opp.team, seed=round_seed + 5003 + 97 * idx + 13 * j)
                self._elo_from_stats(entry.team_id, opp.team_id, stats)
            # Nemesis series also counts toward Elo
            nem_id = nemesis_ids.get(id(ev))
            report = next((c[2] for c in checked if c[1] is ev), None)
            if nem_id is not None and report is not None and report.nemesis_winrate is not None:
                n = max(2, 2 * self.games_per_opponent)
                self.league.update_elo(entry.team_id, nem_id, report.nemesis_winrate, n_games=n)

        archived_now = self.league.prune_to_capacity()
        self.league.round_idx += 1
        top_teams = [e.team for e in self.league.leaderboard(20)]
        if top_teams:
            self.meta_gen.update_weights_from_teams(top_teams, boost=1.0)

        best_combined, best_ev, best_report = checked[0] if checked else (0.0, unique[0], None)
        leaderboard = [self._leader_row(e) for e in self.league.leaderboard(10)]
        top_sets = builder.top_performing_sets(min_trials=1, top_k=20)

        summary: dict[str, Any] = {
            "round": r,
            "league_size": len(self.league),
            "archived_size": len(self.league.archived),
            "archived_this_round": len(archived_now),
            "best_team": best_ev.team,
            "best_fitness": best_ev.fitness,
            "best_combined_score": best_combined,
            "best_nemesis_winrate": (best_report.nemesis_winrate if best_report is not None else None),
            "weakness_report": best_report,
            "evolved_ids": evolved_ids,
            "nemesis_ids": list(nemesis_ids.values()),
            "opponent_ids": [e.team_id for e in opponents],
            "leaderboard": leaderboard,
            "top_performing_sets": top_sets,
        }
        self.history.append(
            {"round": r, "best_fitness": round(best_ev.fitness, 4), "league_size": len(self.league)}
        )

        self.save_league()
        self._save_bandit_state()
        summary_path = self._path(f"round_{r:03d}_summary.json")
        if summary_path is not None:
            serializable = dict(summary)
            serializable["best_team"] = best_ev.team.to_dict()
            serializable["weakness_report"] = best_report.to_dict() if best_report is not None else None
            _atomic_write_json(summary_path, serializable)
        if verbose:
            print(
                f"[League r{r:03d}] done: league={len(self.league)} archived={len(self.league.archived)} "
                f"best={best_ev.team.name} fitness={best_ev.fitness:.3f}"
            )
        return summary

    @staticmethod
    def _leader_row(entry: LeagueEntry) -> dict[str, Any]:
        return {
            "team_id": entry.team_id,
            "elo": round(entry.elo, 1),
            "games": entry.games,
            "winrate": round(entry.winrate, 4),
            "origin": entry.origin,
            "created_round": entry.created_round,
            "species": [p.species for p in entry.team.pokemon],
        }

    def evaluate_holdout(
        self,
        teams: Sequence[Team],
        games_per_holdout: int = 2,
        nemesis_games: int = 6,
        verbose: bool = True,
    ) -> list[HoldoutResult]:
        """Score candidates on the unseen hold-out set plus their own adversarial Nemesis."""
        results: list[HoldoutResult] = []
        for t_idx, team in enumerate(teams):
            winrates: list[float] = []
            total_games = 0
            for h_idx, hteam in enumerate(self.holdout_teams):
                stats = self._play(
                    team, hteam,
                    seed=self.seed + 77777 + 1009 * t_idx + 17 * h_idx,
                    n_games=max(1, int(games_per_holdout)),
                )
                n = _stats_games(stats)
                if n <= 0:
                    continue
                total_games += n
                winrates.append(stats.p1_winrate)
            hold_wr = sum(winrates) / len(winrates) if winrates else 0.0
            hold_min = min(winrates) if winrates else 0.0

            report = self._nemesis(team, n_games=max(1, int(nemesis_games)), seed=self.seed + 4242 + 131 * t_idx)
            nem_wr = float(report.nemesis_winrate or 0.0)
            entry = self.league.find_by_team(team)
            elo = entry.elo if entry is not None else 1500.0
            score = 0.55 * hold_wr + 0.25 * nem_wr + 0.20 * _elo_term(elo)
            results.append(
                HoldoutResult(
                    team=team,
                    league_elo=elo,
                    holdout_winrate=hold_wr,
                    holdout_min_winrate=hold_min,
                    holdout_games=total_games,
                    nemesis_winrate=nem_wr,
                    weakness_report=report,
                    generalization_score=score,
                )
            )
            if verbose:
                print(
                    f"[Holdout] {team.name}: holdout={hold_wr:.1%} (min {hold_min:.1%}, {total_games} games) "
                    f"nemesis={nem_wr:.1%} elo={elo:.0f} -> score={score:.3f}"
                )
        results.sort(key=lambda r: r.generalization_score, reverse=True)
        return results


__all__ = [
    "HoldoutResult",
    "LeagueEntry",
    "RankedLeague",
    "UniversalTeamOptimizer",
    "team_signature",
]
