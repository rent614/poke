"""Unit tests for the open-ended league: meta generator, Nemesis finder, Elo league and optimizer."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
import zlib
from collections import Counter
from pathlib import Path

from poke_md.eval.runner import MatchupStats
from poke_md.league import (
    EmpiricalMetaGenerator,
    HoldoutResult,
    LeagueEntry,
    NemesisFinder,
    RankedLeague,
    UniversalTeamOptimizer,
    WeaknessReport,
)
from poke_md.league.ranked_league import team_signature
from poke_md.mechanics.team import PokemonSet, Team, base_species, load_meta_pool, load_species_pools

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
FULL_DEX = DATA_DIR / "reg_md_full_dex_pool.json"

_FAVORED = {"Heatran", "Archaludon", "Latios", "Garchomp", "Primarina", "Dondozo", "Kingambit", "Gholdengo"}


def _mock_matchup_evaluator(team1: Team, team2: Team, seed: int) -> MatchupStats:
    """Deterministic fast evaluator: favored species + a stable per-pairing perturbation."""
    s1 = sum(1 for p in team1.pokemon if p.species.split("-")[0] in _FAVORED)
    s2 = sum(1 for p in team2.pokemon if p.species.split("-")[0] in _FAVORED)
    jitter = zlib.crc32((team_signature(team1) + "/" + team_signature(team2)).encode()) % 3 - 1
    wins = max(0, min(4, 2 + (s1 - s2) // 2 + jitter))
    return MatchupStats(
        team1_name=team1.name,
        team2_name=team2.name,
        games=4,
        p1_wins=wins,
        p2_wins=4 - wins,
        ties=0,
        errors=0,
        avg_turns=12.0,
        p1_slot_picks={p.species: 2 for p in team1.pokemon},
    )


def _dummy_team(name: str, species: list[str]) -> Team:
    return Team(
        name=name,
        pokemon=[PokemonSet(species=s, item=f"Item{i}", moves=["Tackle"]) for i, s in enumerate(species)],
    )


def _pick_sets(candidates: list[PokemonSet], species_order: list[str]) -> list[PokemonSet]:
    """First candidate set per requested species (non-Mega preferred), keeping held items unique."""
    chosen: list[PokemonSet] = []
    used_items: set[str] = set()
    ordered = sorted(candidates, key=lambda c: c.is_mega_stone_holder())
    for sp in species_order:
        for c in ordered:
            if c.species == sp and (c.item or "").lower() not in used_items:
                chosen.append(copy.deepcopy(c))
                used_items.add((c.item or "").lower())
                break
    return chosen


class _PoolMixin:
    candidates: list[PokemonSet]
    benchmarks: list[Team]
    species_pools: dict

    @classmethod
    def setUpClass(cls) -> None:  # type: ignore[override]
        if not FULL_DEX.exists():
            raise unittest.SkipTest("data/reg_md_full_dex_pool.json not available")
        cls.candidates, cls.benchmarks = load_meta_pool(FULL_DEX)
        cls.species_pools = load_species_pools(FULL_DEX)


# ----------------------------------------------------------------------
# EmpiricalMetaGenerator
# ----------------------------------------------------------------------
class TestEmpiricalMetaGenerator(_PoolMixin, unittest.TestCase):
    def test_generates_valid_diverse_teams(self) -> None:
        gen = EmpiricalMetaGenerator(self.candidates, benchmark_teams=self.benchmarks, seed=7)
        teams = gen.sample_teams(12, prefix="t")
        self.assertEqual(len(teams), 12)
        for t in teams:
            self.assertEqual(len(t.pokemon), 6)
            self.assertEqual(t.validate_reg_md(), [], f"{t.name}: {t.validate_reg_md()}")
            self.assertLessEqual(len(t.mega_stone_holders()), 1)
        self.assertEqual(len({t.name for t in teams}), 12)
        self.assertGreaterEqual(len({team_signature(t) for t in teams}), 9)
        species_seen = {base_species(p.species) for t in teams for p in t.pokemon}
        self.assertGreaterEqual(len(species_seen), 15)

        single = gen.sample_team(name="solo", allow_wildcard=False)
        self.assertEqual(single.name, "solo")
        self.assertTrue(single.is_valid_reg_md())

    def test_update_weights_shifts_distribution(self) -> None:
        target = self.benchmarks[0]
        target_species = {base_species(p.species) for p in target.pokemon}

        def target_share(gen: EmpiricalMetaGenerator) -> float:
            counts: Counter = Counter()
            for t in gen.sample_teams(40, allow_wildcard=False):
                for p in t.pokemon:
                    counts[base_species(p.species) in target_species] += 1
            return counts[True] / max(1, sum(counts.values()))

        baseline = EmpiricalMetaGenerator(self.candidates, benchmark_teams=(), seed=11)
        boosted = EmpiricalMetaGenerator(self.candidates, benchmark_teams=(), seed=11)
        boosted.update_weights_from_teams([target] * 10, boost=25.0)
        self.assertGreater(target_share(boosted), target_share(baseline))


# ----------------------------------------------------------------------
# NemesisFinder
# ----------------------------------------------------------------------
class TestNemesisFinder(_PoolMixin, unittest.TestCase):
    def _steel_team(self) -> Team:
        mons = _pick_sets(self.candidates, ["Gholdengo", "Archaludon", "Kingambit", "Mawile", "Aggron", "Scizor"])
        if len(mons) < 6:
            self.skipTest("pool lacks the Steel test species")
        return Team(name="all_steel", pokemon=mons)

    def test_detects_unresisted_type_holes(self) -> None:
        finder = NemesisFinder(self.candidates, seed=3)
        holes, lines = finder.analyze_weaknesses(self._steel_team())
        self.assertIn("Ground", holes)
        self.assertIn("Fire", holes)
        self.assertTrue(lines)

    def test_builds_valid_nemesis(self) -> None:
        finder = NemesisFinder(self.candidates, seed=3)
        team = self._steel_team()
        report = finder.build_nemesis(team, name="steel_nemesis")
        self.assertIsInstance(report, WeaknessReport)
        self.assertEqual(report.nemesis_team.name, "steel_nemesis")
        self.assertEqual(len(report.nemesis_team.pokemon), 6)
        self.assertEqual(report.nemesis_team.validate_reg_md(), [])
        self.assertLessEqual(len(report.nemesis_team.mega_stone_holders()), 1)
        self.assertIn("Ground", report.unresisted_attack_types)

        evaluated = finder.evaluate_against_nemesis(
            team, bridge=None, agent_factory=lambda: None,  # type: ignore[arg-type, return-value]
            matchup_evaluator=_mock_matchup_evaluator,
        )
        self.assertIsNotNone(evaluated.nemesis_winrate)
        self.assertGreaterEqual(evaluated.nemesis_winrate, 0.0)
        self.assertLessEqual(evaluated.nemesis_winrate, 1.0)
        json.dumps(evaluated.to_dict())


# ----------------------------------------------------------------------
# RankedLeague
# ----------------------------------------------------------------------
class TestRankedLeague(unittest.TestCase):
    def _league_with(self, n: int, **kw) -> RankedLeague:
        league = RankedLeague(**kw)
        for i in range(n):
            league.add_team(_dummy_team(f"t{i}", [f"Mon{i}x{j}" for j in range(6)]), origin="meta_gen")
        return league

    def test_dedup_by_signature(self) -> None:
        league = RankedLeague()
        a = league.add_team(_dummy_team("a", ["A", "B", "C", "D", "E", "F"]))
        reordered = _dummy_team("renamed", ["A", "B", "C", "D", "E", "F"])
        reordered.pokemon.reverse()
        b = league.add_team(reordered)
        self.assertIs(a, b)
        self.assertEqual(len(league.entries), 1)
        league.add_team(_dummy_team("c", ["A", "B", "C", "D", "E", "G"]))
        self.assertEqual(len(league.entries), 2)

    def test_elo_update(self) -> None:
        league = self._league_with(2)
        ida, idb = list(league.entries)
        ea, eb = league.update_elo(ida, idb, score_a=0.75, n_games=4, wins_a=3, losses_a=1)
        self.assertGreater(ea, 1500.0)
        self.assertLess(eb, 1500.0)
        self.assertAlmostEqual(ea + eb, 3000.0, places=6)
        a, b = league.entries[ida], league.entries[idb]
        self.assertEqual((a.games, a.wins, a.losses), (4, 3, 1))
        self.assertEqual((b.games, b.wins, b.losses), (4, 1, 3))
        self.assertAlmostEqual(a.winrate, 0.75)
        self.assertEqual(LeagueEntry("z", _dummy_team("z", ["Q"])).winrate, 0.5)

    def test_stratified_sampling(self) -> None:
        league = self._league_with(30, seed=5)
        for rank, entry in enumerate(league.entries.values()):
            entry.elo = 2000.0 - 10.0 * rank
        ids_by_elo = [e.team_id for e in league.leaderboard(30)]
        top, mid, bot = set(ids_by_elo[:10]), set(ids_by_elo[10:20]), set(ids_by_elo[20:])
        picks = league.sample_opponents(10)
        self.assertEqual(len(picks), 10)
        self.assertEqual(len({p.team_id for p in picks}), 10)
        ids = {p.team_id for p in picks}
        self.assertEqual(len(ids & top), 5)
        self.assertEqual(len(ids & mid), 3)
        self.assertEqual(len(ids & bot), 2)

        excl = set(ids_by_elo[:5])
        picks2 = league.sample_opponents(8, exclude_ids=excl)
        self.assertFalse(excl & {p.team_id for p in picks2})
        self.assertEqual(len(league.sample_opponents(100)), 30)

    def test_prune_to_capacity_protects_newcomers(self) -> None:
        league = self._league_with(10, max_active_teams=6)
        entries = list(league.entries.values())
        for i, e in enumerate(entries):
            e.elo = 1400.0 + 10 * i
            e.games = 5
        entries[0].games = 0  # lowest Elo but never evaluated -> protected
        evicted = league.prune_to_capacity()
        self.assertEqual(len(evicted), 4)
        self.assertEqual(len(league.entries), 6)
        self.assertEqual(len(league.archived), 4)
        self.assertIn(entries[0].team_id, league.entries)
        self.assertEqual({e.team_id for e in evicted}, {entries[i].team_id for i in (1, 2, 3, 4)})
        # An archived signature may re-enter later as a fresh entry
        again = league.add_team(entries[1].team)
        self.assertNotEqual(again.team_id, entries[1].team_id)

    def test_save_load_roundtrip(self) -> None:
        league = self._league_with(5, max_active_teams=4, k_factor=32.0, seed=9)
        ids = list(league.entries)
        league.update_elo(ids[0], ids[1], 1.0, n_games=2, wins_a=2)
        league.prune_to_capacity()
        league.round_idx = 3
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "league.json"
            league.save(path)
            self.assertFalse(path.with_suffix(".json.tmp").exists())
            loaded = RankedLeague.load(path)
        self.assertEqual(loaded.round_idx, 3)
        self.assertEqual(loaded.k_factor, 32.0)
        self.assertEqual(loaded.max_active_teams, 4)
        self.assertEqual(set(loaded.entries), set(league.entries))
        self.assertEqual(len(loaded.archived), len(league.archived))
        for tid, e in league.entries.items():
            le = loaded.entries[tid]
            self.assertAlmostEqual(le.elo, e.elo, places=2)
            self.assertEqual((le.games, le.wins, le.losses, le.origin), (e.games, e.wins, e.losses, e.origin))
            self.assertEqual(team_signature(le.team), team_signature(e.team))
        # Dedup index survives reload and new ids never collide
        dup = loaded.add_team(next(iter(league.entries.values())).team)
        self.assertIn(dup.team_id, league.entries)
        new = loaded.add_team(_dummy_team("fresh", ["N1", "N2", "N3", "N4", "N5", "N6"]))
        self.assertNotIn(new.team_id, league.entries)


# ----------------------------------------------------------------------
# UniversalTeamOptimizer (end-to-end with a mock evaluator)
# ----------------------------------------------------------------------
class TestUniversalTeamOptimizer(_PoolMixin, unittest.TestCase):
    def _make(self, work_dir: Path) -> UniversalTeamOptimizer:
        return UniversalTeamOptimizer(
            bridge=None,
            candidate_sets=self.candidates,
            initial_teams=self.benchmarks[:6],
            species_pools=self.species_pools,
            agent_factory=lambda: None,  # type: ignore[arg-type, return-value]
            work_dir=work_dir,
            holdout_size=8,
            initial_meta_teams_count=8,
            opponents_per_eval=5,
            games_per_opponent=2,
            population_size=4,
            max_league_size=24,
            num_workers=1,
            seed=21,
            matchup_evaluator=_mock_matchup_evaluator,
        )

    def test_end_to_end_round_holdout_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            opt = self._make(work)
            self.assertTrue((work / "league_pool.json").exists())
            self.assertTrue((work / "holdout_teams.json").exists())
            self.assertEqual(len(opt.holdout_teams), 8)
            self.assertGreaterEqual(len(opt.league.entries), 10)
            origins = Counter(e.origin for e in opt.league.entries.values())
            self.assertEqual(origins["benchmark"], 6)
            self.assertGreater(origins["meta_gen"], 0)

            holdout_sigs = {team_signature(t) for t in opt.holdout_teams}

            def assert_disjoint(o: UniversalTeamOptimizer) -> None:
                league_sigs = {team_signature(e.team) for e in o.league.entries.values()}
                self.assertFalse(holdout_sigs & league_sigs, "hold-out leaked into the league")

            assert_disjoint(opt)

            size_before = len(opt.league.entries)
            summary = opt.run_round(generations=1, nemesis_top_k=2, dynamic_opponents_per_round=3, verbose=False)
            self.assertEqual(summary["round"], 0)
            self.assertEqual(opt.league.round_idx, 1)
            self.assertGreater(summary["league_size"], size_before)
            self.assertLessEqual(summary["league_size"], 24)
            self.assertIsInstance(summary["best_team"], Team)
            self.assertIsInstance(summary["weakness_report"], WeaknessReport)
            self.assertIsNotNone(summary["best_nemesis_winrate"])
            self.assertTrue(summary["leaderboard"])
            elos = [row["elo"] for row in summary["leaderboard"]]
            self.assertEqual(elos, sorted(elos, reverse=True))
            self.assertIsInstance(summary["top_performing_sets"], list)
            origins = Counter(e.origin for e in opt.league.entries.values())
            self.assertGreater(origins["evolved"], 0)
            self.assertGreater(origins["nemesis"], 0)
            rated = [e for e in opt.league.entries.values() if e.origin == "evolved"]
            self.assertTrue(all(e.games > 0 for e in rated))
            self.assertTrue((work / "round_000_summary.json").exists())
            json.loads((work / "round_000_summary.json").read_text(encoding="utf-8"))
            assert_disjoint(opt)

            # Resume: a fresh optimizer on the same work_dir reloads league + hold-out exactly
            opt2 = self._make(work)
            self.assertEqual(opt2.league.round_idx, 1)
            self.assertEqual(set(opt2.league.entries), set(opt.league.entries))
            self.assertEqual([team_signature(t) for t in opt2.holdout_teams],
                             [team_signature(t) for t in opt.holdout_teams])
            summary2 = opt2.run_round(generations=1, nemesis_top_k=1, dynamic_opponents_per_round=2, verbose=False)
            self.assertEqual(summary2["round"], 1)
            self.assertEqual(opt2.league.round_idx, 2)
            assert_disjoint(opt2)

            # Hold-out evaluation
            candidates = [summary["best_team"], summary2["best_team"], self.benchmarks[0]]
            results = opt2.evaluate_holdout(candidates, games_per_holdout=2, nemesis_games=2, verbose=False)
            self.assertEqual(len(results), 3)
            self.assertTrue(all(isinstance(r, HoldoutResult) for r in results))
            scores = [r.generalization_score for r in results]
            self.assertEqual(scores, sorted(scores, reverse=True))
            for r in results:
                self.assertEqual(r.holdout_games, 8 * 4)
                self.assertGreaterEqual(r.holdout_min_winrate, 0.0)
                self.assertLessEqual(r.holdout_min_winrate, r.holdout_winrate + 1e-9)
                expected = (
                    0.55 * r.holdout_winrate
                    + 0.25 * r.nemesis_winrate
                    + 0.20 * min(1.0, max(0.0, (r.league_elo - 1300.0) / 400.0))
                )
                self.assertAlmostEqual(r.generalization_score, expected, places=9)
                json.dumps(r.to_dict())

    def test_ingest_public_replays_uses_meta_gen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            opt = self._make(Path(tmp))
            fake = EmpiricalMetaGenerator(self.candidates, seed=999).sample_teams(3, prefix="replay")
            calls: list[tuple] = []

            def fake_fetch(format_id: str, max_replays: int = 30, **_: object) -> list[Team]:
                calls.append((format_id, max_replays))
                return fake

            opt.meta_gen.fetch_replay_teams = fake_fetch  # type: ignore[method-assign]
            skip = {team_signature(t) for t in opt.holdout_teams}
            skip |= {team_signature(e.team) for e in opt.league.entries.values()}
            expected_new = len({team_signature(t) for t in fake if team_signature(t) not in skip})
            before = len(opt.league.entries)
            added = opt.ingest_public_replays("gen9championsregmd", max_replays=5)
            self.assertEqual(calls, [("gen9championsregmd", 5)])
            self.assertEqual(added, expected_new)
            self.assertEqual(len(opt.league.entries), before + added)
            self.assertEqual(opt.ingest_public_replays("gen9championsregmd", max_replays=5), 0)
            saved = json.loads((Path(tmp) / "league_pool.json").read_text(encoding="utf-8"))
            self.assertEqual(len(saved["entries"]), len(opt.league.entries))


if __name__ == "__main__":
    unittest.main()
