"""Tests for teambuilder quality upgrades: freerider penalty, redundant-move filter, Mega-stone protection."""

from __future__ import annotations

import copy
import re
import unittest

from poke_md.eval.runner import MatchupStats
from poke_md.eval.teambuilder import EvolutionaryTeamBuilder
from poke_md.mechanics.team import PokemonSet, Team


def _sid(species: str) -> str:
    return re.sub(r"[^a-z0-9]", "", species.lower())


def _mon(
    species: str,
    item: str,
    moves: list[str],
    nature: str = "Adamant",
    base_stats: dict[str, int] | None = None,
) -> PokemonSet:
    return PokemonSet(
        species=species, item=item, ability="", moves=list(moves), nature=nature,
        sp={"hp": 32, "atk": 32, "spe": 2}, set_id=f"{_sid(species)}-q", level=50,
        base_stats=dict(base_stats or {}),
    )


GARCHOMP_STATS = {"hp": 108, "atk": 130, "def": 95, "spa": 80, "spd": 85, "spe": 102}  # BST 600
MAWILE_STATS = {"hp": 50, "atk": 85, "def": 85, "spa": 55, "spd": 55, "spe": 50}  # BST 380

TEAM_MONS = [
    _mon("Garchomp", "Choice Scarf", ["Earthquake", "Outrage", "Stone Edge", "Swords Dance"],
         "Jolly", GARCHOMP_STATS),
    _mon("Mawile", "Mawilite", ["Play Rough", "Iron Head", "Sucker Punch", "Swords Dance"],
         "Adamant", MAWILE_STATS),
    _mon("Rotom-Wash", "Leftovers", ["Hydro Pump", "Thunderbolt", "Will-O-Wisp", "Protect"], "Bold"),
    _mon("Azumarill", "Sitrus Berry", ["Liquidation", "Play Rough", "Knock Off", "Belly Drum"], "Adamant"),
    _mon("Kingambit", "Black Glasses", ["Kowtow Cleave", "Sucker Punch", "Iron Head", "Low Kick"], "Adamant"),
    _mon("Hippowdon", "Lum Berry", ["Earthquake", "Stealth Rock", "Slack Off", "Whirlwind"], "Impish"),
]
SPECIES = [m.species for m in TEAM_MONS]


def _team(name: str) -> Team:
    return Team(name=name, pokemon=[copy.deepcopy(m) for m in TEAM_MONS], archetype="test")


def _builder(evaluator=None, species_pools=None, seed: int = 5) -> EvolutionaryTeamBuilder:
    def _default_eval(team1: Team, team2: Team, seed: int) -> MatchupStats:
        return MatchupStats(team1_name=team1.name, team2_name=team2.name, games=4,
                            p1_wins=2, p2_wins=2, ties=0, errors=0, avg_turns=10.0)

    return EvolutionaryTeamBuilder(
        bridge=None,
        candidate_sets=[copy.deepcopy(m) for m in TEAM_MONS],
        benchmark_teams=[_team("BenchA"), _team("BenchB")],
        population_size=4,
        games_per_benchmark=4,
        seed=seed,
        matchup_evaluator=evaluator or _default_eval,
        species_pools=species_pools or {},
    )


class TestFreeriderPenalty(unittest.TestCase):
    """Teams whose 6 members all contribute (get picked) should outscore teams with dead slots."""

    @staticmethod
    def _evaluator_with_picks(picks: dict[str, int]):
        def _eval(team1: Team, team2: Team, seed: int) -> MatchupStats:
            # 4 games x 3 brought = 12 picks per matchup; winrate is fixed at exactly 50%.
            return MatchupStats(team1_name=team1.name, team2_name=team2.name, games=4,
                                p1_wins=2, p2_wins=2, ties=0, errors=0, avg_turns=10.0,
                                p1_slot_picks=dict(picks))
        return _eval

    def test_full_contribution_beats_freeriders(self) -> None:
        all_picked = {sp: 2 for sp in SPECIES}  # every slot brought at least once (12 picks)
        two_unused = {sp: 3 for sp in SPECIES[:4]}  # 12 picks spread over 4 mons
        two_unused.update({sp: 0 for sp in SPECIES[4:]})  # 2 species never brought

        full = _builder(self._evaluator_with_picks(all_picked)).evaluate_team(_team("Full"), 0, 0)
        lazy = _builder(self._evaluator_with_picks(two_unused)).evaluate_team(_team("Lazy"), 0, 0)

        self.assertAlmostEqual(full.winrate, 0.5)
        self.assertAlmostEqual(lazy.winrate, 0.5)
        self.assertGreater(full.fitness, lazy.fitness,
                           f"full-6 fitness {full.fitness} should beat freerider fitness {lazy.fitness}")

    def test_no_pick_data_keeps_baseline_fitness(self) -> None:
        # Backward compatibility: no p1_slot_picks -> no penalty / bonus applied.
        res = _builder().evaluate_team(_team("Plain"), 0, 0)
        self.assertAlmostEqual(res.fitness, 0.5)


class TestRedundantMoveFilter(unittest.TestCase):
    TRIALS = 30

    def _mutated_movesets(self, species: str, moves: list[str], pool_moves: list[str]) -> list[list[str]]:
        """Run _mutate_move_slot many times from a fresh set and return each mutated moveset."""
        pools = {_sid(species): {"viable_moves": pool_moves, "viable_items": [], "viable_natures": []}}
        builder = _builder(species_pools=pools, seed=13)
        results: list[list[str]] = []
        for _ in range(self.TRIALS):
            pset = _mon(species, "Leftovers", moves)
            if builder._mutate_move_slot(pset):
                results.append(list(pset.moves))
        return results

    def _chosen_moves(self, species: str, moves: list[str], pool_moves: list[str]) -> set[str]:
        added: set[str] = set()
        for result in self._mutated_movesets(species, moves, pool_moves):
            added |= set(result) - set(moves)
        return added

    def test_same_type_same_category_move_is_rejected(self) -> None:
        movesets = self._mutated_movesets(
            "Garchomp",
            ["Earthquake", "Outrage", "Stone Edge", "Swords Dance"],
            ["Stomping Tantrum", "Earthquake", "Iron Head"],
        )
        self.assertTrue(movesets)
        for result in movesets:
            # Stomping Tantrum may only replace Earthquake itself; it must never sit next to Earthquake.
            self.assertFalse({"Earthquake", "Stomping Tantrum"} <= set(result),
                             f"redundant Ground physical move added alongside Earthquake: {result}")
        added = {m for r in movesets for m in r} - {"Earthquake", "Outrage", "Stone Edge", "Swords Dance"}
        self.assertIn("Iron Head", added, "non-redundant coverage move should be selectable")

    def test_pivot_move_allowed_alongside_same_type_attack(self) -> None:
        added = self._chosen_moves(
            "Rotom-Wash",
            ["Hydro Pump", "Thunderbolt", "Will-O-Wisp", "Protect"],
            ["Volt Switch"],
        )
        self.assertIn("Volt Switch", added, "pivot move should be allowed alongside Thunderbolt")

    def test_priority_move_allowed_alongside_same_type_attack(self) -> None:
        added = self._chosen_moves(
            "Azumarill",
            ["Liquidation", "Play Rough", "Knock Off", "Belly Drum"],
            ["Aqua Jet"],
        )
        self.assertIn("Aqua Jet", added, "priority move should be allowed alongside Liquidation")


class TestMegaStoneProtection(unittest.TestCase):
    def test_low_bst_mega_reliant_keeps_stone(self) -> None:
        pools = {"mawile": {"viable_moves": [], "viable_natures": [],
                            "viable_items": ["Mawilite", "Sitrus Berry", "Life Orb"]}}
        builder = _builder(species_pools=pools, seed=3)
        for _ in range(30):
            mawile = _mon("Mawile", "Mawilite", ["Play Rough", "Iron Head", "Sucker Punch", "Swords Dance"],
                          base_stats=MAWILE_STATS)
            self.assertEqual(sum(mawile.base_stats.values()), 380)
            self.assertFalse(builder._mutate_item_slot(mawile, [mawile]))
            self.assertEqual(mawile.item, "Mawilite")

    def test_high_bst_mega_holder_can_still_mutate(self) -> None:
        pools = {"garchomp": {"viable_moves": [], "viable_natures": [],
                              "viable_items": ["Garchompite", "Sitrus Berry", "Life Orb"]}}
        builder = _builder(species_pools=pools, seed=3)
        garchomp = _mon("Garchomp", "Garchompite", ["Earthquake", "Outrage", "Stone Edge", "Swords Dance"],
                        base_stats=GARCHOMP_STATS)
        self.assertEqual(sum(garchomp.base_stats.values()), 600)
        self.assertTrue(builder._mutate_item_slot(garchomp, [garchomp]))
        self.assertIn(garchomp.item, {"Sitrus Berry", "Life Orb"})


if __name__ == "__main__":
    unittest.main()
