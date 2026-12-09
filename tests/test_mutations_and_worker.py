"""Tests for per-species move/item/nature/SP mutations (species_pools) and load_species_pools."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from poke_md.eval.runner import MatchupStats
from poke_md.eval.teambuilder import EvolutionaryTeamBuilder
from poke_md.mechanics.sp import MAX_SP_PER_STAT, MAX_TOTAL_SP
from poke_md.mechanics.team import PokemonSet, Team, load_species_pools

# Status moves used in the synthetic pools: an Assault Vest holder must never carry any of these.
STATUS_MOVES = {
    "Stealth Rock", "Swords Dance", "Recover", "Protect", "Toxic",
    "Will-O-Wisp", "Calm Mind", "Roost", "Spikes", "Thunder Wave",
}


def _sid(species: str) -> str:
    return re.sub(r"[^a-z0-9]", "", species.lower())


def _mon(species: str, item: str, moves: list[str], nature: str, sp: dict[str, int]) -> PokemonSet:
    return PokemonSet(
        species=species, item=item, ability="", moves=list(moves), nature=nature, sp=dict(sp),
        set_id=f"{_sid(species)}-test", level=50,
    )


# One candidate set per species so every mutated mon can be compared against its source set.
CANDIDATES = [
    _mon("Heatran", "Assault Vest", ["Magma Storm", "Earth Power", "Flash Cannon", "Dragon Pulse"],
         "Modest", {"hp": 32, "spa": 32, "spd": 2}),
    _mon("Garchomp", "Choice Scarf", ["Earthquake", "Dragon Claw", "Stone Edge", "Fire Fang"],
         "Jolly", {"atk": 32, "spe": 32, "hp": 2}),
    _mon("Mawile", "Mawilite", ["Play Rough", "Iron Head", "Sucker Punch", "Swords Dance"],
         "Adamant", {"hp": 32, "atk": 32, "spe": 2}),
    _mon("Rotom-Wash", "Leftovers", ["Hydro Pump", "Volt Switch", "Will-O-Wisp", "Protect"],
         "Bold", {"hp": 32, "def": 32, "spa": 2}),
    _mon("Scizor", "Scizorite", ["Bullet Punch", "U-turn", "Swords Dance", "Roost"],
         "Adamant", {"hp": 32, "atk": 32, "spd": 2}),
    _mon("Primarina", "Sitrus Berry", ["Moonblast", "Hydro Pump", "Calm Mind", "Protect"],
         "Modest", {"hp": 32, "spa": 32, "def": 2}),
    _mon("Dondozo", "Rocky Helmet", ["Wave Crash", "Body Press", "Recover", "Protect"],
         "Impish", {"hp": 32, "def": 32, "atk": 2}),
    _mon("Archaludon", "Life Orb", ["Electro Shot", "Draco Meteor", "Flash Cannon", "Body Press"],
         "Modest", {"hp": 32, "spa": 32, "spe": 2}),
    _mon("Kingambit", "Black Glasses", ["Kowtow Cleave", "Sucker Punch", "Iron Head", "Low Kick"],
         "Adamant", {"hp": 32, "atk": 32, "def": 2}),
    _mon("Hippowdon", "Lum Berry", ["Earthquake", "Stealth Rock", "Slack Off", "Whirlwind"],
         "Impish", {"hp": 32, "def": 32, "spd": 2}),
]

# Overlapping item pools on purpose (Assault Vest / Leftovers / Life Orb shared) to stress the Item Clause.
_SHARED_ITEMS = ["Assault Vest", "Leftovers", "Life Orb", "Sitrus Berry", "Choice Scarf", "Rocky Helmet"]
_NATURES = ["Modest", "Timid", "Adamant", "Jolly", "Bold", "Calm", "Impish", "Careful"]

SPECIES_POOLS: dict[str, dict[str, list[str]]] = {
    "heatran": {
        "viable_moves": ["Magma Storm", "Earth Power", "Flash Cannon", "Dragon Pulse", "Heat Wave",
                         "Stealth Rock", "Protect", "Toxic", "Will-O-Wisp", "Fire Blast", "Taunt", "Solar Beam"],
        "viable_items": _SHARED_ITEMS + ["Shuca Berry"],
        "viable_natures": _NATURES,
    },
    "garchomp": {
        "viable_moves": ["Earthquake", "Dragon Claw", "Stone Edge", "Fire Fang", "Swords Dance",
                         "Stealth Rock", "Scale Shot", "Poison Jab", "Protect", "Outrage", "Iron Head"],
        "viable_items": _SHARED_ITEMS + ["Garchompite", "Yache Berry"],
        "viable_natures": _NATURES,
    },
    "mawile": {
        "viable_moves": ["Play Rough", "Iron Head", "Sucker Punch", "Swords Dance", "Fire Fang",
                         "Protect", "Knock Off", "Thunder Punch", "Ice Punch", "Stealth Rock"],
        "viable_items": _SHARED_ITEMS + ["Mawilite"],
        "viable_natures": _NATURES,
    },
    "rotomwash": {
        "viable_moves": ["Hydro Pump", "Volt Switch", "Will-O-Wisp", "Protect", "Thunderbolt",
                         "Thunder Wave", "Trick", "Discharge", "Pain Split", "Dark Pulse"],
        "viable_items": _SHARED_ITEMS + ["Choice Specs"],
        "viable_natures": _NATURES,
    },
    "scizor": {
        "viable_moves": ["Bullet Punch", "U-turn", "Swords Dance", "Roost", "Close Combat",
                         "Knock Off", "Protect", "Dual Wingbeat", "Iron Head", "Pounce"],
        "viable_items": _SHARED_ITEMS + ["Scizorite", "Occa Berry"],
        "viable_natures": _NATURES,
    },
    "primarina": {
        "viable_moves": ["Moonblast", "Hydro Pump", "Calm Mind", "Protect", "Psychic",
                         "Ice Beam", "Energy Ball", "Sparkling Aria", "Haze", "Toxic"],
        "viable_items": _SHARED_ITEMS + ["Choice Specs"],
        "viable_natures": _NATURES,
    },
    "dondozo": {
        "viable_moves": ["Wave Crash", "Body Press", "Recover", "Protect", "Earthquake",
                         "Order Up", "Yawn", "Curse", "Avalanche", "Heavy Slam"],
        "viable_items": _SHARED_ITEMS + ["Covert Cloak"],
        "viable_natures": _NATURES,
    },
    "archaludon": {
        "viable_moves": ["Electro Shot", "Draco Meteor", "Flash Cannon", "Body Press", "Thunderbolt",
                         "Dragon Pulse", "Protect", "Stealth Rock", "Iron Defense", "Snarl"],
        "viable_items": _SHARED_ITEMS + ["Power Herb"],
        "viable_natures": _NATURES,
    },
    "kingambit": {
        "viable_moves": ["Kowtow Cleave", "Sucker Punch", "Iron Head", "Low Kick", "Swords Dance",
                         "Protect", "Stealth Rock", "Brick Break", "Zen Headbutt", "Night Slash"],
        "viable_items": _SHARED_ITEMS + ["Black Glasses", "Chople Berry"],
        "viable_natures": _NATURES,
    },
    "hippowdon": {
        "viable_moves": ["Earthquake", "Stealth Rock", "Slack Off", "Whirlwind", "Yawn",
                         "Toxic", "Stone Edge", "Ice Fang", "Protect", "High Horsepower"],
        "viable_items": _SHARED_ITEMS + ["Lum Berry", "Smooth Rock"],
        "viable_natures": _NATURES,
    },
}

BY_SPECIES = {_sid(c.species): c for c in CANDIDATES}


def _benchmark() -> Team:
    import copy
    return Team(name="Bench", pokemon=[copy.deepcopy(c) for c in CANDIDATES[:6]], archetype="test")


def _mock_evaluator(team1: Team, team2: Team, seed: int) -> MatchupStats:
    return MatchupStats(team1_name=team1.name, team2_name=team2.name, games=2,
                        p1_wins=1, p2_wins=1, ties=0, errors=0, avg_turns=10.0)


class TestLoadSpeciesPools(unittest.TestCase):
    def test_with_species_pools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pool.json"
            path.write_text(json.dumps({"candidate_sets": [], "species_pools": SPECIES_POOLS}), encoding="utf-8")
            pools = load_species_pools(path)
            self.assertEqual(pools, SPECIES_POOLS)
            self.assertIn("Mawilite", pools["mawile"]["viable_items"])
            # str path also accepted
            self.assertEqual(load_species_pools(str(path)), SPECIES_POOLS)

    def test_without_species_pools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pool.json"
            path.write_text(json.dumps({"candidate_sets": [], "benchmark_teams": []}), encoding="utf-8")
            self.assertEqual(load_species_pools(path), {})

    def test_reexported_from_mechanics(self) -> None:
        from poke_md import mechanics
        self.assertIs(mechanics.load_species_pools, load_species_pools)


class TestFineTuningMutations(unittest.TestCase):
    TRIALS = 300

    def _builder(self, seed: int = 7, **flags) -> EvolutionaryTeamBuilder:
        return EvolutionaryTeamBuilder(
            bridge=None,
            candidate_sets=CANDIDATES,
            benchmark_teams=[_benchmark()],
            population_size=6,
            games_per_benchmark=2,
            seed=seed,
            matchup_evaluator=_mock_evaluator,
            species_pools=SPECIES_POOLS,
            **flags,
        )

    def _assert_team_constraints(self, team: Team) -> None:
        errors = team.validate_reg_md()
        self.assertEqual(errors, [], f"validate_reg_md failed: {errors}\n{team.to_showdown_paste()}")
        items = [(p.item or "").strip().lower() for p in team.pokemon]
        self.assertEqual(len(items), 6)
        self.assertEqual(len(set(items)), 6, f"Item Clause violated: {items}")
        megas = [p for p in team.pokemon if p.is_mega_stone_holder()]
        self.assertLessEqual(len(megas), 1, f"Mega cap violated: {[p.item for p in megas]}")
        for p in team.pokemon:
            if (p.item or "").strip().lower() == "assault vest":
                bad = [m for m in p.moves if m in STATUS_MOVES]
                self.assertEqual(bad, [], f"Assault Vest {p.species} has status moves {bad}")
            self.assertLessEqual(sum(p.sp.values()), MAX_TOTAL_SP)
            for v in p.sp.values():
                self.assertTrue(0 <= v <= MAX_SP_PER_STAT)

    def _run_mutations(self, builder: EvolutionaryTeamBuilder) -> dict[str, int]:
        changed = {"moves": 0, "item": 0, "nature": 0, "sp": 0}
        team = builder.sample_random_team("seed")
        self._assert_team_constraints(team)
        for i in range(self.TRIALS):
            team = builder.mutate(team, name=f"m{i}")
            self._assert_team_constraints(team)
            for p in team.pokemon:
                src = BY_SPECIES[_sid(p.species)]
                pool = SPECIES_POOLS[_sid(p.species)]
                if sorted(p.moves) != sorted(src.moves):
                    changed["moves"] += 1
                    for m in p.moves:
                        self.assertIn(m, set(src.moves) | set(pool["viable_moves"]))
                if p.item != src.item:
                    changed["item"] += 1
                    self.assertIn(p.item, pool["viable_items"])
                if p.nature != src.nature:
                    changed["nature"] += 1
                    self.assertIn(p.nature, pool["viable_natures"])
                if {k: v for k, v in p.sp.items() if v} != {k: v for k, v in src.sp.items() if v}:
                    changed["sp"] += 1
        return changed

    def test_all_mutations_occur_and_respect_constraints(self) -> None:
        changed = self._run_mutations(self._builder(
            mutate_moves=True, mutate_item=True, mutate_nature=True, mutate_sp=True))
        for key, count in changed.items():
            self.assertGreater(count, 0, f"{key} never mutated across {self.TRIALS} trials: {changed}")

    def test_constraints_hold_across_seeds(self) -> None:
        for seed in (1, 2, 3):
            self._run_mutations(self._builder(seed=seed))

    def test_flags_off_keeps_sets_intact(self) -> None:
        changed = self._run_mutations(self._builder(
            mutate_moves=False, mutate_item=False, mutate_nature=False, mutate_sp=False))
        self.assertEqual(changed, {"moves": 0, "item": 0, "nature": 0, "sp": 0})

    def test_no_species_pools_is_backward_compatible(self) -> None:
        builder = EvolutionaryTeamBuilder(
            bridge=None, candidate_sets=CANDIDATES, benchmark_teams=[_benchmark()],
            population_size=6, seed=11, matchup_evaluator=_mock_evaluator,
        )
        team = builder.sample_random_team("t")
        for i in range(50):
            team = builder.mutate(team, name=f"m{i}")
            self._assert_team_constraints(team)
            for p in team.pokemon:
                src = BY_SPECIES[_sid(p.species)]
                self.assertEqual(p.item, src.item)
                self.assertEqual(p.nature, src.nature)
                self.assertEqual(sorted(p.moves), sorted(src.moves))


if __name__ == "__main__":
    unittest.main()
