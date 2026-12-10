"""Unit tests for the Stage-2 Champions SP Tuner (poke_md.league.sp_tuner)."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

from poke_md.eval.runner import MatchupStats
from poke_md.league import (
    SPOptimizer,
    SPTuningResult,
    build_gauntlet,
    generate_sp_candidates,
    min_sp_to_outspeed,
)
from poke_md.mechanics.sp import STATS, calc_lv50_stat, validate_sp_spread
from poke_md.mechanics.team import PokemonSet, Team


def _bs(hp: int, atk: int, df: int, spa: int, spd: int, spe: int) -> dict[str, int]:
    return dict(zip(STATS, (hp, atk, df, spa, spd, spe)))


def charizard_x() -> PokemonSet:
    return PokemonSet(
        species="Charizard",
        item="Charizardite X",
        ability="Blaze",
        moves=["Dragon Dance", "Flare Blitz", "Dragon Claw", "Earthquake"],
        nature="Jolly",
        sp={"hp": 2, "atk": 32, "spe": 32},
        base_stats=_bs(78, 130, 111, 130, 85, 100),
    )


def garchomp() -> PokemonSet:
    return PokemonSet(
        species="Garchomp",
        item="Life Orb",
        ability="Rough Skin",
        moves=["Swords Dance", "Earthquake", "Dragon Claw", "Stone Edge"],
        nature="Jolly",
        sp={"hp": 2, "atk": 32, "spe": 32},
        base_stats=_bs(108, 130, 95, 80, 85, 102),
    )


def kingambit_brave() -> PokemonSet:
    return PokemonSet(
        species="Kingambit",
        item="Black Glasses",
        ability="Supreme Overlord",
        moves=["Kowtow Cleave", "Sucker Punch", "Iron Head", "Swords Dance"],
        nature="Brave",
        sp={"hp": 32, "atk": 32, "def": 2},
        base_stats=_bs(100, 135, 120, 60, 85, 50),
    )


def torkoal_tr() -> PokemonSet:
    return PokemonSet(
        species="Torkoal",
        item="Charcoal",
        ability="Drought",
        moves=["Eruption", "Heat Wave", "Trick Room", "Protect"],
        nature="Quiet",
        sp={"hp": 32, "spa": 32, "spd": 2},
        base_stats=_bs(70, 85, 140, 85, 70, 20),
    )


def dondozo() -> PokemonSet:
    return PokemonSet(
        species="Dondozo",
        item="Leftovers",
        ability="Unaware",
        moves=["Wave Crash", "Rest", "Sleep Talk", "Curse"],
        nature="Impish",
        sp={"hp": 32, "def": 32, "spd": 2},
        base_stats=_bs(150, 100, 115, 65, 65, 35),
    )


def rotom_wash() -> PokemonSet:
    return PokemonSet(
        species="Rotom-Wash",
        item="Leftovers",
        ability="Levitate",
        moves=["Hydro Pump", "Volt Switch", "Will-O-Wisp", "Protect"],
        nature="Bold",
        sp={"hp": 32, "def": 32, "spd": 2},
        base_stats=_bs(50, 65, 107, 105, 107, 86),
    )


def goodra_av() -> PokemonSet:
    return PokemonSet(
        species="Goodra-Hisui",
        item="Assault Vest",
        ability="Sap Sipper",
        moves=["Heavy Slam", "Draco Meteor", "Fire Blast", "Earthquake"],
        nature="Adamant",
        sp={"hp": 32, "atk": 32, "def": 2},
        base_stats=_bs(80, 100, 100, 110, 150, 60),
    )


def _labels(cands: list[tuple[dict[str, int], str]]) -> list[str]:
    return [label for _, label in cands]


class MinSpToOutspeedTest(unittest.TestCase):
    def test_exact_lv50_raw_speed(self) -> None:
        # Jolly base 102 (Garchomp): 0 SP -> 134, 31 SP -> 168, 32 SP -> 169
        self.assertEqual(calc_lv50_stat("spe", 102, 0, "Jolly"), 134)
        self.assertEqual(calc_lv50_stat("spe", 102, 31, "Jolly"), 168)
        self.assertEqual(calc_lv50_stat("spe", 102, 32, "Jolly"), 169)
        self.assertEqual(min_sp_to_outspeed(102, "Jolly", 133), 0)
        self.assertEqual(min_sp_to_outspeed(102, "Jolly", 168), 32)

    def test_result_is_minimal_and_strict(self) -> None:
        for target in (120, 137, 145, 152, 160):
            req = min_sp_to_outspeed(102, "Jolly", target)
            self.assertIsNotNone(req)
            self.assertGreater(calc_lv50_stat("spe", 102, req, "Jolly"), target)
            if req > 0:
                self.assertLessEqual(calc_lv50_stat("spe", 102, req - 1, "Jolly"), target)

    def test_plus_one_boost(self) -> None:
        # +1 Speed: int(134 * 1.5) = 201 at 0 SP; 1 SP -> 135 -> int(202.5) = 202
        self.assertEqual(min_sp_to_outspeed(102, "Jolly", 200, boost_multiplier=1.5), 0)
        self.assertEqual(min_sp_to_outspeed(102, "Jolly", 201, boost_multiplier=1.5), 1)
        req = min_sp_to_outspeed(100, "Jolly", 240, boost_multiplier=1.5)
        self.assertIsNotNone(req)
        self.assertGreater(int(calc_lv50_stat("spe", 100, req, "Jolly") * 1.5), 240)
        self.assertLessEqual(int(calc_lv50_stat("spe", 100, req - 1, "Jolly") * 1.5), 240)

    def test_unreachable_returns_none(self) -> None:
        self.assertIsNone(min_sp_to_outspeed(102, "Jolly", 169))  # tie is not an outspeed
        self.assertIsNone(min_sp_to_outspeed(35, "Impish", 150))
        self.assertIsNone(min_sp_to_outspeed(100, "Jolly", 250, boost_multiplier=1.5))  # +1 max = 250


class GenerateSpCandidatesTest(unittest.TestCase):
    def _assert_all_legal(self, cands: list[tuple[dict[str, int], str]]) -> None:
        self.assertTrue(cands)
        for sp, label in cands:
            self.assertEqual(validate_sp_spread(sp), [], f"{label}: {sp}")
        keys = [tuple(sp.get(s, 0) for s in STATS) for sp, _ in cands]
        self.assertEqual(len(keys), len(set(keys)), "candidates must be unique")

    def test_fast_dragon_dance_and_swords_dance_sweepers(self) -> None:
        for mon in (charizard_x(), garchomp()):
            with self.subTest(species=mon.species):
                cands = generate_sp_candidates(mon, max_candidates=7)
                self._assert_all_legal(cands)
                self.assertLessEqual(len(cands), 7)
                self.assertEqual(cands[0], (mon.sp, "baseline"))
                labels = _labels(cands)
                self.assertTrue(
                    any(lbl.startswith("speed_creep") or "+1_outspeed" in lbl for lbl in labels),
                    labels,
                )
                # Speed-creep spreads keep max Attack and spend the rest on bulk
                for sp, lbl in cands:
                    if lbl.startswith("speed_creep"):
                        self.assertEqual(sp["atk"], 32)
                        self.assertLess(sp["spe"], 32)
                        self.assertEqual(sum(sp.values()), 66)

    def test_meta_speed_targets_drive_speed_creep(self) -> None:
        mon = garchomp()
        # Garchomp needs exactly min_sp_to_outspeed(...) to beat the 145 / 152 tiers
        targets = [(145, "TierA"), (152, "TierB")]
        cands = generate_sp_candidates(mon, meta_speed_targets=targets, max_candidates=10)
        creeps = {lbl: sp for sp, lbl in cands if lbl.startswith("speed_creep")}
        self.assertTrue(creeps)
        for lbl, sp in creeps.items():
            target = 145 if "TierA" in lbl else 152
            self.assertEqual(sp["spe"], min_sp_to_outspeed(102, "Jolly", target))

    def test_trick_room_and_brave_never_invest_speed(self) -> None:
        for mon in (kingambit_brave(), torkoal_tr()):
            with self.subTest(species=mon.species):
                cands = generate_sp_candidates(mon, max_candidates=12)
                self._assert_all_legal(cands)
                self.assertEqual(cands[0][1], "baseline")
                for sp, lbl in cands:
                    self.assertEqual(sp.get("spe", 0), 0, f"{lbl}: {sp}")

    def test_high_hp_wall_gets_mixed_bulk(self) -> None:
        cands = generate_sp_candidates(dondozo(), max_candidates=7)
        self._assert_all_legal(cands)
        labels = _labels(cands)
        self.assertEqual(labels[0], "baseline")
        self.assertIn("high_hp_mixed_bulk", labels)
        sp = {lbl: s for s, lbl in cands}["high_hp_mixed_bulk"]
        self.assertGreater(sp["def"], 0)
        self.assertGreater(sp["spd"], 0)
        self.assertLess(sp["hp"], 32)

    def test_bold_rotom_wash_is_wall_with_mixed_bulk(self) -> None:
        cands = generate_sp_candidates(rotom_wash(), max_candidates=7)
        self._assert_all_legal(cands)
        labels = _labels(cands)
        self.assertIn("mixed_bulk_def", labels)
        self.assertFalse(any(lbl.startswith("speed_creep") for lbl in labels), labels)
        sp = {lbl: s for s, lbl in cands}["mixed_bulk_def"]
        self.assertGreater(sp["def"], 0)
        self.assertGreater(sp["spd"], 0)

    def test_assault_vest_attacker_spreads(self) -> None:
        cands = generate_sp_candidates(goodra_av(), max_candidates=7)
        self._assert_all_legal(cands)
        labels = _labels(cands)
        self.assertTrue({"av_phys_bulk", "av_hp_def"} & set(labels), labels)
        for sp, lbl in cands:
            if lbl.startswith("av_"):
                self.assertGreater(sp["def"], 0)
                self.assertEqual(sp.get("spd", 0), 0)

    def test_max_candidates_cap(self) -> None:
        cands = generate_sp_candidates(garchomp(), max_candidates=3)
        self.assertEqual(len(cands), 3)
        self.assertEqual(cands[0][1], "baseline")


def _team(name: str, *mons: PokemonSet) -> Team:
    return Team(name=name, pokemon=list(mons))


def _stats(team: Team, opp: Team, wins: int, games: int = 2) -> MatchupStats:
    return MatchupStats(
        team1_name=team.name,
        team2_name=opp.name,
        games=games,
        p1_wins=wins,
        p2_wins=games - wins,
        ties=0,
        errors=0,
        avg_turns=20.0,
    )


class SPOptimizerTuneTeamTest(unittest.TestCase):
    """Mock evaluator rewards (or penalizes) investing >= 10 HP SP in slot 1."""

    def setUp(self) -> None:
        self.team = _team("Target", garchomp(), dondozo())
        self.gauntlet = [_team(f"Gauntlet{i}", rotom_wash(), kingambit_brave()) for i in range(3)]
        self.holdout = [_team(f"Holdout{i}", torkoal_tr(), goodra_av()) for i in range(2)]
        self.seeds: dict[str, set[int]] = {}

    def _make_evaluator(self, holdout_rewards_bulk: bool):
        def evaluator(team: Team, opp: Team, seed: int) -> MatchupStats:
            self.seeds.setdefault(opp.name, set()).add(seed)
            bulky = int(team.pokemon[0].sp.get("hp", 0)) >= 10
            if opp.name.startswith("Holdout"):
                good = bulky if holdout_rewards_bulk else not bulky
            else:
                good = bulky
            return _stats(team, opp, 2 if good else 0)

        return evaluator

    def _optimizer(self, holdout_rewards_bulk: bool) -> SPOptimizer:
        return SPOptimizer(
            bridge=None,
            agent_factory=lambda: None,  # never invoked with a mock evaluator
            games_per_opponent=2,
            max_candidates_per_slot=7,
            seed=7,
            matchup_evaluator=self._make_evaluator(holdout_rewards_bulk),
        )

    def test_adopts_improvement_confirmed_on_holdout(self) -> None:
        res = self._optimizer(holdout_rewards_bulk=True).tune_team(
            self.team,
            gauntlet_opponents=self.gauntlet,
            holdout_opponents=self.holdout,
            holdout_before_winrate=0.0,
            verbose=False,
        )
        self.assertIsInstance(res, SPTuningResult)
        self.assertTrue(res.adopted)
        self.assertGreaterEqual(res.num_slots_changed, 1)
        self.assertAlmostEqual(res.gauntlet_before, 0.0)
        self.assertAlmostEqual(res.gauntlet_after, 1.0)
        self.assertEqual(res.gauntlet_games, 6)
        self.assertAlmostEqual(res.holdout_before, 0.0)
        self.assertAlmostEqual(res.holdout_after, 1.0)
        self.assertEqual(res.holdout_games, 4)

        tuned = res.final_team.pokemon[0]
        self.assertGreaterEqual(tuned.sp.get("hp", 0), 10)
        self.assertEqual(validate_sp_spread(tuned.sp), [])
        # Original input team is never mutated
        self.assertEqual(self.team.pokemon[0].sp, {"hp": 2, "atk": 32, "spe": 32})
        self.assertEqual(res.original_team.pokemon[0].sp, {"hp": 2, "atk": 32, "spe": 32})

        diff = res.slot_diffs[0]
        self.assertTrue(diff.changed)
        self.assertNotEqual(diff.reason, "kept_baseline")
        self.assertGreater(diff.new_stats["hp"], diff.old_stats["hp"])
        self.assertEqual(set(diff.old_stats), set(STATS))
        self.assertFalse(res.slot_diffs[1].changed)
        self.assertEqual(res.slot_diffs[1].reason, "kept_baseline")

        # CRN: every opponent is always evaluated with the same fixed seed per phase
        for name in ("Gauntlet0", "Gauntlet1", "Gauntlet2", "Holdout0", "Holdout1"):
            self.assertEqual(len(self.seeds[name]), 1, name)

        d = res.to_dict()
        json.dumps(d)  # must be JSON-serializable
        self.assertTrue(d["adopted"])
        self.assertEqual(d["num_slots_changed"], res.num_slots_changed)
        self.assertEqual(len(d["slot_diffs"]), 2)
        self.assertIn("Garchomp", d["final_paste"])
        lines = res.summary_lines()
        self.assertIn("ADOPTED", lines[0])
        self.assertTrue(any("Hold-out" in ln for ln in lines))
        self.assertTrue(any(ln.lstrip().startswith("* [1] Garchomp") for ln in lines))

    def test_rejects_overfit_spread_failing_holdout(self) -> None:
        res = self._optimizer(holdout_rewards_bulk=False).tune_team(
            self.team,
            gauntlet_opponents=self.gauntlet,
            holdout_opponents=self.holdout,
            holdout_before_winrate=0.9,
            verbose=False,
        )
        # The gauntlet found a "better" spread ...
        self.assertGreaterEqual(res.num_slots_changed, 1)
        self.assertGreater(res.gauntlet_after, res.gauntlet_before)
        # ... but the unseen hold-out disagrees, so it is rejected
        self.assertFalse(res.adopted)
        self.assertAlmostEqual(res.holdout_before, 1.0)  # re-measured under CRN seeds
        self.assertAlmostEqual(res.holdout_after, 0.0)
        for final_mon, orig_mon in zip(res.final_team.pokemon, self.team.pokemon):
            self.assertEqual(final_mon.sp, orig_mon.sp)
        self.assertIs(res.final_team, res.original_team)
        self.assertIn("KEPT BASELINE", res.summary_lines()[0])
        self.assertFalse(res.to_dict()["adopted"])

    def test_no_holdout_falls_back_to_gauntlet_gate(self) -> None:
        res = self._optimizer(holdout_rewards_bulk=True).tune_team(
            self.team, gauntlet_opponents=self.gauntlet, verbose=False
        )
        self.assertTrue(res.adopted)
        self.assertIsNone(res.holdout_after)
        self.assertEqual(res.holdout_games, 0)


class BuildGauntletTest(unittest.TestCase):
    def test_includes_nemesis_and_excludes_target(self) -> None:
        target = _team("Target", garchomp())
        nemesis = _team("Nemesis", rotom_wash())
        others = [_team(f"League{i}", dondozo()) for i in range(10)]
        ranked = [target] + others[:3] + [nemesis] + others[3:]
        calls: list[int] = []

        def leaderboard(top_k: int = 20):
            calls.append(top_k)
            return [SimpleNamespace(team=t) for t in ranked[:top_k]]

        league = SimpleNamespace(leaderboard=leaderboard)
        gauntlet = build_gauntlet(league, target, nemesis_team=nemesis, size=5)

        names = [t.name for t in gauntlet]
        self.assertEqual(len(gauntlet), 5)
        self.assertEqual(names[0], "Nemesis")
        self.assertNotIn("Target", names)
        self.assertEqual(names.count("Nemesis"), 1)
        self.assertEqual(names[1:], ["League0", "League1", "League2", "League3"])
        self.assertGreaterEqual(calls[0], 5)

    def test_without_nemesis(self) -> None:
        target = _team("Target", garchomp())
        ranked = [_team(f"League{i}", dondozo()) for i in range(3)] + [target]
        league = SimpleNamespace(leaderboard=lambda top_k=20: [SimpleNamespace(team=t) for t in ranked])
        gauntlet = build_gauntlet(league, target, size=12)
        self.assertEqual([t.name for t in gauntlet], ["League0", "League1", "League2"])


if __name__ == "__main__":
    unittest.main()
