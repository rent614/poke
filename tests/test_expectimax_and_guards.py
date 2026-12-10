"""Tests for the 1-ply Expectimax agent, Choice-item status-move guard, and Mega type-overwrite fix."""

from __future__ import annotations

import json
import re
import unittest

from poke_md.agents.belief import OpponentBeliefTracker
from poke_md.agents.expectimax import ExpectimaxAgent
from poke_md.eval.runner import MatchupStats
from poke_md.eval.teambuilder import EvolutionaryTeamBuilder
from poke_md.mechanics.team import PokemonSet, Team
from poke_md.showdown.protocol import BattleState, extract_legal_actions, parse_request

FORMAT_ID = "gen9championsbssregmd"
CHOICE_ITEMS = {"Choice Band", "Choice Specs", "Choice Scarf"}


def _sid(species: str) -> str:
    return re.sub(r"[^a-z0-9]", "", species.lower())


def _mon(species: str, item: str, moves: list[str], nature: str = "Adamant") -> PokemonSet:
    return PokemonSet(
        species=species, item=item, ability="", moves=list(moves), nature=nature,
        sp={"hp": 32, "atk": 32, "spe": 2}, set_id=f"{_sid(species)}-eg", level=50,
    )


# --------------------------------------------------------------------------------------
# Mega base-species type overwrite
# --------------------------------------------------------------------------------------
class TestMegaTypeOverwriteFix(unittest.TestCase):
    def test_mega_stone_holder_does_not_overwrite_base_types(self) -> None:
        meta_sets = [
            PokemonSet(species="Garchomp", item="Garchompite Z", types=["Dragon"]),
        ]
        tracker = OpponentBeliefTracker(meta_sets=meta_sets)
        self.assertEqual(tracker.get_types("Garchomp"), ["Dragon", "Ground"])

    def test_mega_holder_listed_first_still_keeps_base_types(self) -> None:
        meta_sets = [
            PokemonSet(species="Garchomp", item="Garchompite Z", types=["Dragon"]),
            PokemonSet(species="Garchomp", item="Choice Scarf", types=["Dragon", "Ground"]),
        ]
        tracker = OpponentBeliefTracker(meta_sets=meta_sets)
        self.assertEqual(tracker.get_types("Garchomp"), ["Dragon", "Ground"])


# --------------------------------------------------------------------------------------
# Choice-item status-move guard
# --------------------------------------------------------------------------------------
_TEAM_MONS = [
    _mon("Arcanine-Hisui", "Choice Band", ["Flare Blitz", "Head Smash", "Extreme Speed", "Close Combat"]),
    _mon("Rotom-Wash", "Leftovers", ["Hydro Pump", "Thunderbolt", "Will-O-Wisp", "Protect"], "Bold"),
    _mon("Azumarill", "Sitrus Berry", ["Liquidation", "Play Rough", "Knock Off", "Belly Drum"]),
    _mon("Kingambit", "Black Glasses", ["Kowtow Cleave", "Sucker Punch", "Iron Head", "Low Kick"]),
    _mon("Hippowdon", "Lum Berry", ["Earthquake", "Stealth Rock", "Slack Off", "Whirlwind"], "Impish"),
    _mon("Scizor", "Life Orb", ["Bullet Punch", "U-turn", "Knock Off", "Swords Dance"]),
]


def _mock_eval(team1: Team, team2: Team, seed: int) -> MatchupStats:
    return MatchupStats(team1_name=team1.name, team2_name=team2.name, games=2,
                        p1_wins=1, p2_wins=1, ties=0, errors=0, avg_turns=10.0)


def _builder(species_pools: dict, seed: int = 11) -> EvolutionaryTeamBuilder:
    import copy

    bench = Team(name="Bench", pokemon=[copy.deepcopy(m) for m in _TEAM_MONS], archetype="test")
    return EvolutionaryTeamBuilder(
        bridge=None,
        candidate_sets=[copy.deepcopy(m) for m in _TEAM_MONS],
        benchmark_teams=[bench],
        population_size=4,
        games_per_benchmark=2,
        seed=seed,
        matchup_evaluator=_mock_eval,
        species_pools=species_pools,
    )


class TestChoiceItemGuard(unittest.TestCase):
    TRIALS = 40

    def test_choice_band_never_gets_status_moves(self) -> None:
        viable = ["Flare Blitz", "Superpower", "Curse", "Swords Dance", "Protect", "Trick"]
        pools = {"arcaninehisui": {"viable_moves": viable, "viable_items": [], "viable_natures": []}}
        builder = _builder(pools)
        forbidden = {"Curse", "Swords Dance", "Protect"}
        seen: set[str] = set()
        for _ in range(self.TRIALS):
            pset = _mon("Arcanine-Hisui", "Choice Band",
                        ["Flare Blitz", "Head Smash", "Extreme Speed", "Close Combat"])
            builder._mutate_move_slot(pset)
            seen |= set(pset.moves)
            bad = forbidden & set(pset.moves)
            self.assertFalse(bad, f"Choice Band set received status moves {bad}: {pset.moves}")
        # Trick / attacking moves remain selectable
        self.assertTrue(seen & {"Superpower", "Trick"}, f"no legal candidate was ever chosen: {seen}")

    def test_status_move_user_never_gets_choice_item(self) -> None:
        items = ["Choice Band", "Choice Specs", "Choice Scarf", "Life Orb", "Leftovers", "Sitrus Berry"]
        pools = {"scizor": {"viable_moves": [], "viable_items": items, "viable_natures": []}}
        builder = _builder(pools)
        seen: set[str] = set()
        for _ in range(self.TRIALS):
            scizor = _mon("Scizor", "Focus Sash", ["Bullet Punch", "U-turn", "Knock Off", "Swords Dance"])
            builder._mutate_item_slot(scizor, [scizor])
            seen.add(scizor.item)
            self.assertNotIn(scizor.item, CHOICE_ITEMS,
                             f"Swords Dance user was given {scizor.item}")
        self.assertTrue(seen & {"Life Orb", "Leftovers", "Sitrus Berry"}, f"no item mutation occurred: {seen}")


# --------------------------------------------------------------------------------------
# Trick / Switcheroo guard for non-Choice items
# --------------------------------------------------------------------------------------
class TestTrickItemGuard(unittest.TestCase):
    TRIALS = 60
    MOVES = ["Make It Rain", "Shadow Ball", "Nasty Plot", "Protect"]

    def _pools(self) -> dict:
        viable = ["Trick", "Switcheroo", "Focus Blast", "Recover", "Thunderbolt"]
        items = ["Choice Specs", "Choice Scarf", "Leftovers", "Life Orb", "Sitrus Berry"]
        return {"gholdengo": {"viable_moves": viable, "viable_items": items, "viable_natures": []}}

    def test_trick_never_mutated_onto_shuca_berry_holder(self) -> None:
        builder = _builder(self._pools())
        seen: set[str] = set()
        for _ in range(self.TRIALS):
            pset = _mon("Gholdengo", "Shuca Berry", list(self.MOVES), nature="Modest")
            builder._mutate_move_slot(pset)
            seen |= set(pset.moves)
            self.assertFalse({"Trick", "Switcheroo"} & set(pset.moves),
                             f"Shuca Berry holder received Trick/Switcheroo: {pset.moves}")
        self.assertTrue(seen & {"Focus Blast", "Recover", "Thunderbolt"}, f"no move mutation occurred: {seen}")

    def test_trick_still_allowed_on_choice_scarf_holder(self) -> None:
        builder = _builder(self._pools())
        seen: set[str] = set()
        for _ in range(self.TRIALS):
            pset = _mon("Gholdengo", "Choice Scarf",
                        ["Make It Rain", "Shadow Ball", "Focus Blast", "Thunderbolt"], nature="Timid")
            builder._mutate_move_slot(pset)
            seen |= set(pset.moves)
        self.assertIn("Trick", seen, f"Trick was never offered to a Choice Scarf holder: {seen}")

    def test_trick_user_keeps_trick_compatible_item(self) -> None:
        builder = _builder(self._pools())
        seen: set[str] = set()
        for _ in range(self.TRIALS):
            pset = _mon("Gholdengo", "Choice Specs",
                        ["Make It Rain", "Shadow Ball", "Focus Blast", "Trick"], nature="Modest")
            builder._mutate_item_slot(pset, [pset])
            seen.add(pset.item)
            self.assertNotIn(pset.item, {"Leftovers", "Life Orb", "Sitrus Berry"},
                             f"Trick user was given a non-trick item: {pset.item}")
        self.assertIn("Choice Scarf", seen, f"no legal item mutation occurred: {seen}")


# --------------------------------------------------------------------------------------
# Generated Full-Dex pool: competitive setup-move priority
# --------------------------------------------------------------------------------------
class TestFullDexPoolSetupPriority(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from pathlib import Path

        pool_path = Path(__file__).resolve().parents[1] / "data" / "reg_md_full_dex_pool.json"
        data = json.loads(pool_path.read_text(encoding="utf-8"))
        cls.sets = {s["set_id"]: s for s in data["candidate_sets"]}

    def test_mega_charizard_x_uses_dragon_dance(self) -> None:
        moves = self.sets["charizard-charizarditex"]["moves"]
        self.assertIn("Dragon Dance", moves)
        self.assertNotIn("Belly Drum", moves)

    def test_fast_arcanine_has_no_curse(self) -> None:
        self.assertNotIn("Curse", self.sets["arcanine-auto-physical"]["moves"])


# --------------------------------------------------------------------------------------
# ExpectimaxAgent
# --------------------------------------------------------------------------------------
def _mv(name: str, mid: str, target: str = "normal") -> dict:
    return {"move": name, "id": mid, "pp": 16, "maxpp": 16, "target": target, "disabled": False}


def _active_request(active: dict, moves: list[dict], bench: list[dict], can_mega: bool = False) -> dict:
    return {
        "rqid": 3,
        "active": [{"canMegaEvo": can_mega, "moves": moves}],
        "side": {"name": "P1", "id": "p1", "pokemon": [active] + bench},
    }


_PRIMARINA = {"ident": "p1: Primarina", "details": "Primarina, L50, F", "condition": "187/187", "active": False,
              "stats": {"atk": 84, "def": 94, "spa": 195, "spd": 136, "spe": 80},
              "moves": ["moonblast", "sparklingaria", "icebeam", "flipturn"], "baseAbility": "torrent",
              "item": "assaultvest"}
_DONDOZO_FNT = {"ident": "p1: Dondozo", "details": "Dondozo, L50, M", "condition": "0 fnt", "active": False,
                "stats": {"atk": 120, "def": 165, "spa": 76, "spd": 85, "spe": 55},
                "moves": ["wavecrash", "yawn", "protect", "rest"], "baseAbility": "unaware", "item": "rockyhelmet"}


def _state(own_line: str, opp_line: str) -> BattleState:
    state = BattleState(format_id=FORMAT_ID)
    state.ingest_line("|player|p1|P1|1")
    state.ingest_line("|player|p2|P2|1")
    state.ingest_line("|turn|1")
    state.ingest_line(own_line)
    state.ingest_line(opp_line)
    return state


def _agent(meta_sets=None) -> ExpectimaxAgent:
    agent = ExpectimaxAgent(meta_sets=meta_sets, seed=1)
    agent.reset("p1")
    return agent


class TestExpectimaxAgent(unittest.TestCase):
    def test_reexported_from_agents_package(self) -> None:
        from poke_md.agents import ExpectimaxAgent as Reexported

        self.assertIs(Reexported, ExpectimaxAgent)

    def test_picks_priority_ko_over_slower_move(self) -> None:
        # Low-HP Dragonite faces a faster low-HP Garchomp that OHKOs back: Extreme Speed must go first.
        dragonite = {"ident": "p1: Dragonite", "details": "Dragonite, L50, M", "condition": "30/198", "active": True,
                     "stats": {"atk": 186, "def": 115, "spa": 120, "spd": 120, "spe": 100},
                     "moves": ["extremespeed", "outrage", "earthquake", "dragondance"],
                     "baseAbility": "multiscale", "item": "choiceband"}
        moves = [_mv("Extreme Speed", "extremespeed"), _mv("Outrage", "outrage", "randomNormal"),
                 _mv("Earthquake", "earthquake", "allAdjacent"), _mv("Dragon Dance", "dragondance", "self")]
        req = parse_request(json.dumps(_active_request(dragonite, moves, [_PRIMARINA, _DONDOZO_FNT])))
        state = _state("|switch|p1a: Dragonite|Dragonite, L50, M|30/198",
                       "|switch|p2a: Garchomp|Garchomp, L50, M|8/100")
        agent = _agent()
        scored = agent.score_actions(state, req)
        self.assertEqual(scored[0][0], "move 1", f"expected Extreme Speed first: {scored}")
        self.assertEqual(agent.choose_action(state, req), "move 1")

    def test_prefers_mega_evolution_when_attacking(self) -> None:
        heatran = {"ident": "p1: Heatran", "details": "Heatran, L50, M", "condition": "198/198", "active": True,
                   "stats": {"atk": 100, "def": 126, "spa": 189, "spd": 126, "spe": 129},
                   "moves": ["earthquake", "flamethrower", "icebeam", "protect"], "baseAbility": "flashfire",
                   "item": "heatranite"}
        moves = [_mv("Earthquake", "earthquake", "allAdjacent"), _mv("Flamethrower", "flamethrower"),
                 _mv("Ice Beam", "icebeam"), _mv("Protect", "protect", "self")]
        req = parse_request(json.dumps(_active_request(heatran, moves, [_PRIMARINA, _DONDOZO_FNT], can_mega=True)))
        self.assertTrue(req.can_mega_evo)
        state = _state("|switch|p1a: Heatran|Heatran, L50, M|198/198",
                       "|switch|p2a: Garchomp|Garchomp, L50, M|100/100")
        scored = _agent().score_actions(state, req)
        best = scored[0][0]
        self.assertTrue(best.startswith("move ") and best.endswith(" mega"), f"expected a Mega attack: {scored}")
        scores = dict(scored)
        self.assertGreater(scores["move 3 mega"], scores["move 3"])

    def test_never_chooses_immune_ground_attack(self) -> None:
        heatran = {"ident": "p1: Heatran", "details": "Heatran, L50, M", "condition": "198/198", "active": True,
                   "stats": {"atk": 100, "def": 126, "spa": 189, "spd": 126, "spe": 129},
                   "moves": ["earthquake", "flamethrower", "flashcannon", "protect"], "baseAbility": "flashfire",
                   "item": "leftovers"}
        moves = [_mv("Earthquake", "earthquake", "allAdjacent"), _mv("Flamethrower", "flamethrower"),
                 _mv("Flash Cannon", "flashcannon"), _mv("Protect", "protect", "self")]
        req = parse_request(json.dumps(_active_request(heatran, moves, [_PRIMARINA, _DONDOZO_FNT])))
        # Levitate is inferred from meta_sets (the agent never sees the opponent's ability otherwise)
        meta_sets = [
            PokemonSet(species="Rotom-Wash", item="Leftovers", ability="Levitate",
                       moves=["Hydro Pump", "Volt Switch", "Will-O-Wisp", "Protect"], nature="Bold"),
            PokemonSet(species="Latios", item="Choice Specs", ability="Levitate",
                       moves=["Draco Meteor", "Luster Purge", "Ice Beam", "Flip Turn"], nature="Timid"),
        ]
        for opp in ("Corviknight", "Rotom-Wash", "Latios"):  # Flying / Levitate / Levitate
            with self.subTest(opponent=opp):
                state = _state("|switch|p1a: Heatran|Heatran, L50, M|198/198",
                               f"|switch|p2a: {opp}|{opp}, L50, M|100/100")
                agent = _agent(meta_sets)
                scored = agent.score_actions(state, req)
                scores = dict(scored)
                self.assertNotEqual(scored[0][0], "move 1", f"Earthquake into {opp}: {scored}")
                self.assertLess(scores["move 1"], max(scores["move 2"], scores["move 3"]))
                for _ in range(5):
                    self.assertNotEqual(agent.choose_action(state, req), "move 1")

    def test_team_preview_valid_and_avoids_double_mega(self) -> None:
        def p(sp: str, item: str, moves: list[str]) -> dict:
            return {"ident": f"p1: {sp}", "details": f"{sp}, L50, M", "condition": "180/180", "active": False,
                    "stats": {"atk": 150, "def": 120, "spa": 150, "spd": 120, "spe": 120},
                    "moves": moves, "baseAbility": "", "item": item}

        req_dict = {
            "rqid": 1, "teamPreview": True, "maxTeamSize": 3,
            "side": {"name": "P1", "id": "p1", "pokemon": [
                p("Heatran", "heatranite", ["magmastorm", "earthpower", "flashcannon", "stealthrock"]),
                p("Latios", "latiosite", ["dracometeor", "lusterpurge", "icebeam", "flipturn"]),
                p("Garchomp", "focussash", ["earthquake", "scaleshot", "stealthrock", "swordsdance"]),
                p("Primarina", "assaultvest", ["moonblast", "sparklingaria", "icebeam", "flipturn"]),
                p("Archaludon", "leftovers", ["bodypress", "flashcannon", "dracometeor", "stealthrock"]),
                p("Dondozo", "rockyhelmet", ["wavecrash", "yawn", "protect", "rest"]),
            ]},
        }
        req = parse_request(json.dumps(req_dict))
        for opp_team in (
            ("Garchomp", "Hippowdon", "Mawile", "Golisopod", "Latias", "Regieleki"),
            ("Kingambit", "Gholdengo", "Dragonite", "Rotom-Wash", "Clefable", "Great Tusk"),
        ):
            for seed in (1, 2, 3):
                with self.subTest(opp=opp_team[0], seed=seed):
                    state = BattleState(format_id=FORMAT_ID)
                    for sp in ("Heatran", "Latios", "Garchomp", "Primarina", "Archaludon", "Dondozo"):
                        state.ingest_line(f"|poke|p1|{sp}, L50, M|")
                    for sp in opp_team:
                        state.ingest_line(f"|poke|p2|{sp}, L50, M|")
                    state.ingest_line("|teampreview|3")
                    agent = ExpectimaxAgent(seed=seed)
                    agent.reset("p1")
                    cmd = agent.choose_team_preview(state, req)
                    self.assertTrue(cmd.startswith("team "), cmd)
                    digits = cmd.split()[1]
                    self.assertEqual(len(digits), 3, cmd)
                    self.assertEqual(len(set(digits)), 3, cmd)
                    self.assertTrue(set(digits) <= set("123456"), cmd)
                    self.assertFalse("1" in digits and "2" in digits, f"double Mega brought: {cmd}")

    def test_score_actions_covers_all_legal_actions(self) -> None:
        heatran = {"ident": "p1: Heatran", "details": "Heatran, L50, M", "condition": "198/198", "active": True,
                   "stats": {"atk": 100, "def": 126, "spa": 189, "spd": 126, "spe": 129},
                   "moves": ["earthquake", "flamethrower", "icebeam", "protect"], "baseAbility": "flashfire",
                   "item": "heatranite"}
        moves = [_mv("Earthquake", "earthquake", "allAdjacent"), _mv("Flamethrower", "flamethrower"),
                 _mv("Ice Beam", "icebeam"), _mv("Protect", "protect", "self")]
        req = parse_request(json.dumps(_active_request(heatran, moves, [_PRIMARINA, _DONDOZO_FNT], can_mega=True)))
        state = _state("|switch|p1a: Heatran|Heatran, L50, M|198/198",
                       "|switch|p2a: Scizor|Scizor, L50, M|100/100")
        scored = _agent().score_actions(state, req)
        self.assertEqual(sorted(a for a, _ in scored), sorted(extract_legal_actions(req)))
        values = [v for _, v in scored]
        self.assertEqual(values, sorted(values, reverse=True))


if __name__ == "__main__":
    unittest.main()
