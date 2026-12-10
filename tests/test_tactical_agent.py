"""Tests for the 2-ply TacticalSearchAgent, its Champions mechanics, NeuralBattleAgent wiring and Air Balloon guard."""

from __future__ import annotations

import copy
import json
import re
import unittest

from poke_md.agents.belief import lookup_move_info
from poke_md.agents.tactical_agent import TacticalSearchAgent, _effective_priority, _estimate_damage_frac
from poke_md.eval.runner import MatchupStats
from poke_md.eval.teambuilder import EvolutionaryTeamBuilder
from poke_md.mechanics.team import PokemonSet, Team
from poke_md.rl.nn_agent import NeuralBattleAgent
from poke_md.showdown.protocol import BattleState, ObservedPokemon, extract_legal_actions, parse_request

FORMAT_ID = "gen9championsbssregmd"
GARCHOMP_BS = {"hp": 108, "atk": 130, "def": 95, "spa": 80, "spd": 85, "spe": 102}


# --------------------------------------------------------------------------------------
# Request / state helpers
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


def _agent(meta_sets=None, seed: int = 1) -> TacticalSearchAgent:
    agent = TacticalSearchAgent(meta_sets=meta_sets, seed=seed)
    agent.reset("p1")
    return agent


def _dmg(move: str, *, atk_types=("Normal",), def_types=("Normal",), **kw) -> float:
    """Neutral-stat damage fraction helper (atk=def=150, 180 max HP)."""
    return _estimate_damage_frac(lookup_move_info(move), 150.0, 150.0, list(atk_types), list(def_types), 180.0, **kw)


# --------------------------------------------------------------------------------------
# Package export & exact Lv50 stat estimation
# --------------------------------------------------------------------------------------
class TestTacticalExportAndStats(unittest.TestCase):
    def test_reexported_from_agents_package(self) -> None:
        from poke_md.agents import TacticalSearchAgent as Reexported

        self.assertIs(Reexported, TacticalSearchAgent)

    def test_exact_lv50_speed_for_jolly_garchomp_meta_set(self) -> None:
        meta_sets = [PokemonSet(species="Garchomp", item="Focus Sash", ability="Rough Skin",
                                moves=["Earthquake", "Scale Shot", "Stealth Rock", "Swords Dance"],
                                nature="Jolly", sp={"atk": 32, "spd": 2, "spe": 32}, base_stats=dict(GARCHOMP_BS))]
        agent = _agent(meta_sets)
        obs = ObservedPokemon(species="Garchomp")
        stats = agent._estimate_opp_stats_exact(agent.belief.estimate_observed(obs), obs)
        # Jolly 32 SP Garchomp is 169 Speed at Lv50 (the old base-stat heuristic gave ~138)
        self.assertEqual(stats["spe"], 169.0)
        self.assertEqual(stats["hp"], 183.0)
        self.assertGreater(stats["atk"], stats["spa"])

    def test_fallback_lv50_stats_assume_fast_physical_spread(self) -> None:
        hp, atk, _dfn, spa, _spd, spe = TacticalSearchAgent._fallback_lv50_stats(GARCHOMP_BS, 1.0)
        self.assertEqual(spe, 169.0)  # Jolly + 32 SP inferred from base Speed 102 / physical bias
        self.assertGreater(atk, spa)
        self.assertGreater(hp, 150.0)


# --------------------------------------------------------------------------------------
# Champions mechanics in _estimate_damage_frac
# --------------------------------------------------------------------------------------
class TestDamageMechanics(unittest.TestCase):
    def test_sun_boosts_fire_and_halves_water(self) -> None:
        self.assertAlmostEqual(_dmg("Flamethrower", weather="SunnyDay") / _dmg("Flamethrower"), 1.5, places=6)
        self.assertAlmostEqual(_dmg("Hydro Pump", weather="SunnyDay") / _dmg("Hydro Pump"), 0.5, places=6)

    def test_grassy_terrain_boosts_grass_and_halves_earthquake(self) -> None:
        self.assertAlmostEqual(_dmg("Energy Ball", terrain="Grassy Terrain") / _dmg("Energy Ball"), 1.3, places=6)
        self.assertAlmostEqual(_dmg("Earthquake", terrain="Grassy Terrain") / _dmg("Earthquake"), 0.5, places=6)

    def test_grassy_glide_priority_only_when_grounded_in_grassy_terrain(self) -> None:
        glide = lookup_move_info("Grassy Glide")
        self.assertEqual(glide.priority, 0)  # Gen 9: base priority 0, +1 only in Grassy Terrain
        self.assertEqual(_effective_priority(glide, ["Grass"], None, None, "Grassy Terrain"), 1)
        self.assertEqual(_effective_priority(glide, ["Grass"], None, None, None), 0)
        self.assertEqual(_effective_priority(glide, ["Grass", "Flying"], None, None, "Grassy Terrain"), 0)
        self.assertEqual(_effective_priority(glide, ["Grass"], "Levitate", None, "Grassy Terrain"), 0)
        self.assertEqual(_effective_priority(glide, ["Grass"], None, "Air Balloon", "Grassy Terrain"), 0)

    def test_psychic_terrain_blocks_priority_against_grounded_target(self) -> None:
        self.assertEqual(_dmg("Extreme Speed", terrain="Psychic Terrain"), 0.0)
        self.assertGreater(_dmg("Extreme Speed"), 0.0)
        # Flying / Levitate targets are not protected by Psychic Terrain
        self.assertGreater(_dmg("Extreme Speed", def_types=("Flying",), terrain="Psychic Terrain"), 0.0)
        self.assertGreater(_dmg("Extreme Speed", defender_ability="Levitate", terrain="Psychic Terrain"), 0.0)
        # Non-priority moves are unaffected
        self.assertGreater(_dmg("Close Combat", terrain="Psychic Terrain"), 0.0)

    def test_multiscale_halves_damage_only_at_full_hp(self) -> None:
        base_full = _dmg("Close Combat", defender_hp_frac=1.0)
        self.assertAlmostEqual(
            _dmg("Close Combat", defender_ability="Multiscale", defender_hp_frac=1.0) / base_full, 0.5, places=6)
        self.assertAlmostEqual(
            _dmg("Close Combat", defender_ability="Multiscale", defender_hp_frac=0.5)
            / _dmg("Close Combat", defender_hp_frac=0.5), 1.0, places=6)

    def test_fluffy_halves_contact_and_doubles_fire(self) -> None:
        self.assertAlmostEqual(_dmg("Close Combat", defender_ability="Fluffy") / _dmg("Close Combat"), 0.5, places=6)
        # Non-contact physical move is not reduced
        self.assertAlmostEqual(_dmg("Earthquake", defender_ability="Fluffy") / _dmg("Earthquake"), 1.0, places=6)
        self.assertAlmostEqual(_dmg("Flamethrower", defender_ability="Fluffy") / _dmg("Flamethrower"), 2.0, places=6)


# --------------------------------------------------------------------------------------
# score_actions / choose_action
# --------------------------------------------------------------------------------------
class TestTacticalActions(unittest.TestCase):
    def test_picks_priority_ko_over_slower_move(self) -> None:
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

    def test_never_chooses_ground_into_levitate_flying_or_air_balloon(self) -> None:
        heatran = {"ident": "p1: Heatran", "details": "Heatran, L50, M", "condition": "198/198", "active": True,
                   "stats": {"atk": 100, "def": 126, "spa": 189, "spd": 126, "spe": 129},
                   "moves": ["earthquake", "flamethrower", "flashcannon", "protect"], "baseAbility": "flashfire",
                   "item": "leftovers"}
        moves = [_mv("Earthquake", "earthquake", "allAdjacent"), _mv("Flamethrower", "flamethrower"),
                 _mv("Flash Cannon", "flashcannon"), _mv("Protect", "protect", "self")]
        req = parse_request(json.dumps(_active_request(heatran, moves, [_PRIMARINA, _DONDOZO_FNT])))
        meta_sets = [
            PokemonSet(species="Rotom-Wash", item="Leftovers", ability="Levitate",
                       moves=["Hydro Pump", "Volt Switch", "Will-O-Wisp", "Protect"], nature="Bold"),
            PokemonSet(species="Heatran", item="Air Balloon", ability="Flash Fire",
                       moves=["Magma Storm", "Earth Power", "Flash Cannon", "Stealth Rock"], nature="Modest"),
        ]
        # Flying / Levitate / Air Balloon (Heatran is otherwise 4x weak to Ground)
        for opp in ("Corviknight", "Rotom-Wash", "Heatran"):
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

    def test_unaware_opponent_suppresses_swords_dance(self) -> None:
        scizor = {"ident": "p1: Scizor", "details": "Scizor, L50, M", "condition": "175/175", "active": True,
                  "stats": {"atk": 200, "def": 140, "spa": 75, "spd": 100, "spe": 85},
                  "moves": ["swordsdance", "bulletpunch", "uturn", "closecombat"], "baseAbility": "technician",
                  "item": "leftovers"}
        moves = [_mv("Swords Dance", "swordsdance", "self"), _mv("Bullet Punch", "bulletpunch"),
                 _mv("U-turn", "uturn"), _mv("Close Combat", "closecombat")]
        req = parse_request(json.dumps(_active_request(scizor, moves, [_PRIMARINA, _DONDOZO_FNT])))
        meta_sets = [PokemonSet(species="Dondozo", item="Leftovers", ability="Unaware",
                                moves=["Wave Crash", "Yawn", "Protect", "Rest"], nature="Impish")]
        state = _state("|switch|p1a: Scizor|Scizor, L50, M|175/175",
                       "|switch|p2a: Dondozo|Dondozo, L50, M|100/100")
        agent = _agent(meta_sets)
        scored = agent.score_actions(state, req)
        scores = dict(scored)
        self.assertNotEqual(scored[0][0], "move 1", f"Swords Dance into Unaware: {scored}")
        self.assertLess(scores["move 1"], max(scores["move 2"], scores["move 3"], scores["move 4"]))
        for _ in range(5):
            self.assertNotEqual(agent.choose_action(state, req), "move 1")

    def test_first_impression_penalized_after_first_turn(self) -> None:
        golisopod = {"ident": "p1: Golisopod", "details": "Golisopod, L50, M", "condition": "182/182", "active": True,
                     "stats": {"atk": 177, "def": 160, "spa": 80, "spd": 110, "spe": 60},
                     "moves": ["firstimpression", "liquidation", "leechlife", "knockoff"],
                     "baseAbility": "emergencyexit", "item": "choiceband"}
        moves = [_mv("First Impression", "firstimpression"), _mv("Liquidation", "liquidation"),
                 _mv("Leech Life", "leechlife"), _mv("Knock Off", "knockoff")]
        req = parse_request(json.dumps(_active_request(golisopod, moves, [_PRIMARINA, _DONDOZO_FNT])))
        state = _state("|switch|p1a: Golisopod|Golisopod, L50, M|182/182",
                       "|switch|p2a: Meowscarada|Meowscarada, L50, M|100/100")
        agent = _agent()
        first = dict(agent.score_actions(state, req))
        self.assertGreater(first["move 1"], 0.0, f"First Impression must be viable on turn 1: {first}")
        self.assertTrue(agent.choose_action(state, req).startswith("move "))  # stays in -> 1 turn on field
        # Next turn on the field: First Impression would fail
        later = agent.score_actions(state, req)
        later_scores = dict(later)
        self.assertNotEqual(later[0][0], "move 1", f"First Impression after turn 1: {later}")
        self.assertLess(later_scores["move 1"], first["move 1"])
        self.assertLessEqual(later_scores["move 1"], -150.0)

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


# --------------------------------------------------------------------------------------
# Joint 6->3 Team Preview
# --------------------------------------------------------------------------------------
def _preview_request() -> dict:
    def p(sp: str, item: str, moves: list[str]) -> dict:
        return {"ident": f"p1: {sp}", "details": f"{sp}, L50, M", "condition": "180/180", "active": False,
                "stats": {"atk": 150, "def": 120, "spa": 150, "spd": 120, "spe": 120},
                "moves": moves, "baseAbility": "", "item": item}

    return {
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


def _preview_state(opp_team: tuple[str, ...]) -> BattleState:
    state = BattleState(format_id=FORMAT_ID)
    for sp in ("Heatran", "Latios", "Garchomp", "Primarina", "Archaludon", "Dondozo"):
        state.ingest_line(f"|poke|p1|{sp}, L50, M|")
    for sp in opp_team:
        state.ingest_line(f"|poke|p2|{sp}, L50, M|")
    state.ingest_line("|teampreview|3")
    return state


class TestTacticalTeamPreview(unittest.TestCase):
    OPP_TEAMS = (
        ("Garchomp", "Hippowdon", "Mawile", "Golisopod", "Latias", "Regieleki"),
        ("Kingambit", "Gholdengo", "Dragonite", "Rotom-Wash", "Clefable", "Great Tusk"),
    )

    def test_team_preview_valid_and_avoids_double_mega(self) -> None:
        req = parse_request(json.dumps(_preview_request()))
        for opp_team in self.OPP_TEAMS:
            for seed in (1, 2, 3):
                with self.subTest(opp=opp_team[0], seed=seed):
                    agent = _agent(seed=seed)
                    cmd = agent.choose_team_preview(_preview_state(opp_team), req)
                    self.assertRegex(cmd, r"^team [1-6]{3}$")
                    digits = cmd.split()[1]
                    self.assertEqual(len(set(digits)), 3, cmd)
                    self.assertFalse("1" in digits and "2" in digits, f"double Mega brought: {cmd}")

    def test_score_team_previews_covers_all_trios_and_leads(self) -> None:
        req = parse_request(json.dumps(_preview_request()))
        scored = _agent().score_team_previews(_preview_state(self.OPP_TEAMS[0]), req)
        self.assertEqual(len(scored), 20 * 3)
        self.assertEqual(len({cmd for cmd, _ in scored}), 60)
        values = [v for _, v in scored]
        self.assertEqual(values, sorted(values, reverse=True))
        # Every double-Mega trio ranks below the best single-Mega trio
        double_mega = [v for cmd, v in scored if "1" in cmd and "2" in cmd]
        self.assertTrue(double_mega)
        self.assertLess(max(double_mega), scored[0][1])


# --------------------------------------------------------------------------------------
# NeuralBattleAgent(use_tactical=True) without torch / models
# --------------------------------------------------------------------------------------
class TestNeuralTacticalFallback(unittest.TestCase):
    def test_neural_agent_falls_back_to_tactical_search(self) -> None:
        dragonite = {"ident": "p1: Dragonite", "details": "Dragonite, L50, M", "condition": "30/198", "active": True,
                     "stats": {"atk": 186, "def": 115, "spa": 120, "spd": 120, "spe": 100},
                     "moves": ["extremespeed", "outrage", "earthquake", "dragondance"],
                     "baseAbility": "multiscale", "item": "choiceband"}
        moves = [_mv("Extreme Speed", "extremespeed"), _mv("Outrage", "outrage", "randomNormal"),
                 _mv("Earthquake", "earthquake", "allAdjacent"), _mv("Dragon Dance", "dragondance", "self")]
        req = parse_request(json.dumps(_active_request(dragonite, moves, [_PRIMARINA, _DONDOZO_FNT])))
        state = _state("|switch|p1a: Dragonite|Dragonite, L50, M|30/198",
                       "|switch|p2a: Garchomp|Garchomp, L50, M|8/100")

        agent = NeuralBattleAgent(preview_model=None, battle_model=None, use_tactical=True, seed=1)
        agent.reset("p1")
        self.assertIsInstance(agent._tactical, TacticalSearchAgent)
        value, scored = agent.score_actions(state, req)
        self.assertEqual(value, 0.5)
        self.assertEqual(sorted(a for a, _ in scored), sorted(extract_legal_actions(req)))
        self.assertAlmostEqual(sum(p for _, p in scored), 1.0, places=6)
        self.assertEqual(scored[0][0], "move 1")
        self.assertEqual(agent.choose_action(state, req), "move 1")

        preview_req = parse_request(json.dumps(_preview_request()))
        preview_state = _preview_state(TestTacticalTeamPreview.OPP_TEAMS[0])
        cmd = agent.choose_team_preview(preview_state, preview_req)
        self.assertRegex(cmd, r"^team [1-6]{3}$")
        tactical_cmd = _agent(seed=1).choose_team_preview(preview_state, preview_req)
        self.assertEqual(cmd, tactical_cmd)


# --------------------------------------------------------------------------------------
# Air Balloon guard in EvolutionaryTeamBuilder._mutate_item_slot
# --------------------------------------------------------------------------------------
def _sid(species: str) -> str:
    return re.sub(r"[^a-z0-9]", "", species.lower())


def _set(species: str, item: str, ability: str, types: list[str], moves: list[str]) -> PokemonSet:
    return PokemonSet(species=species, item=item, ability=ability, types=list(types), moves=list(moves),
                      nature="Bold", sp={"hp": 32, "def": 32, "spe": 2}, set_id=f"{_sid(species)}-t", level=50)


def _mock_eval(team1: Team, team2: Team, seed: int) -> MatchupStats:
    return MatchupStats(team1_name=team1.name, team2_name=team2.name, games=2,
                        p1_wins=1, p2_wins=1, ties=0, errors=0, avg_turns=10.0)


class TestAirBalloonGuard(unittest.TestCase):
    TRIALS = 60
    ITEMS = ["Air Balloon", "Leftovers", "Sitrus Berry", "Rocky Helmet", "Lum Berry"]
    MONS = {
        "Latias": ("Levitate", ["Dragon", "Psychic"], ["Draco Meteor", "Psychic", "Recover", "Calm Mind"]),
        "Corviknight": ("Pressure", ["Flying", "Steel"], ["Brave Bird", "Body Press", "Roost", "Iron Defense"]),
        "Heatran": ("Flash Fire", ["Fire", "Steel"], ["Magma Storm", "Earth Power", "Flash Cannon", "Stealth Rock"]),
    }

    def _builder(self) -> EvolutionaryTeamBuilder:
        mons = [_set(sp, "Leftovers", ab, ts, mv) for sp, (ab, ts, mv) in self.MONS.items()]
        pools = {_sid(sp): {"viable_moves": [], "viable_items": list(self.ITEMS), "viable_natures": []}
                 for sp in self.MONS}
        return EvolutionaryTeamBuilder(
            bridge=None,
            candidate_sets=[copy.deepcopy(m) for m in mons],
            benchmark_teams=[Team(name="Bench", pokemon=[copy.deepcopy(m) for m in mons], archetype="test")],
            population_size=4, games_per_benchmark=2, seed=7,
            matchup_evaluator=_mock_eval, species_pools=pools,
        )

    def _mutated_items(self, species: str) -> set[str]:
        builder = self._builder()
        ability, types, moves = self.MONS[species]
        seen: set[str] = set()
        for _ in range(self.TRIALS):
            pset = _set(species, "Focus Sash", ability, types, moves)
            builder._mutate_item_slot(pset, [pset])
            seen.add(pset.item)
        return seen

    def test_levitate_and_flying_never_get_air_balloon(self) -> None:
        for species in ("Latias", "Corviknight"):
            with self.subTest(species=species):
                seen = self._mutated_items(species)
                self.assertNotIn("Air Balloon", seen, f"{species} was given Air Balloon")
                self.assertTrue(seen & {"Leftovers", "Sitrus Berry", "Rocky Helmet", "Lum Berry"},
                                f"no item mutation occurred: {seen}")

    def test_grounded_pokemon_can_still_get_air_balloon(self) -> None:
        self.assertIn("Air Balloon", self._mutated_items("Heatran"))


if __name__ == "__main__":
    unittest.main()
