"""Unit tests for Showdown protocol parsing, belief tracking, and battle agents."""

from __future__ import annotations

import json
import unittest

from poke_md.agents.belief import OpponentBeliefTracker
from poke_md.agents.heuristic_agent import HeuristicAgent
from poke_md.agents.random_agent import RandomAgent
from poke_md.config import detect_reg_md_format_id
from poke_md.showdown.protocol import (
    BattleState,
    extract_legal_actions,
    parse_hp_condition,
    parse_request,
)


def _sample_team_preview_request() -> dict:
    return {
        "rqid": 1,
        "teamPreview": True,
        "maxTeamSize": 3,
        "side": {
            "name": "P1",
            "id": "p1",
            "pokemon": [
                {"ident": "p1: Heatran", "details": "Heatran, L50, M", "condition": "198/198", "active": False, "stats": {"atk": 99, "def": 126, "spa": 189, "spd": 126, "spe": 129}, "moves": ["magmastorm", "earthpower", "flashcannon", "stealthrock"], "baseAbility": "flashfire", "item": "heatranite"},
                {"ident": "p1: Latios", "details": "Latios, L50, M", "condition": "155/155", "active": False, "stats": {"atk": 99, "def": 100, "spa": 182, "spd": 130, "spe": 178}, "moves": ["dracometeor", "lusterpurge", "icebeam", "flipturn"], "baseAbility": "levitate", "item": "latiosite"},
                {"ident": "p1: Garchomp", "details": "Garchomp, L50, M", "condition": "183/183", "active": False, "stats": {"atk": 182, "def": 115, "spa": 90, "spd": 105, "spe": 169}, "moves": ["earthquake", "scalehot", "stealthrock", "swordsdance"], "baseAbility": "roughskin", "item": "focussash"},
                {"ident": "p1: Primarina", "details": "Primarina, L50, F", "condition": "187/187", "active": False, "stats": {"atk": 84, "def": 94, "spa": 195, "spd": 136, "spe": 80}, "moves": ["moonblast", "sparklingaria", "icebeam", "flipturn"], "baseAbility": "torrent", "item": "assaultvest"},
                {"ident": "p1: Archaludon", "details": "Archaludon, L50, M", "condition": "197/197", "active": False, "stats": {"atk": 112, "def": 178, "spa": 145, "spd": 85, "spe": 105}, "moves": ["bodypress", "flashcannon", "dracometeor", "stealthrock"], "baseAbility": "stamina", "item": "leftovers"},
                {"ident": "p1: Dondozo", "details": "Dondozo, L50, M", "condition": "257/257", "active": False, "stats": {"atk": 120, "def": 165, "spa": 76, "spd": 85, "spe": 55}, "moves": ["wavecrash", "yawn", "protect", "rest"], "baseAbility": "unaware", "item": "rockyhelmet"},
            ],
        },
    }


def _sample_active_request(can_mega: bool = True) -> dict:
    return {
        "rqid": 2,
        "active": [
            {
                "canMegaEvo": can_mega,
                "moves": [
                    {"move": "Earthquake", "id": "earthquake", "pp": 16, "maxpp": 16, "target": "allAdjacent", "disabled": False},
                    {"move": "Flamethrower", "id": "flamethrower", "pp": 24, "maxpp": 24, "target": "normal", "disabled": False},
                    {"move": "Ice Beam", "id": "icebeam", "pp": 16, "maxpp": 16, "target": "normal", "disabled": False},
                    {"move": "Protect", "id": "protect", "pp": 16, "maxpp": 16, "target": "self", "disabled": False},
                ],
            }
        ],
        "side": {
            "name": "P1",
            "id": "p1",
            "pokemon": [
                {"ident": "p1: Heatran", "details": "Heatran, L50, M", "condition": "198/198", "active": True, "stats": {"atk": 100, "def": 126, "spa": 189, "spd": 126, "spe": 129}, "moves": ["earthquake", "flamethrower", "icebeam", "protect"], "baseAbility": "flashfire", "item": "heatranite"},
                {"ident": "p1: Primarina", "details": "Primarina, L50, F", "condition": "187/187", "active": False, "stats": {"atk": 84, "def": 94, "spa": 195, "spd": 136, "spe": 80}, "moves": ["moonblast", "sparklingaria", "icebeam", "flipturn"], "baseAbility": "torrent", "item": "assaultvest"},
                {"ident": "p1: Dondozo", "details": "Dondozo, L50, M", "condition": "0 fnt", "active": False, "stats": {"atk": 120, "def": 165, "spa": 76, "spd": 85, "spe": 55}, "moves": ["wavecrash", "yawn", "protect", "rest"], "baseAbility": "unaware", "item": "rockyhelmet"},
            ],
        },
    }


class TestProtocolAndAgents(unittest.TestCase):
    def test_parse_hp_condition(self) -> None:
        frac, status, fnt = parse_hp_condition("100/200 par")
        self.assertAlmostEqual(frac, 0.5)
        self.assertEqual(status, "par")
        self.assertFalse(fnt)

        frac2, status2, fnt2 = parse_hp_condition("0 fnt")
        self.assertEqual(frac2, 0.0)
        self.assertEqual(status2, "fnt")
        self.assertTrue(fnt2)

    def test_request_and_legal_actions_with_mega(self) -> None:
        req = parse_request(json.dumps(_sample_active_request(can_mega=True)))
        self.assertTrue(req.can_mega_evo)
        legal = extract_legal_actions(req)
        self.assertIn("move 2 mega", legal)
        self.assertIn("switch 2", legal)
        # Slot 3 is fainted so switch 3 must not be legal
        self.assertNotIn("switch 3", legal)

    def test_battle_state_ingestion(self) -> None:
        state = BattleState(format_id="gen9championsbssregmd")
        lines = [
            "|player|p1|P1|1",
            "|player|p2|P2|1",
            "|poke|p1|Heatran, L50, M|",
            "|poke|p2|Garchomp, L50, M|",
            "|teampreview|3",
            "|turn|1",
            "|switch|p1a: Heatran|Heatran, L50, M|100/100",
            "|switch|p2a: Garchomp|Garchomp, L50, M|100/100",
            "|-mega|p1a: Heatran|Heatran|Heatranite",
            "|detailschange|p1a: Heatran|Heatran-Mega, L50, M",
            "|move|p2a: Garchomp|Stealth Rock|p1a: Heatran",
            "|-sidestart|p1: P1|move: Stealth Rock",
            "|move|p1a: Heatran|Ice Beam|p2a: Garchomp",
            "|-damage|p2a: Garchomp|0 fnt",
            "|faint|p2a: Garchomp",
            "|win|P1",
        ]
        for line in lines:
            state.ingest_line(line)

        self.assertEqual(state.turn, 1)
        self.assertTrue(state.ended)
        self.assertEqual(state.winner, "P1")
        self.assertTrue(state.sides["p1"].mega_used)
        self.assertEqual(state.sides["p1"].hazards["stealth_rock"], 1)
        self.assertEqual(state.sides["p2"].alive_count(3), 2)
        self.assertIn("Stealth Rock", state.sides["p2"].team["Garchomp"].revealed_moves)

    def test_heuristic_team_preview_avoids_double_mega(self) -> None:
        state = BattleState(format_id="gen9championsbssregmd")
        for sp in ("Heatran", "Latios", "Garchomp", "Primarina", "Archaludon", "Dondozo"):
            state.ingest_line(f"|poke|p1|{sp}, L50, M|")
        for sp in ("Garchomp", "Hippowdon", "Mawile", "Golisopod", "Latias", "Regieleki"):
            state.ingest_line(f"|poke|p2|{sp}, L50, M|")
        state.ingest_line("|teampreview|3")

        req = parse_request(_sample_team_preview_request())
        agent = HeuristicAgent(seed=1)
        agent.reset("p1")
        cmd = agent.choose_team_preview(state, req)

        self.assertTrue(cmd.startswith("team "))
        digits = cmd.split()[1]
        self.assertEqual(len(digits), 3)
        self.assertEqual(len(set(digits)), 3)
        # Slots 1 (Heatranite) and 2 (Latiosite) are both Mega stones -> should not bring both
        self.assertFalse("1" in digits and "2" in digits)

    def test_heuristic_prefers_super_effective_mega_attack_and_avoids_immunity(self) -> None:
        state = BattleState(format_id="gen9championsbssregmd")
        state.ingest_line("|turn|1")
        state.ingest_line("|switch|p1a: Heatran|Heatran, L50, M|100/100")
        state.ingest_line("|switch|p2a: Garchomp|Garchomp, L50, M|100/100")

        req = parse_request(_sample_active_request(can_mega=True))
        agent = HeuristicAgent(seed=1)
        agent.reset("p1")
        action = agent.choose_action(state, req)
        # Ice Beam (slot 3) is 4x effective against Garchomp, and Mega should be triggered
        self.assertEqual(action, "move 3 mega")

    def test_random_agent_produces_valid_choices(self) -> None:
        state = BattleState(format_id="gen9championsbssregmd")
        req_tp = parse_request(_sample_team_preview_request())
        agent = RandomAgent(seed=7)
        agent.reset("p1")
        tp = agent.choose_team_preview(state, req_tp)
        self.assertTrue(tp.startswith("team "))
        self.assertEqual(len(tp.split()[1]), 3)

        req_act = parse_request(_sample_active_request(can_mega=True))
        act = agent.choose_action(state, req_act)
        self.assertIn(act, extract_legal_actions(req_act))

    def test_belief_tracker_fallback_types(self) -> None:
        tracker = OpponentBeliefTracker()
        self.assertEqual(tracker.get_types("Heatran-Mega"), ["Fire", "Steel"])
        self.assertEqual(tracker.get_types("Garchomp"), ["Dragon", "Ground"])
        self.assertEqual(tracker.get_types("Garchomp-Mega-Z"), ["Dragon"])

    def test_detect_reg_md_format_id(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp) / "config"
            cfg_dir.mkdir(parents=True)
            (cfg_dir / "formats.ts").write_text(
                'export const Formats = [\n'
                '  { name: "[Gen 9 Champions] VGC 2026 Reg M-D" },\n'
                '  { name: "[Gen 9 Champions] BSS Reg M-D" },\n'
                '];\n',
                encoding="utf-8",
            )
            fmt = detect_reg_md_format_id(tmp)
            self.assertEqual(fmt, "gen9championsbssregmd")


if __name__ == "__main__":
    unittest.main()
