"""Tests for Phase 3 replay/self-play datasets and the Phase 4 ranked advisor."""

from __future__ import annotations

import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from poke_md.advisor import RankedMatchAdvisor, format_preview_report, format_turn_report
from poke_md.agents.base import BattleAgent
from poke_md.agents.heuristic_agent import HeuristicAgent
from poke_md.mechanics.team import PokemonSet, Team
from poke_md.rl import replay_dataset as rd
from poke_md.rl.encoder import (
    BATTLE_OBS_DIM,
    NUM_BATTLE_ACTIONS,
    PREVIEW_OBS_DIM,
    StateEncoder,
    index_to_action,
    index_to_preview,
    preview_to_index,
)
from poke_md.showdown.bridge import BattleResult
from poke_md.showdown.protocol import BattleState, parse_request


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
def _mon(ident: str, details: str, cond: str, active: bool, moves: list, ability: str, item: str) -> dict:
    return {
        "ident": ident, "details": details, "condition": cond, "active": active,
        "stats": {"atk": 120, "def": 120, "spa": 120, "spd": 120, "spe": 120},
        "moves": moves, "baseAbility": ability, "item": item,
    }


def _preview_request() -> dict:
    return {
        "rqid": 1, "teamPreview": True, "maxTeamSize": 3,
        "side": {"name": "P1", "id": "p1", "pokemon": [
            _mon("p1: Heatran", "Heatran, L50", "198/198", False, ["magmastorm", "earthpower", "flashcannon", "stealthrock"], "flashfire", "heatranite"),
            _mon("p1: Latios", "Latios, L50", "155/155", False, ["dracometeor", "lusterpurge", "icebeam", "flipturn"], "levitate", "latiosite"),
            _mon("p1: Garchomp", "Garchomp, L50", "183/183", False, ["earthquake", "scaleshot", "stealthrock", "swordsdance"], "roughskin", "focussash"),
            _mon("p1: Primarina", "Primarina, L50", "187/187", False, ["moonblast", "sparklingaria", "icebeam", "flipturn"], "torrent", "assaultvest"),
            _mon("p1: Archaludon", "Archaludon, L50", "197/197", False, ["bodypress", "flashcannon", "dracometeor", "stealthrock"], "stamina", "leftovers"),
            _mon("p1: Dondozo", "Dondozo, L50", "257/257", False, ["wavecrash", "yawn", "protect", "rest"], "unaware", "rockyhelmet"),
        ]},
    }


def _active_request() -> dict:
    return {
        "rqid": 2,
        "active": [{"canMegaEvo": True, "moves": [
            {"move": "Magma Storm", "id": "magmastorm", "pp": 8, "maxpp": 8, "target": "normal", "disabled": False},
            {"move": "Earth Power", "id": "earthpower", "pp": 16, "maxpp": 16, "target": "normal", "disabled": False},
            {"move": "Flash Cannon", "id": "flashcannon", "pp": 16, "maxpp": 16, "target": "normal", "disabled": False},
            {"move": "Stealth Rock", "id": "stealthrock", "pp": 32, "maxpp": 32, "target": "foeSide", "disabled": False},
        ]}],
        "side": {"name": "P1", "id": "p1", "pokemon": [
            _mon("p1: Heatran", "Heatran, L50", "198/198", True, ["magmastorm", "earthpower", "flashcannon", "stealthrock"], "flashfire", "heatranite"),
            _mon("p1: Latios", "Latios, L50", "155/155", False, ["dracometeor", "lusterpurge", "icebeam", "flipturn"], "levitate", "latiosite"),
            _mon("p1: Garchomp", "Garchomp, L50", "183/183", False, ["earthquake", "scaleshot", "stealthrock", "swordsdance"], "roughskin", "focussash"),
        ]},
    }


def _preview_state() -> BattleState:
    state = BattleState(format_id="gen9championsbssregmd")
    for ln in [
        "|player|p1|P1|", "|player|p2|P2|", "|teampreview|3",
        "|poke|p2|Kingambit, L50|", "|poke|p2|Archaludon, L50|", "|poke|p2|Gholdengo, L50|",
        "|poke|p2|Dragonite, L50|", "|poke|p2|Rotom-Wash, L50|", "|poke|p2|Mimikyu, L50|",
    ]:
        state.ingest_line(ln)
    return state


def _battle_state() -> BattleState:
    state = _preview_state()
    for ln in [
        "|start",
        "|switch|p1a: Heatran|Heatran, L50|198/198",
        "|switch|p2a: Kingambit|Kingambit, L50|100/100",
        "|turn|1",
    ]:
        state.ingest_line(ln)
    return state


# A realistic 6->3 Champions Reg M-D log with nicknames, Mega Evolution on both sides,
# hazards, a voluntary switch on each side and several forced replacements.
SAMPLE_LOG = """\
|j|☆Alice
|j|☆Bob
|t:|1765000000
|gametype|singles
|player|p1|Alice|265|1500
|player|p2|Bob|266|1480
|teamsize|p1|6
|teamsize|p2|6
|gen|9
|tier|[Gen 9 Champions] BSS Reg M-D
|rated|
|rule|Species Clause: Limit one of each Pokémon
|clearpoke
|poke|p1|Heatran, L50, M|
|poke|p1|Latios, L50, M|
|poke|p1|Garchomp, L50, F|
|poke|p1|Primarina, L50, F|
|poke|p1|Archaludon, L50, M|
|poke|p1|Dondozo, L50, M|
|poke|p2|Mawile, L50, F|
|poke|p2|Latias, L50, F|
|poke|p2|Hippowdon, L50, F|
|poke|p2|Greninja, L50, M|
|poke|p2|Dragonite, L50, M|
|poke|p2|Kingambit, L50, M|
|teampreview|3
|
|t:|1765000030
|start
|switch|p1a: Garchomp|Garchomp, L50, F|100/100
|switch|p2a: Hippo|Hippowdon, L50, F|100/100
|-weather|Sandstorm|[from] ability: Sand Stream|[of] p2a: Hippo
|turn|1
|
|move|p1a: Garchomp|Stealth Rock|p2a: Hippo
|-sidestart|p2: Bob|move: Stealth Rock
|move|p2a: Hippo|Stealth Rock|p1a: Garchomp
|-sidestart|p1: Alice|move: Stealth Rock
|
|-weather|Sandstorm|[upkeep]
|upkeep
|turn|2
|
|switch|p1a: Latios|Latios, L50, M|100/100
|-damage|p1a: Latios|88/100|[from] Stealth Rock
|move|p2a: Hippo|Earthquake|p1a: Latios
|-immune|p1a: Latios|[from] ability: Levitate
|
|-weather|Sandstorm|[upkeep]
|-damage|p1a: Latios|82/100|[from] Sandstorm
|upkeep
|turn|3
|
|detailschange|p1a: Latios|Latios-Mega, L50, M
|-mega|p1a: Latios|Latios|Latiosite
|move|p1a: Latios|Draco Meteor|p2a: Hippo
|-damage|p2a: Hippo|30/100
|-unboost|p1a: Latios|spa|2
|move|p2a: Hippo|Slack Off|p2a: Hippo
|-heal|p2a: Hippo|80/100
|
|upkeep
|turn|4
|
|switch|p2a: Mawile|Mawile, L50, F|100/100
|-damage|p2a: Mawile|88/100|[from] Stealth Rock
|move|p1a: Latios|Psyshock|p2a: Mawile
|-resisted|p2a: Mawile
|-damage|p2a: Mawile|70/100
|
|upkeep
|turn|5
|
|detailschange|p2a: Mawile|Mawile-Mega, L50, F
|-mega|p2a: Mawile|Mawile|Mawilite
|move|p1a: Latios|Draco Meteor|p2a: Mawile
|-immune|p2a: Mawile
|move|p2a: Mawile|Play Rough|p1a: Latios
|-supereffective|p1a: Latios
|-damage|p1a: Latios|0 fnt
|faint|p1a: Latios
|
|upkeep
|switch|p1a: Heatran|Heatran, L50, M|100/100
|-damage|p1a: Heatran|88/100|[from] Stealth Rock
|turn|6
|
|move|p1a: Heatran|Magma Storm|p2a: Mawile
|-supereffective|p2a: Mawile
|-damage|p2a: Mawile|0 fnt
|faint|p2a: Mawile
|this is a malformed line without a leading pipe
|move|p2a: Ghost|
|-damage|
|
|upkeep
|switch|p2a: Greninja|Greninja, L50, M|100/100
|-damage|p2a: Greninja|88/100|[from] Stealth Rock
|turn|7
|
|move|p2a: Greninja|Hydro Pump|p1a: Heatran
|-supereffective|p1a: Heatran
|-damage|p1a: Heatran|0 fnt
|faint|p1a: Heatran
|
|upkeep
|switch|p1a: Garchomp|Garchomp, L50, F|100/100
|-damage|p1a: Garchomp|88/100|[from] Stealth Rock
|turn|8
|
|move|p1a: Garchomp|Earthquake|p2a: Greninja
|-damage|p2a: Greninja|0 fnt
|faint|p2a: Greninja
|
|upkeep
|switch|p2a: Hippo|Hippowdon, L50, F|80/100
|-damage|p2a: Hippo|68/100|[from] Stealth Rock
|turn|9
|
|move|p1a: Garchomp|Earthquake|p2a: Hippo
|-supereffective|p2a: Hippo
|-damage|p2a: Hippo|0 fnt
|faint|p2a: Hippo
|
|win|Alice
"""


def _pset(species, item, ability, moves, types) -> PokemonSet:
    return PokemonSet(species=species, item=item, ability=ability, moves=list(moves), types=list(types))


def _advisor_team() -> Team:
    return Team(name="Test", pokemon=[
        _pset("Heatran", "Heatranite", "Flash Fire", ["Magma Storm", "Earth Power", "Flash Cannon", "Protect"], ["Fire", "Steel"]),
        _pset("Latios", "Latiosite", "Levitate", ["Draco Meteor", "Psyshock", "Calm Mind", "Recover"], ["Dragon", "Psychic"]),
        _pset("Garchomp", "Focus Sash", "Rough Skin", ["Earthquake", "Scale Shot", "Stealth Rock", "Swords Dance"], ["Dragon", "Ground"]),
        _pset("Primarina", "Assault Vest", "Torrent", ["Surf", "Moonblast", "Ice Beam", "Flip Turn"], ["Water", "Fairy"]),
        _pset("Mawile", "Mawilite", "Intimidate", ["Play Rough", "Iron Head", "Sucker Punch", "Swords Dance"], ["Steel", "Fairy"]),
        _pset("Kingambit", "Black Glasses", "Supreme Overlord", ["Kowtow Cleave", "Sucker Punch", "Iron Head", "Swords Dance"], ["Dark", "Steel"]),
    ])


def _meta_sets() -> list:
    return [
        _pset("Archaludon", "Power Herb", "Sturdy", ["Electro Shot", "Draco Meteor", "Flash Cannon", "Body Press"], ["Steel", "Dragon"]),
        _pset("Archaludon", "Leftovers", "Stamina", ["Iron Defense", "Body Press", "Dragon Tail", "Thunder Wave"], ["Steel", "Dragon"]),
        _pset("Archaludon", "Assault Vest", "Stamina", ["Flash Cannon", "Draco Meteor", "Thunderbolt", "Dragon Tail"], ["Steel", "Dragon"]),
        _pset("Dragonite", "Choice Band", "Multiscale", ["Extreme Speed", "Outrage", "Earthquake", "Fire Punch"], ["Dragon", "Flying"]),
        _pset("Gholdengo", "Shuca Berry", "Good as Gold", ["Make It Rain", "Shadow Ball", "Nasty Plot", "Recover"], ["Steel", "Ghost"]),
    ]


# ---------------------------------------------------------------------------
# RecordingAgentWrapper / self-play
# ---------------------------------------------------------------------------
class RecordingAgentWrapperTest(unittest.TestCase):
    def setUp(self) -> None:
        self.encoder = StateEncoder()

    def test_records_preview_and_action_then_finalize(self) -> None:
        wrapper = rd.RecordingAgentWrapper(HeuristicAgent(seed=1), self.encoder)
        wrapper.reset("p1")
        cmd = wrapper.choose_team_preview(_preview_state(), parse_request(_preview_request()))
        self.assertGreaterEqual(preview_to_index(cmd), 0)

        req = parse_request(_active_request())
        action = wrapper.choose_action(_battle_state(), req)
        self.assertEqual(wrapper.num_pending, (1, 1))

        previews, steps = wrapper.finalize(1.0)
        self.assertEqual(len(previews), 1)
        self.assertEqual(len(steps), 1)
        self.assertEqual(len(previews[0].obs), PREVIEW_OBS_DIM)
        self.assertEqual(previews[0].action_idx, preview_to_index(cmd))
        self.assertEqual(previews[0].reward, 1.0)
        step = steps[0]
        self.assertEqual(len(step.obs), BATTLE_OBS_DIM)
        self.assertEqual(len(step.legal_mask), NUM_BATTLE_ACTIONS)
        self.assertTrue(step.legal_mask[step.action_idx])
        self.assertEqual(index_to_action(step.action_idx), action)
        self.assertEqual(step.turn, 1)
        self.assertEqual(wrapper.num_pending, (0, 0))  # buffer cleared

    def test_reset_clears_pending(self) -> None:
        wrapper = rd.RecordingAgentWrapper(HeuristicAgent(seed=1), self.encoder)
        wrapper.reset("p1")
        wrapper.choose_action(_battle_state(), parse_request(_active_request()))
        wrapper.reset("p2")
        self.assertEqual(wrapper.num_pending, (0, 0))
        self.assertEqual(wrapper.inner.side_id, "p2")

    def test_unmapped_action_not_recorded(self) -> None:
        class DefaultAgent(BattleAgent):
            def choose_team_preview(self, state, req):
                return "default"

            def choose_action(self, state, req):
                return "default"

        wrapper = rd.RecordingAgentWrapper(DefaultAgent(), self.encoder)
        wrapper.reset("p1")
        self.assertEqual(wrapper.choose_team_preview(_preview_state(), parse_request(_preview_request())), "default")
        self.assertEqual(wrapper.choose_action(_battle_state(), parse_request(_active_request())), "default")
        self.assertEqual(wrapper.num_pending, (0, 0))


class _FakeBridge:
    """Stand-in for ShowdownBridge: one preview + one action per side, fixed winner."""

    def __init__(self, winner_side):
        self.winner_side = winner_side
        self.packed_calls = 0

    def pack_team(self, team):
        self.packed_calls += 1
        return f"packed:{team.name}"

    def run_battle(self, team1, team2, agent1, agent2, seed=None, team1_packed=None, team2_packed=None, **kw):
        assert team1_packed and team2_packed
        for side_id, agent in (("p1", agent1), ("p2", agent2)):
            agent.reset(side_id)
            pre = _preview_request()
            pre["side"]["id"] = side_id
            agent.choose_team_preview(_preview_state(), parse_request(pre))
            act = _active_request()
            act["side"]["id"] = side_id
            agent.choose_action(_battle_state(), parse_request(act))
        return BattleResult(format_id="x", winner_side=self.winner_side, winner_name=None, turns=1, p1_remaining=1, p2_remaining=0)


class CollectSelfplayTest(unittest.TestCase):
    def test_rewards_and_jsonl_output(self) -> None:
        bridge = _FakeBridge("p1")
        teams = [_advisor_team(), Team(name="B", pokemon=_advisor_team().pokemon)]
        with tempfile.TemporaryDirectory() as tmp:
            previews, steps = rd.collect_selfplay_dataset(
                bridge, teams, lambda: HeuristicAgent(seed=0), StateEncoder(),
                n_games=4, num_workers=2, seed=7, output_dir=tmp,
            )
            self.assertEqual(bridge.packed_calls, 2)  # teams packed once
            self.assertEqual(len(previews), 8)
            self.assertEqual(len(steps), 8)
            self.assertEqual(sorted(p.reward for p in previews), [0.0] * 4 + [1.0] * 4)
            self.assertTrue(all(p.source == "selfplay" for p in previews))
            loaded_p = rd.load_preview_samples_jsonl(Path(tmp) / "preview_samples.jsonl")
            loaded_s = rd.load_battle_samples_jsonl(Path(tmp) / "battle_samples.jsonl")
            self.assertEqual(loaded_p, previews)
            self.assertEqual(loaded_s, steps)

    def test_tie_gives_half_reward(self) -> None:
        previews, steps = rd.collect_selfplay_dataset(
            _FakeBridge(None), [_advisor_team()], lambda: HeuristicAgent(seed=0), StateEncoder(), n_games=1, num_workers=1,
        )
        self.assertTrue(all(s.reward == 0.5 for s in steps))
        self.assertEqual(len(previews), 2)


# ---------------------------------------------------------------------------
# Public replay parsing
# ---------------------------------------------------------------------------
class ParsePublicReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.encoder = StateEncoder()
        cls.previews, cls.steps = rd.parse_public_replay_log(SAMPLE_LOG, cls.encoder)

    def test_preview_samples_infer_brought_three_and_lead(self) -> None:
        self.assertEqual(len(self.previews), 2)
        by_reward = {p.reward: p for p in self.previews}
        # Alice (p1, winner): Garchomp(3) lead, Latios(2), Heatran(1)
        self.assertEqual(index_to_preview(by_reward[1.0].action_idx), "team 312")
        # Bob (p2, loser): Hippowdon(3) lead, Mawile(1), Greninja(4)
        self.assertEqual(index_to_preview(by_reward[0.0].action_idx), "team 314")
        for p in self.previews:
            self.assertEqual(len(p.obs), PREVIEW_OBS_DIM)
            self.assertEqual(p.source, "showdown_replay")

    def test_battle_steps_both_sides(self) -> None:
        p1 = [(s.turn, index_to_action(s.action_idx)) for s in self.steps if s.reward == 1.0]
        p2 = [(s.turn, index_to_action(s.action_idx)) for s in self.steps if s.reward == 0.0]
        # p1 party order: Garchomp(1), Latios(2), Heatran(3)
        self.assertEqual(p1, [
            (1, "move 1"),          # Stealth Rock
            (2, "switch 2"),        # voluntary switch to Latios
            (3, "move 1 mega"),     # Mega Latios Draco Meteor
            (4, "move 2"),          # Psyshock
            (5, "move 1"),          # Draco Meteor
            (5, "switch 3"),        # forced: Heatran after Latios fainted
            (6, "move 1"),          # Magma Storm
            (7, "switch 1"),        # forced: Garchomp after Heatran fainted
            (8, "move 2"),          # Earthquake
            (9, "move 2"),          # Earthquake
        ])
        # p2 party order: Hippowdon(1), Mawile(2), Greninja(3)
        self.assertEqual(p2, [
            (1, "move 1"),          # Stealth Rock
            (2, "move 2"),          # Earthquake
            (3, "move 3"),          # Slack Off
            (4, "switch 2"),        # voluntary switch to Mawile
            (5, "move 1 mega"),     # Mega Mawile Play Rough
            (6, "switch 3"),        # forced: Greninja
            (7, "move 1"),          # Hydro Pump
            (8, "switch 1"),        # forced: Hippowdon back
        ])

    def test_obs_masks_and_mega_legality(self) -> None:
        for s in self.steps:
            self.assertEqual(len(s.obs), BATTLE_OBS_DIM)
            self.assertEqual(len(s.legal_mask), NUM_BATTLE_ACTIONS)
            self.assertTrue(s.legal_mask[s.action_idx])
        mega_steps = [s for s in self.steps if 4 <= s.action_idx <= 7]
        self.assertEqual(len(mega_steps), 2)
        # After p1 Mega Evolved on turn 3, no later p1 step may offer Mega.
        for s in self.steps:
            if s.reward == 1.0 and s.turn > 3:
                self.assertFalse(any(s.legal_mask[4:8]), f"turn {s.turn} still offers mega")
        # Forced switches have no move actions.
        forced = [s for s in self.steps if s.action_idx >= 8 and not any(s.legal_mask[:8])]
        self.assertEqual(len(forced), 4)

    def test_incomplete_or_garbage_logs_do_not_crash(self) -> None:
        no_result = SAMPLE_LOG.replace("|win|Alice\n", "")
        self.assertEqual(rd.parse_public_replay_log(no_result, self.encoder), ([], []))
        self.assertEqual(rd.parse_public_replay_log("", self.encoder), ([], []))
        garbage = "|switch|\n|move|p1a\n|-mega|p9a: X\n|turn|abc\n|poke|p1\n|win|Nobody\n"
        self.assertEqual(rd.parse_public_replay_log(garbage, self.encoder), ([], []))
        # Truncated after turn 3: only 2 brought known for p1 -> no p1 preview, steps still parsed.
        cut = SAMPLE_LOG.split("|turn|4")[0] + "|win|Alice\n"
        previews, steps = rd.parse_public_replay_log(cut, self.encoder)
        self.assertEqual(previews, [])
        self.assertGreater(len(steps), 0)

    def test_tie_rewards(self) -> None:
        tie = SAMPLE_LOG.replace("|win|Alice", "|tie")
        _, steps = rd.parse_public_replay_log(tie, self.encoder)
        self.assertTrue(steps)
        self.assertTrue(all(s.reward == 0.5 for s in steps))


class JsonlRoundTripTest(unittest.TestCase):
    def test_round_trip(self) -> None:
        previews, steps = rd.parse_public_replay_log(SAMPLE_LOG, StateEncoder())
        with tempfile.TemporaryDirectory() as tmp:
            pp = rd.save_samples_jsonl(previews, Path(tmp) / "sub" / "p.jsonl")
            sp = rd.save_samples_jsonl(steps, Path(tmp) / "s.jsonl")
            self.assertEqual(rd.load_preview_samples_jsonl(pp), previews)
            self.assertEqual(rd.load_battle_samples_jsonl(sp), steps)
            first = json.loads(sp.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(set(first), {"obs", "legal_mask", "action_idx", "reward", "turn", "source"})

    def test_from_dict_defaults(self) -> None:
        s = rd.BattleStepSample.from_dict({"obs": [1], "legal_mask": [1, 0], "action_idx": 0, "reward": 1})
        self.assertEqual((s.turn, s.source, s.legal_mask), (0, "selfplay", [True, False]))


class ReplayScraperTest(unittest.TestCase):
    @staticmethod
    def _resp(body: str):
        cm = mock.MagicMock()
        cm.__enter__.return_value.read.return_value = body.encode("utf-8")
        return cm

    def test_fetch_ids_paginates_and_validates(self) -> None:
        pages = [
            json.dumps([{"id": "gen9championsbssregmd-111"}, {"id": "../etc/passwd"}, {"id": "gen9championsbssregmd-222-abcpw"}]),
            json.dumps([]),
        ]
        with mock.patch.object(rd.urllib.request, "urlopen", side_effect=[self._resp(b) for b in pages]) as uo, \
                mock.patch.object(rd.time, "sleep"):
            ids = rd.fetch_showdown_replay_ids("gen9championsbssregmd", max_pages=3)
        self.assertEqual(ids, ["gen9championsbssregmd-111", "gen9championsbssregmd-222-abcpw"])
        req = uo.call_args_list[0][0][0]
        self.assertIn("format=gen9championsbssregmd", req.full_url)
        self.assertIn("poke-md", req.get_header("User-agent"))

    def test_network_error_returns_empty(self) -> None:
        with mock.patch.object(rd.urllib.request, "urlopen", side_effect=urllib.error.URLError("offline")):
            self.assertEqual(rd.fetch_showdown_replay_ids("x"), [])

    def test_bad_replay_id_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rd.fetch_showdown_replay_log("../../secret")

    def test_download_writes_logs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(rd, "fetch_showdown_replay_ids", return_value=["gen9x-1", "gen9x-2"]), \
                mock.patch.object(rd, "fetch_showdown_replay_log", side_effect=[SAMPLE_LOG, "|no result"]), \
                mock.patch.object(rd.time, "sleep"):
            paths = rd.download_public_replays("gen9x", tmp, max_replays=5)
            self.assertEqual([p.name for p in paths], ["gen9x-1.log"])
            previews, steps = rd.parse_public_replay_files(paths, StateEncoder())
            self.assertEqual(len(previews), 2)
            self.assertEqual(len(steps), 18)


# ---------------------------------------------------------------------------
# Ranked advisor
# ---------------------------------------------------------------------------
class RankedAdvisorPreviewTest(unittest.TestCase):
    def setUp(self) -> None:
        self.advisor = RankedMatchAdvisor(_advisor_team(), meta_sets=_meta_sets())
        self.opp = ["Kingambit", "Archaludon", "Gholdengo", "Dragonite", "Rotom-Wash", "Mimikyu"]

    def test_top_k_sorted_and_no_double_mega(self) -> None:
        recs = self.advisor.recommend_team_preview(self.opp, top_k=10)
        self.assertEqual(len(recs), 10)
        scores = [r.score for r in recs]
        self.assertEqual(scores, sorted(scores, reverse=True))
        species = [p.species for p in _advisor_team().pokemon]
        megas = {"Heatran", "Latios", "Mawile"}
        for r in recs:
            picks = [r.lead] + r.bench
            self.assertEqual(len(set(picks)), 3)
            self.assertLessEqual(r.mega_count, 1)
            self.assertLessEqual(len(megas & set(picks)), 1)
            self.assertGreaterEqual(preview_to_index(r.order_cmd), 0)
            self.assertEqual(species[int(r.order_cmd.split()[1][0]) - 1], r.lead)
            self.assertTrue(r.reasons)
        report = format_preview_report(recs[:3], self.opp)
        self.assertIn("#1", report)
        self.assertIn(recs[0].order_cmd, report)

    def test_steel_heavy_opponents_prefer_ground_or_fire(self) -> None:
        best = self.advisor.recommend_team_preview(["Kingambit", "Archaludon", "Gholdengo", "Heatran"], top_k=1)[0]
        picks = {best.lead, *best.bench}
        self.assertTrue(picks & {"Garchomp", "Heatran"})
        self.assertTrue(any("◎" in r for r in best.reasons))

    def test_neural_blend_can_promote_pick(self) -> None:
        heuristic_top = self.advisor.recommend_team_preview(self.opp, top_k=1)[0]
        target = "team 456"  # Primarina lead, Mawile + Kingambit
        self.assertNotEqual(heuristic_top.order_cmd, target)

        class Net:
            def preview_probabilities(self, state, req):
                assert req.team_preview and len(req.party) == 6
                probs = [1e-4] * 60
                probs[preview_to_index(target)] = 1.0
                return probs

        blended = RankedMatchAdvisor(_advisor_team(), meta_sets=_meta_sets(), neural_agent=Net(), neural_weight=1.0)
        self.assertEqual(blended.recommend_team_preview(self.opp, top_k=1)[0].order_cmd, target)


class RankedAdvisorTurnTest(unittest.TestCase):
    def setUp(self) -> None:
        self.advisor = RankedMatchAdvisor(_advisor_team(), meta_sets=_meta_sets())

    def test_super_effective_mega_move_and_belief(self) -> None:
        belief, recs = self.advisor.recommend_turn(
            own_active="Heatran", own_hp_frac=0.9,
            opp_active="Archaludon", opp_hp_frac=1.0,
            own_bench=[("Garchomp", 1.0), ("Primarina", 0.6)],
            opp_revealed_moves=["Body Press"], opp_revealed_item="Leftovers",
            can_mega=True, turn=3, top_k=3,
        )
        self.assertEqual(len(recs), 3)
        top = recs[0]
        self.assertEqual(top.action, "move 2 mega")  # Earth Power x2 vs Steel/Dragon + Mega
        self.assertIn("Earth Power", top.label)
        self.assertTrue(any("x2" in r for r in top.reasons))
        self.assertTrue(any("メガシンカ" in r for r in top.reasons))
        scores = [r.score for r in recs]
        self.assertEqual(scores, sorted(scores, reverse=True))

        self.assertEqual(belief.species, "Archaludon")
        self.assertEqual(belief.types, ["Steel", "Dragon"])
        self.assertEqual(belief.likely_item, "Leftovers")
        self.assertEqual(belief.likely_moves[0], ("Body Press", 1.0))
        predicted = [m for m, _ in belief.likely_moves]
        self.assertIn("Iron Defense", predicted)  # Leftovers set becomes the most likely

        report = format_turn_report(belief, recs, turn=3)
        self.assertIn("Body Press", report)
        self.assertIn("move 2 mega", report)

    def test_no_mega_when_unavailable_and_switch_labels(self) -> None:
        _, recs = self.advisor.recommend_turn(
            "Heatran", 0.5, "Archaludon", 1.0, own_bench=[("Garchomp", 1.0)],
            can_mega=False, top_k=20,
        )
        actions = [r.action for r in recs]
        self.assertFalse(any(a.endswith("mega") for a in actions))
        self.assertIn("switch 2", actions)
        sw = next(r for r in recs if r.action == "switch 2")
        self.assertIn("Garchomp", sw.label)

    def test_forced_switch_when_active_fainted(self) -> None:
        _, recs = self.advisor.recommend_turn(
            "Heatran", 0.0, "Primarina", 1.0,
            own_bench=[("Garchomp", 1.0), ("Latios", 0.0), ("Kingambit", 0.8)], top_k=5,
        )
        self.assertEqual({r.action for r in recs}, {"switch 2", "switch 4"})

    def test_unknown_own_species_raises(self) -> None:
        with self.assertRaises(KeyError):
            self.advisor.recommend_turn("Pikachu", 1.0, "Archaludon", 1.0)


if __name__ == "__main__":
    unittest.main()
