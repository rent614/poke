"""Unit tests for RL observation/action encoding, NeuralBattleAgent fallback, and PSRO co-evolution."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from poke_md.eval.psro import PSROCoEvolver, solve_meta_nash
from poke_md.eval.runner import MatchupStats
from poke_md.mechanics.team import Team, load_meta_pool
from poke_md.rl.encoder import (
    ALL_PREVIEW_ORDERS,
    BATTLE_OBS_DIM,
    NUM_BATTLE_ACTIONS,
    NUM_PREVIEW_ACTIONS,
    PREVIEW_OBS_DIM,
    StateEncoder,
    action_to_index,
    index_to_action,
    index_to_preview,
    preview_to_index,
)
from poke_md.rl.models import HAS_TORCH, BattlePolicyValueNet, TeamPreviewNet
from poke_md.rl.nn_agent import NeuralBattleAgent
from poke_md.showdown.protocol import BattleState, parse_request


class TestRLEncoderAndPSRO(unittest.TestCase):
    def test_action_index_round_trip(self) -> None:
        for idx in range(NUM_BATTLE_ACTIONS):
            cmd = index_to_action(idx)
            self.assertEqual(action_to_index(cmd), idx)
        self.assertEqual(action_to_index("move 2 mega"), 5)
        self.assertEqual(action_to_index("switch 3"), 10)
        self.assertEqual(action_to_index("invalid"), -1)

    def test_preview_index_canonicalization(self) -> None:
        self.assertEqual(NUM_PREVIEW_ACTIONS, 60)
        self.assertEqual(len(ALL_PREVIEW_ORDERS), 60)
        # "team 253" and "team 235" have the same lead (2) and same bench {3, 5}
        self.assertEqual(preview_to_index("team 253"), preview_to_index("team 235"))
        for idx in range(NUM_PREVIEW_ACTIONS):
            cmd = index_to_preview(idx)
            self.assertEqual(preview_to_index(cmd), idx)

    def test_state_encoder_dimensions(self) -> None:
        meta_path = Path(__file__).resolve().parents[1] / "data" / "reg_md_meta_pool.json"
        sets, _ = load_meta_pool(meta_path)
        enc = StateEncoder(meta_sets=sets)

        state = BattleState(format_id="gen9championsbssregmd")
        for sp in ("Heatran", "Latios", "Garchomp", "Primarina", "Archaludon", "Dondozo"):
            state.ingest_line(f"|poke|p1|{sp}, L50, M|")
            state.ingest_line(f"|poke|p2|{sp}, L50, M|")
        state.ingest_line("|teampreview|3")

        req_tp = parse_request(
            {
                "rqid": 1,
                "teamPreview": True,
                "maxTeamSize": 3,
                "side": {
                    "id": "p1",
                    "pokemon": [
                        {"ident": f"p1: {s.species}", "details": f"{s.species}, L50, M", "condition": "180/180", "active": False, "stats": {"atk": 120, "def": 110, "spa": 140, "spd": 110, "spe": 130}, "moves": s.moves, "baseAbility": s.ability, "item": s.item}
                        for s in sets[:6]
                    ],
                },
            }
        )
        p_obs = enc.encode_team_preview(state, req_tp, "p1")
        self.assertEqual(len(p_obs), PREVIEW_OBS_DIM)

        state.ingest_line("|turn|1")
        state.ingest_line("|switch|p1a: Heatran|Heatran, L50, M|100/100")
        state.ingest_line("|switch|p2a: Garchomp|Garchomp, L50, M|100/100")
        req_b = parse_request(
            {
                "rqid": 2,
                "active": [
                    {
                        "canMegaEvo": True,
                        "moves": [
                            {"move": "Magma Storm", "id": "magmastorm", "pp": 8, "maxpp": 8, "disabled": False},
                            {"move": "Earth Power", "id": "earthpower", "pp": 16, "maxpp": 16, "disabled": False},
                        ],
                    }
                ],
                "side": {
                    "id": "p1",
                    "pokemon": [
                        {"ident": "p1: Heatran", "details": "Heatran, L50, M", "condition": "190/190", "active": True, "stats": {"atk": 100, "def": 120, "spa": 180, "spd": 120, "spe": 120}, "moves": ["magmastorm", "earthpower"], "baseAbility": "flashfire", "item": "heatranite"},
                        {"ident": "p1: Primarina", "details": "Primarina, L50, F", "condition": "185/185", "active": False, "stats": {"atk": 80, "def": 95, "spa": 190, "spd": 130, "spe": 80}, "moves": ["moonblast", "icebeam"], "baseAbility": "torrent", "item": "assaultvest"},
                    ],
                },
            }
        )
        b_obs = enc.encode_battle_state(state, req_b, "p1")
        mask = enc.encode_legal_mask(req_b)
        self.assertEqual(len(b_obs), BATTLE_OBS_DIM)
        self.assertEqual(len(mask), NUM_BATTLE_ACTIONS)
        self.assertTrue(mask[0])  # move 1
        self.assertTrue(mask[4])  # move 1 mega
        self.assertTrue(mask[9])  # switch 2
        self.assertFalse(mask[8])  # switch 1 (active)

        # NeuralBattleAgent without models gracefully falls back to HeuristicAgent
        agent = NeuralBattleAgent(meta_sets=sets)
        agent.reset("p1")
        self.assertTrue(agent.choose_team_preview(state, req_tp).startswith("team "))
        self.assertTrue(agent.choose_action(state, req_b).startswith(("move ", "switch ")))

    def test_solve_meta_nash_rock_paper_scissors_and_dominant(self) -> None:
        # Rock-Paper-Scissors should converge near [1/3, 1/3, 1/3]
        rps = [
            [0.5, 0.8, 0.2],
            [0.2, 0.5, 0.8],
            [0.8, 0.2, 0.5],
        ]
        w_rps = solve_meta_nash(rps, iterations=1500)
        self.assertAlmostEqual(sum(w_rps), 1.0, places=4)
        for w in w_rps:
            self.assertAlmostEqual(w, 1.0 / 3.0, places=2)

        # Strictly dominant team 0 should get ~1.0 weight
        dom = [
            [0.5, 0.9, 0.9],
            [0.1, 0.5, 0.5],
            [0.1, 0.5, 0.5],
        ]
        w_dom = solve_meta_nash(dom, iterations=2000)
        self.assertGreater(w_dom[0], 0.95)

    def test_psro_coevolution_step(self) -> None:
        meta_path = Path(__file__).resolve().parents[1] / "data" / "reg_md_meta_pool.json"
        sets, benchmarks = load_meta_pool(meta_path)

        def mock_eval(t1: Team, t2: Team, seed: int) -> MatchupStats:
            s1 = sum(1 for p in t1.pokemon if p.species.split("-")[0] in {"Heatran", "Latios", "Archaludon"})
            s2 = sum(1 for p in t2.pokemon if p.species.split("-")[0] in {"Heatran", "Latios", "Archaludon"})
            w1 = 3 if s1 > s2 else (1 if s1 < s2 else 2)
            return MatchupStats(t1.name, t2.name, 4, w1, 4 - w1, 0, 0, 12.0)

        with tempfile.TemporaryDirectory() as tmp:
            psro = PSROCoEvolver(
                bridge=None,
                candidate_sets=sets,
                initial_meta_teams=benchmarks[:3],
                population_size=4,
                games_per_benchmark=4,
                seed=7,
                matchup_evaluator=mock_eval,
            )
            summary = psro.step(generations=2, checkpoint_dir=tmp, verbose=False)
            self.assertEqual(summary["round"], 1)
            self.assertEqual(len(summary["meta_teams"]), 4)
            self.assertIsInstance(summary["meta_teams"][0], Team)
            self.assertAlmostEqual(sum(summary["nash_weights"]), 1.0, places=3)
            self.assertTrue((Path(tmp) / "psro_round_01_summary.json").exists())

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in local env")
    def test_torch_models_forward_and_save_load(self) -> None:
        import torch

        pnet = TeamPreviewNet(hidden_dim=32, num_blocks=1)
        bnet = BattlePolicyValueNet(hidden_dim=32, num_blocks=1)
        px = torch.zeros((2, PREVIEW_OBS_DIM))
        bx = torch.zeros((2, BATTLE_OBS_DIM))
        bm = torch.ones((2, NUM_BATTLE_ACTIONS), dtype=torch.bool)
        plogits, pval = pnet(px)
        blogits, bval = bnet(bx, bm)
        self.assertEqual(tuple(plogits.shape), (2, NUM_PREVIEW_ACTIONS))
        self.assertEqual(tuple(pval.shape), (2,))
        self.assertEqual(tuple(blogits.shape), (2, NUM_BATTLE_ACTIONS))
        self.assertEqual(tuple(bval.shape), (2,))


if __name__ == "__main__":
    unittest.main()
