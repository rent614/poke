"""Unit tests for EvolutionaryTeamBuilder, constraints, and checkpoint/resume."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from poke_md.eval.runner import MatchupStats
from poke_md.eval.teambuilder import EvolutionaryTeamBuilder
from poke_md.mechanics.team import Team, load_meta_pool


def _mock_matchup_evaluator(team1: Team, team2: Team, seed: int) -> MatchupStats:
    """Fast deterministic mock evaluator rewarding teams with Heatran / Archaludon / Latios."""
    favored = {"Heatran", "Archaludon", "Latios", "Garchomp", "Primarina", "Dondozo"}
    score = sum(1 for p in team1.pokemon if p.species.split("-")[0] in favored)
    wins = min(4, max(0, score - 1))
    losses = 4 - wins
    return MatchupStats(
        team1_name=team1.name,
        team2_name=team2.name,
        games=4,
        p1_wins=wins,
        p2_wins=losses,
        ties=0,
        errors=0,
        avg_turns=11.5,
    )


class TestEvolutionaryTeamBuilder(unittest.TestCase):
    def setUp(self) -> None:
        self.meta_path = Path(__file__).resolve().parents[1] / "data" / "reg_md_meta_pool.json"

    def test_evolution_and_checkpoint_resume(self) -> None:
        if not self.meta_path.exists():
            self.skipTest("data/reg_md_meta_pool.json not created yet")

        candidate_sets, benchmark_teams = load_meta_pool(self.meta_path)
        self.assertGreaterEqual(len(candidate_sets), 12)
        self.assertGreaterEqual(len(benchmark_teams), 2)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "tb_checkpoint.json"
            builder = EvolutionaryTeamBuilder(
                bridge=None,
                candidate_sets=candidate_sets,
                benchmark_teams=benchmark_teams,
                population_size=6,
                games_per_benchmark=4,
                seed=123,
                matchup_evaluator=_mock_matchup_evaluator,
            )
            gen2_results = builder.run(generations=2, checkpoint_path=ckpt, verbose=False)
            self.assertTrue(ckpt.exists())
            self.assertEqual(len(gen2_results), 6)
            self.assertEqual(len(builder.history), 2)

            # Every evolved team must be strictly valid under Regulation M-D rules
            for item in gen2_results:
                errs = item.team.validate_reg_md()
                self.assertEqual(errs, [], f"Invalid team {item.team.name}: {errs}")
                mega_cnt = sum(1 for p in item.team.pokemon if p.is_mega_stone_holder())
                self.assertLessEqual(mega_cnt, 1)

            # Resume from checkpoint for 2 more generations
            builder_resumed = EvolutionaryTeamBuilder(
                bridge=None,
                candidate_sets=candidate_sets,
                benchmark_teams=benchmark_teams,
                population_size=6,
                games_per_benchmark=4,
                seed=123,
                matchup_evaluator=_mock_matchup_evaluator,
            )
            gen4_results = builder_resumed.run(generations=4, checkpoint_path=ckpt, verbose=False)
            self.assertEqual(len(builder_resumed.history), 4)
            self.assertGreaterEqual(gen4_results[0].fitness, gen2_results[0].fitness - 1e-6)
            self.assertGreater(builder_resumed.total_set_trials, 0)
            top_sets = builder_resumed.top_performing_sets(min_trials=1, top_k=5)
            self.assertGreater(len(top_sets), 0)
            self.assertIn("mean_fitness", top_sets[0])

    def test_full_dex_pool_ucb_discovery(self) -> None:
        full_path = Path(__file__).resolve().parents[1] / "data" / "reg_md_full_dex_pool.json"
        if not full_path.exists():
            self.skipTest("data/reg_md_full_dex_pool.json not generated yet")

        candidate_sets, benchmark_teams = load_meta_pool(full_path)
        self.assertGreaterEqual(len(candidate_sets), 300)
        self.assertGreaterEqual(len(benchmark_teams), 8)
        for bteam in benchmark_teams:
            self.assertEqual(bteam.validate_reg_md(), [], f"Invalid benchmark {bteam.name}")

        builder = EvolutionaryTeamBuilder(
            bridge=None,
            candidate_sets=candidate_sets,
            benchmark_teams=benchmark_teams[:4],
            population_size=6,
            games_per_benchmark=2,
            sampling_mode="ucb",
            seed=99,
            matchup_evaluator=_mock_matchup_evaluator,
        )
        res = builder.run(generations=2, verbose=False)
        self.assertEqual(len(res), 6)
        for item in res:
            self.assertEqual(item.team.validate_reg_md(), [])
        self.assertGreater(len(builder.top_performing_sets(min_trials=1, top_k=10)), 0)


if __name__ == "__main__":
    unittest.main()
