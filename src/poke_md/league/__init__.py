"""Open-ended league training: empirical meta generation, Nemesis hole-checks and Elo league."""

from __future__ import annotations

from .meta_generator import EmpiricalMetaGenerator
from .nemesis import NemesisFinder, WeaknessReport
from .ranked_league import HoldoutResult, LeagueEntry, RankedLeague, UniversalTeamOptimizer
from .sp_tuner import (
    SPOptimizer,
    SPTuningResult,
    SlotTuningDiff,
    build_gauntlet,
    collect_meta_speed_targets,
    generate_sp_candidates,
    min_sp_to_outspeed,
)

__all__ = [
    "EmpiricalMetaGenerator",
    "HoldoutResult",
    "LeagueEntry",
    "NemesisFinder",
    "RankedLeague",
    "SPOptimizer",
    "SPTuningResult",
    "SlotTuningDiff",
    "UniversalTeamOptimizer",
    "WeaknessReport",
    "build_gauntlet",
    "collect_meta_speed_targets",
    "generate_sp_candidates",
    "min_sp_to_outspeed",
]
