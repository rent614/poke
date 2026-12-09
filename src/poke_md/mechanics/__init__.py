"""Core game mechanics for Pokemon Champions Regulation M-D Singles."""

from __future__ import annotations

from .sp import (
    MAX_SP_PER_STAT,
    MAX_TOTAL_SP,
    NATURE_MODIFIERS,
    SHOWDOWN_STAT_LABELS,
    STATS,
    calc_lv50_stat,
    calc_lv50_stats,
    ev_to_sp,
    sp_spread_to_ev_dict,
    sp_to_ev,
    validate_sp_spread,
)
from .team import (
    PokemonSet,
    Team,
    base_species,
    load_meta_pool,
    load_species_pools,
    save_team_paste,
)
from .type_chart import TYPE_CHART, TYPES, normalize_type, type_effectiveness

__all__ = [
    "MAX_SP_PER_STAT",
    "MAX_TOTAL_SP",
    "NATURE_MODIFIERS",
    "SHOWDOWN_STAT_LABELS",
    "STATS",
    "TYPES",
    "TYPE_CHART",
    "PokemonSet",
    "Team",
    "base_species",
    "calc_lv50_stat",
    "calc_lv50_stats",
    "ev_to_sp",
    "load_meta_pool",
    "load_species_pools",
    "normalize_type",
    "save_team_paste",
    "sp_spread_to_ev_dict",
    "sp_to_ev",
    "type_effectiveness",
    "validate_sp_spread",
]
