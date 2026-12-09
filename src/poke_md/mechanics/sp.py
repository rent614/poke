"""Champions Stat Point (SP) system and exact Level 50 stat math.

Champions replaces EVs with Stat Points: up to 32 SP per stat and 66 SP in total.
For Showdown interop, 1 SP maps to 4 EVs and every further SP adds 8 EVs
(32 SP == 252 EVs), which yields identical Lv50 stats.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

MAX_SP_PER_STAT = 32
MAX_TOTAL_SP = 66
MAX_EV_PER_STAT = 252

STATS = ("hp", "atk", "def", "spa", "spd", "spe")

SHOWDOWN_STAT_LABELS = {
    "hp": "HP",
    "atk": "Atk",
    "def": "Def",
    "spa": "SpA",
    "spd": "SpD",
    "spe": "Spe",
}

# nature -> (boosted stat, hindered stat); neutral natures map to (None, None).
NATURE_MODIFIERS: Dict[str, Tuple[Optional[str], Optional[str]]] = {
    "Hardy": (None, None),
    "Lonely": ("atk", "def"),
    "Brave": ("atk", "spe"),
    "Adamant": ("atk", "spa"),
    "Naughty": ("atk", "spd"),
    "Bold": ("def", "atk"),
    "Docile": (None, None),
    "Relaxed": ("def", "spe"),
    "Impish": ("def", "spa"),
    "Lax": ("def", "spd"),
    "Timid": ("spe", "atk"),
    "Hasty": ("spe", "def"),
    "Serious": (None, None),
    "Jolly": ("spe", "spa"),
    "Naive": ("spe", "spd"),
    "Modest": ("spa", "atk"),
    "Mild": ("spa", "def"),
    "Quiet": ("spa", "spe"),
    "Bashful": (None, None),
    "Rash": ("spa", "spd"),
    "Calm": ("spd", "atk"),
    "Gentle": ("spd", "def"),
    "Sassy": ("spd", "spe"),
    "Careful": ("spd", "spa"),
    "Quirky": (None, None),
}


def _check_int(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")


def sp_to_ev(sp: int) -> int:
    """Convert Champions SP (0..32) to the equivalent Showdown EV value."""
    _check_int(sp, "sp")
    if not 0 <= sp <= MAX_SP_PER_STAT:
        raise ValueError(f"sp must be in 0..{MAX_SP_PER_STAT}, got {sp}")
    if sp == 0:
        return 0
    return min(MAX_EV_PER_STAT, 4 + 8 * (sp - 1))


def ev_to_sp(ev: int) -> int:
    """Convert a Showdown EV value (0..252) to Champions SP (rounded down)."""
    _check_int(ev, "ev")
    if not 0 <= ev <= MAX_EV_PER_STAT:
        raise ValueError(f"ev must be in 0..{MAX_EV_PER_STAT}, got {ev}")
    if ev < 4:
        return 0
    return min(MAX_SP_PER_STAT, 1 + (ev - 4) // 8)


def validate_sp_spread(sp_spread: Dict[str, int]) -> list[str]:
    """Return validation errors for an SP spread (empty list when valid)."""
    errors: list[str] = []
    if not isinstance(sp_spread, dict):
        return [f"SP spread must be a dict, got {type(sp_spread).__name__}"]
    total = 0
    for key, value in sp_spread.items():
        if key not in STATS:
            errors.append(f"Unknown stat key '{key}' (expected one of {', '.join(STATS)})")
            continue
        if isinstance(value, bool) or not isinstance(value, int):
            errors.append(f"SP for {key} must be an int, got {value!r}")
            continue
        if value < 0 or value > MAX_SP_PER_STAT:
            errors.append(f"SP for {key} is {value}; must be in 0..{MAX_SP_PER_STAT}")
        total += value
    if total > MAX_TOTAL_SP:
        errors.append(f"Total SP is {total}; must be <= {MAX_TOTAL_SP}")
    return errors


def sp_spread_to_ev_dict(sp_spread: Dict[str, int]) -> Dict[str, int]:
    """Convert an SP spread to a full EV dict (all six stats present)."""
    return {stat: sp_to_ev(int(sp_spread.get(stat, 0))) for stat in STATS}


def calc_lv50_stat(
    stat_name: str,
    base: int,
    sp: int,
    nature: str = "Hardy",
    iv: int = 31,
) -> int:
    """Exact Level 50 stat using the standard formula with ``ev = sp_to_ev(sp)``."""
    if stat_name not in STATS:
        raise ValueError(f"Unknown stat '{stat_name}'")
    ev = sp_to_ev(sp)
    core = ((2 * base + iv + ev // 4) * 50) // 100
    if stat_name == "hp":
        return core + 60
    raw = core + 5
    nature_key = (nature or "Hardy").strip().title()
    if nature_key not in NATURE_MODIFIERS:
        raise ValueError(f"Unknown nature '{nature}'")
    boosted, hindered = NATURE_MODIFIERS[nature_key]
    if stat_name == boosted:
        return raw * 11 // 10
    if stat_name == hindered:
        return raw * 9 // 10
    return raw


def calc_lv50_stats(
    base_stats: Dict[str, int],
    sp_spread: Dict[str, int],
    nature: str = "Hardy",
    ivs: Optional[Dict[str, int]] = None,
) -> Dict[str, int]:
    """Compute all six Lv50 stats."""
    ivs = ivs or {}
    return {
        stat: calc_lv50_stat(
            stat,
            int(base_stats[stat]),
            int(sp_spread.get(stat, 0)),
            nature,
            int(ivs.get(stat, 31)),
        )
        for stat in STATS
    }
