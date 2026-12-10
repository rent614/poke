"""Gen 9 type chart and ability-aware type effectiveness."""

from __future__ import annotations

import re
from typing import Dict, Optional, Sequence

TYPES: tuple[str, ...] = (
    "Normal", "Fire", "Water", "Electric", "Grass", "Ice",
    "Fighting", "Poison", "Ground", "Flying", "Psychic", "Bug",
    "Rock", "Ghost", "Dragon", "Dark", "Steel", "Fairy",
)

# Only non-neutral matchups; everything else is 1.0.
_NON_NEUTRAL: Dict[str, Dict[str, float]] = {
    "Normal": {"Rock": 0.5, "Ghost": 0.0, "Steel": 0.5},
    "Fire": {"Fire": 0.5, "Water": 0.5, "Grass": 2.0, "Ice": 2.0, "Bug": 2.0,
             "Rock": 0.5, "Dragon": 0.5, "Steel": 2.0},
    "Water": {"Fire": 2.0, "Water": 0.5, "Grass": 0.5, "Ground": 2.0, "Rock": 2.0,
              "Dragon": 0.5},
    "Electric": {"Water": 2.0, "Electric": 0.5, "Grass": 0.5, "Ground": 0.0,
                 "Flying": 2.0, "Dragon": 0.5},
    "Grass": {"Fire": 0.5, "Water": 2.0, "Grass": 0.5, "Poison": 0.5, "Ground": 2.0,
              "Flying": 0.5, "Bug": 0.5, "Rock": 2.0, "Dragon": 0.5, "Steel": 0.5},
    "Ice": {"Fire": 0.5, "Water": 0.5, "Grass": 2.0, "Ice": 0.5, "Ground": 2.0,
            "Flying": 2.0, "Dragon": 2.0, "Steel": 0.5},
    "Fighting": {"Normal": 2.0, "Ice": 2.0, "Poison": 0.5, "Flying": 0.5,
                 "Psychic": 0.5, "Bug": 0.5, "Rock": 2.0, "Ghost": 0.0, "Dark": 2.0,
                 "Steel": 2.0, "Fairy": 0.5},
    "Poison": {"Grass": 2.0, "Poison": 0.5, "Ground": 0.5, "Rock": 0.5, "Ghost": 0.5,
               "Steel": 0.0, "Fairy": 2.0},
    "Ground": {"Fire": 2.0, "Electric": 2.0, "Grass": 0.5, "Poison": 2.0,
               "Flying": 0.0, "Bug": 0.5, "Rock": 2.0, "Steel": 2.0},
    "Flying": {"Electric": 0.5, "Grass": 2.0, "Fighting": 2.0, "Bug": 2.0,
               "Rock": 0.5, "Steel": 0.5},
    "Psychic": {"Fighting": 2.0, "Poison": 2.0, "Psychic": 0.5, "Dark": 0.0,
                "Steel": 0.5},
    "Bug": {"Fire": 0.5, "Grass": 2.0, "Fighting": 0.5, "Poison": 0.5, "Flying": 0.5,
            "Psychic": 2.0, "Ghost": 0.5, "Dark": 2.0, "Steel": 0.5, "Fairy": 0.5},
    "Rock": {"Fire": 2.0, "Ice": 2.0, "Fighting": 0.5, "Ground": 0.5, "Flying": 2.0,
             "Bug": 2.0, "Steel": 0.5},
    "Ghost": {"Normal": 0.0, "Psychic": 2.0, "Ghost": 2.0, "Dark": 0.5},
    "Dragon": {"Dragon": 2.0, "Steel": 0.5, "Fairy": 0.0},
    "Dark": {"Fighting": 0.5, "Psychic": 2.0, "Ghost": 2.0, "Dark": 0.5, "Fairy": 0.5},
    "Steel": {"Fire": 0.5, "Water": 0.5, "Electric": 0.5, "Ice": 2.0, "Rock": 2.0,
              "Steel": 0.5, "Fairy": 2.0},
    "Fairy": {"Fire": 0.5, "Fighting": 2.0, "Poison": 0.5, "Dragon": 2.0, "Dark": 2.0,
              "Steel": 0.5},
}

TYPE_CHART: Dict[str, Dict[str, float]] = {
    atk: {dfn: _NON_NEUTRAL[atk].get(dfn, 1.0) for dfn in TYPES} for atk in TYPES
}

_TYPE_LOOKUP = {t.lower(): t for t in TYPES}

# ability ID (Showdown style, e.g. "flashfire") -> move types it makes the holder immune to
_IMMUNITY_ABILITIES: Dict[str, tuple[str, ...]] = {
    "levitate": ("Ground",),
    "eelevate": ("Ground",),  # Champions: Mega Eelektross, ungrounded like Levitate
    "eartheater": ("Ground",),
    "flashfire": ("Fire",),
    "wellbakedbody": ("Fire",),
    "waterabsorb": ("Water",),
    "stormdrain": ("Water",),
    "dryskin": ("Water",),
    "voltabsorb": ("Electric",),
    "lightningrod": ("Electric",),
    "motordrive": ("Electric",),
    "sapsipper": ("Grass",),
}

# ability ID -> {move type: damage multiplier}
_DAMAGE_MOD_ABILITIES: Dict[str, Dict[str, float]] = {
    "thickfat": {"Fire": 0.5, "Ice": 0.5},
    "heatproof": {"Fire": 0.5},
    "purifyingsalt": {"Ghost": 0.5},
    "dryskin": {"Fire": 1.25},
}

# Attacker abilities that let Normal / Fighting moves hit Ghost types
_GHOST_BYPASS_ABILITIES = frozenset({"scrappy", "mindseye"})
_ID_RE = re.compile(r"[^a-z0-9]+")


def normalize_type(type_name: str) -> str:
    """Return the canonical Title Case type name (case-insensitive)."""
    key = str(type_name).strip().lower()
    if key not in _TYPE_LOOKUP:
        raise ValueError(f"Unknown type '{type_name}'")
    return _TYPE_LOOKUP[key]


def _normalize_ability(ability: Optional[str]) -> str:
    """Showdown ID form: "Flash Fire", "flash_fire" and "flashfire" all map to "flashfire"."""
    if not ability:
        return ""
    return _ID_RE.sub("", str(ability).lower())


def type_effectiveness(
    move_type: str,
    defender_types: Sequence[str],
    defender_ability: Optional[str] = None,
    attacker_ability: Optional[str] = None,
) -> float:
    """Effective damage multiplier of ``move_type`` against a defender.

    Includes common defensive abilities: type immunities (Levitate, Flash Fire,
    Water Absorb, ...), damage modifiers (Thick Fat, Heatproof, Purifying Salt,
    Dry Skin's Fire weakness) and Wonder Guard (only super-effective hits land).
    ``attacker_ability`` Scrappy / Mind's Eye lets Normal and Fighting moves hit Ghost.
    """
    atk = normalize_type(move_type)
    if isinstance(defender_types, str):
        defender_types = [defender_types]
    multiplier = 1.0
    seen: set[str] = set()
    ghost_bypass = (
        attacker_ability is not None
        and atk in ("Normal", "Fighting")
        and _normalize_ability(attacker_ability) in _GHOST_BYPASS_ABILITIES
    )
    for dtype in defender_types:
        if not dtype:
            continue
        dfn = normalize_type(dtype)
        if dfn in seen:
            continue
        seen.add(dfn)
        if ghost_bypass and dfn == "Ghost":
            continue
        multiplier *= TYPE_CHART[atk][dfn]

    ability = _normalize_ability(defender_ability)
    if not ability:
        return multiplier
    if atk in _IMMUNITY_ABILITIES.get(ability, ()):
        return 0.0
    if ability == "wonderguard" and multiplier <= 1.0:
        return 0.0
    multiplier *= _DAMAGE_MOD_ABILITIES.get(ability, {}).get(atk, 1.0)
    return multiplier
