"""2-ply Simultaneous Tactical Search Agent for Pokemon Champions Reg M-D Singles.

Major upgrades over 1-ply ExpectimaxAgent:
1. Exact Level-50 opponent stat estimation (fixes ~25-30 pt Speed underestimation).
2. Full Champions mechanics in damage/turn simulation:
   - Weather (Sun / Rain / Sand / Snow) & Terrain (Grassy / Electric / Psychic / Misty)
   - Screens (Reflect / Light Screen / Aurora Veil) & Tailwind & Trick Room
   - Key abilities: Multiscale, Unaware, Disguise, Sturdy, Fluffy, Thick Fat,
     Filter/Solid Rock, Tinted Lens, Technician, Huge/Pure Power, Tough Claws,
     Sheer Force, Adaptability, Dragon's Maw, Transistor, Intimidate
   - Recoil, Drain, Stat-drop nukes (Draco Meteor / Make It Rain / Close Combat),
     Grassy Glide +1 priority, Psychic Terrain priority blocking, Sucker Punch vs Status.
3. 2-ply simultaneous game-matrix evaluation over:
   - Our legal moves (including Mega), setup, recovery, status, pivot, AND voluntary switches
   - Opponent's plausible attacks + best defensive switch-in + recovery/setup
   - Unified 3v3 board evaluation (alive count, matchup-weighted HP, Turn-2 continuation,
     setup sweep payoff, win-condition preservation, hazards, status).
4. Joint 6->3 Team Preview scoring all 20 trios x 3 leads for joint coverage over all
   6 opposing species, defensive synergy, and optimal lead matchup.
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Sequence

from poke_md.agents.base import BattleAgent
from poke_md.agents.belief import MoveInfo, OpponentBeliefTracker, SpeciesBelief, expected_hits, lookup_move_info
from poke_md.agents.heuristic_agent import _boost_multiplier
from poke_md.mechanics.champions_dex import MegaFormInfo, get_champions_dex, infer_mega_lv50_stats
from poke_md.mechanics.champions_dex import to_id as _nid
from poke_md.mechanics.sp import calc_lv50_stat
from poke_md.mechanics.type_chart import type_effectiveness
from poke_md.showdown.protocol import (
    BattleState,
    MoveOption,
    ObservedPokemon,
    OwnPokemonSlot,
    RequestState,
    SideState,
    extract_legal_actions,
    normalize_id,
)

if TYPE_CHECKING:
    from poke_md.mechanics.team import PokemonSet

# Exact setup move stat deltas (stat -> stages)
_SETUP_DELTAS: dict[str, dict[str, int]] = {
    "swordsdance": {"atk": 2},
    "nastyplot": {"spa": 2},
    "dragondance": {"atk": 1, "spe": 1},
    "calmmind": {"spa": 1, "spd": 1},
    "bulkup": {"atk": 1, "def": 1},
    "quiverdance": {"spa": 1, "spd": 1, "spe": 1},
    "shellsmash": {"atk": 2, "spa": 2, "spe": 2, "def": -1, "spd": -1},
    "shiftgear": {"atk": 1, "spe": 2},
    "agility": {"spe": 2},
    "rockpolish": {"spe": 2},
    "autotomize": {"spe": 2},
    "coil": {"atk": 1, "def": 1},
    "curse": {"atk": 1, "def": 1, "spe": -1},
    "irondefense": {"def": 2},
    "amnesia": {"spd": 2},
    "bellydrum": {"atk": 6},
    "tidyup": {"atk": 1, "spe": 1},
    "tailglow": {"spa": 3},
    "workup": {"atk": 1, "spa": 1},
    "victorydance": {"atk": 1, "def": 1, "spe": 1},
}

_RECOIL_FRAC: dict[str, float] = {
    "flareblitz": 0.33,
    "woodhammer": 0.33,
    "wavecrash": 0.33,
    "bravebird": 0.33,
    "doubleedge": 0.33,
    "volttackle": 0.33,
    "wildcharge": 0.25,
    "takedown": 0.25,
    "headsmash": 0.50,
    "headcharge": 0.25,
}

_DRAIN_FRAC: dict[str, float] = {
    "drainpunch": 0.50,
    "leechlife": 0.50,
    "gigadrain": 0.50,
    "hornleech": 0.50,
    "drainingkiss": 0.75,
    "bitterblade": 0.50,
    "matchagotcha": 0.50,
    "oblivionwing": 0.75,
    "paraboliccharge": 0.50,
}

_SELF_DROP_MOVES: dict[str, dict[str, int]] = {
    "dracometeor": {"spa": -2},
    "overheat": {"spa": -2},
    "leafstorm": {"spa": -2},
    "makeitrain": {"spa": -1},
    "closecombat": {"def": -1, "spd": -1},
    "headlongrush": {"def": -1, "spd": -1},
    "superpower": {"atk": -1, "def": -1},
    "hammerarm": {"spe": -1},
    "icehammer": {"spe": -1},
    "vcreate": {"def": -1, "spd": -1, "spe": -1},
}

_SPEED_GAIN_ATTACKS = frozenset({"scaleshot", "flamecharge", "trailblaze", "rapidspin", "aquastep"})

_TYPE_BOOST_ITEMS: dict[str, str] = {
    "blackglasses": "Dark",
    "charcoal": "Fire",
    "mysticwater": "Water",
    "miracleseed": "Grass",
    "magnet": "Electric",
    "nevermeltice": "Ice",
    "blackbelt": "Fighting",
    "poisonbarb": "Poison",
    "softsand": "Ground",
    "sharpbeak": "Flying",
    "twistedspoon": "Psychic",
    "silverpowder": "Bug",
    "hardstone": "Rock",
    "spelltag": "Ghost",
    "dragonfang": "Dragon",
    "metalcoat": "Steel",
    "fairyfeather": "Fairy",
    "silkscarf": "Normal",
}

_NON_CONTACT_PHYSICAL = frozenset({
    "earthquake",
    "bulldoze",
    "precipiceblades",
    "headlongrush",
    "rockslide",
    "stoneedge",
    "rockblast",
    "iciclespear",
    "scaleshot",
    "bulletseed",
    "gunkshot",
    "sacredfire",
    "pyroball",
    "razorleaf",
    "petalblizzard",
    "seedbomb",
    "thousandarrows",
    "poltergeist",
    "ivycudgel",
    "diamondstorm",
    "glacialance",
})


# Ability-driven move type changers ("-ate" skins): Normal moves become this type with 1.2x power
_SKIN_ABILITIES: dict[str, str] = {
    "pixilate": "Fairy",
    "aerilate": "Flying",
    "refrigerate": "Ice",
    "galvanize": "Electric",
    "dragonize": "Dragon",  # Champions
}

# Abilities that double Speed in a given weather (substring of the Showdown weather id)
_WEATHER_SPEED_ABILITIES: dict[str, tuple[str, ...]] = {
    "swiftswim": ("rain", "primordial"),
    "chlorophyll": ("sun", "desolate"),
    "sandrush": ("sand",),
    "slushrush": ("snow", "hail"),
}

# Mega / switch-in onStart effects simulated inside a 2-ply cell
_WEATHER_SETTERS: dict[str, str] = {
    "drought": "SunnyDay",
    "drizzle": "RainDance",
    "sandstream": "Sandstorm",
    "snowwarning": "Snow",
}
_TERRAIN_SETTERS: dict[str, str] = {
    "electricsurge": "Electric Terrain",
    "grassysurge": "Grassy Terrain",
    "psychicsurge": "Psychic Terrain",
    "mistysurge": "Misty Terrain",
}
_INTIMIDATE_IMMUNE = frozenset({
    "clearbody", "innerfocus", "scrappy", "oblivious", "owntempo", "hypercutter", "whitesmoke",
    "fullmetalbody", "mirrorarmor",
})
_UNTRACEABLE = frozenset({
    "trace", "disguise", "imposter", "illusion", "commander", "zerotohero", "multitype", "protosynthesis",
    "quarkdrive", "receiver", "powerofalchemy", "flowergift", "forecast", "stancechange", "schooling",
    "shieldsdown", "rkssystem", "battlebond", "comatose", "iceface", "gulpmissile", "hungerswitch",
    "neutralizinggas", "asoneglastrier", "asonespectrier", "zenmode", "wonderguard",
    "poisonpuppeteer", "terashift", "teraformzero", "embodyaspectcornerstone", "embodyaspecthearthflame",
    "embodyaspectteal", "embodyaspectwellspring",
})
_MOLD_BREAKERS = frozenset({"moldbreaker", "teravolt", "turboblaze"})
_PROTECT_PIERCERS = frozenset({"piercingdrill", "unseenfist"})  # Champions: contact moves hit through Protect at 0.25x
_SUN_HEAL_MOVES = frozenset({"moonlight", "morningsun", "synthesis"})


def _is_grounded(types: Sequence[str], ability: Optional[str], item: Optional[str]) -> bool:
    if "Flying" in types:
        return False
    if ability and _nid(ability) in ("levitate", "eelevate"):
        return False
    if item and _nid(item) == "airballoon":
        return False
    return True


def _effective_priority(move: MoveInfo, attacker_types: Sequence[str], attacker_ability: Optional[str], attacker_item: Optional[str], terrain: Optional[str]) -> int:
    prio = move.priority
    aid = _nid(attacker_ability) if attacker_ability else ""
    if move.base_power > 0 and terrain and "grassy" in terrain.lower() and _nid(move.name) == "grassyglide":
        if _is_grounded(attacker_types, attacker_ability, attacker_item):
            prio = max(prio, 1)
    if aid == "prankster" and move.category == "Status":
        prio = max(prio, 1)
    if aid == "galewings" and move.move_type == "Flying":
        prio = max(prio, 1)
    return prio


def _weather_speed_mult(ability: Optional[str], weather: Optional[str]) -> float:
    if not ability or not weather:
        return 1.0
    keys = _WEATHER_SPEED_ABILITIES.get(_nid(ability))
    if not keys:
        return 1.0
    w = weather.lower()
    return 2.0 if any(k in w for k in keys) else 1.0


def _is_sun(weather: Optional[str], ability_id: str = "") -> bool:
    if ability_id == "megasol":
        return True
    w = (weather or "").lower()
    return "sun" in w or "desolate" in w


def _item_damage_mult(item: Optional[str], move: MoveInfo, move_type: Optional[str] = None) -> float:
    if not item:
        return 1.0
    iid = _nid(item)
    if iid == "choiceband" and move.category == "Physical":
        return 1.5
    if iid == "choicespecs" and move.category == "Special":
        return 1.5
    if iid == "lifeorb":
        return 1.3
    if iid == "expertbelt":
        return 1.0  # handled on super-effective
    if iid == "muscleband" and move.category == "Physical":
        return 1.1
    if iid == "wiseglasses" and move.category == "Special":
        return 1.1
    if iid in _TYPE_BOOST_ITEMS and _TYPE_BOOST_ITEMS[iid] == (move_type or move.move_type):
        return 1.2
    return 1.0


def _is_contact(move: MoveInfo, mid: str) -> bool:
    if move.flags:
        return "contact" in move.flags
    return move.category == "Physical" and mid not in _NON_CONTACT_PHYSICAL


def _estimate_damage_frac(
    move: MoveInfo,
    atk_stat: float,
    def_stat: float,
    attacker_types: Sequence[str],
    defender_types: Sequence[str],
    defender_hp_max: float,
    *,
    attacker_ability: Optional[str] = None,
    defender_ability: Optional[str] = None,
    attacker_item: Optional[str] = None,
    defender_item: Optional[str] = None,
    attacker_burned: bool = False,
    defender_hp_frac: float = 1.0,
    mega_offense_boost: float = 1.0,
    weather: Optional[str] = None,
    terrain: Optional[str] = None,
    defender_screens: Optional[dict[str, int]] = None,
    ignore_def_boosts: bool = False,
) -> float:
    """High-accuracy Lv50 Gen 9 / Champions damage fraction approximation (mean roll).

    Models type-changing skins, flag-gated power abilities (contact / bite / slicing / pulse /
    punch / secondary effect), Parental Bond, multi-hit moves (Skill Link / Technician per hit),
    Champions abilities (Dragonize, Fire Mane, Mega Sol, Aura Guard, Eelevate) and Mold Breaker.
    """
    if move.category == "Status" or move.base_power <= 0:
        return 0.0

    mid = _nid(move.name)
    def_aid = _nid(defender_ability) if defender_ability else ""
    atk_aid = _nid(attacker_ability) if attacker_ability else ""
    def_iid = _nid(defender_item) if defender_item else ""
    atk_iid = _nid(attacker_item) if attacker_item else ""
    flags = move.flags

    # Mold Breaker ignores the defender's breakable abilities
    mold = atk_aid in _MOLD_BREAKERS
    eff_def_ability = None if mold else defender_ability
    eff_def_aid = "" if mold else def_aid

    # Type-changing abilities (Pixilate / Aerilate / Refrigerate / Galvanize / Dragonize)
    move_type = move.move_type
    bp_mult = 1.0
    if move_type == "Normal" and atk_aid in _SKIN_ABILITIES:
        move_type = _SKIN_ABILITIES[atk_aid]
        bp_mult *= 1.2

    # Psychic Terrain blocks increased-priority moves against grounded targets
    eff_prio = _effective_priority(move, attacker_types, attacker_ability, attacker_item, terrain)
    if (
        eff_prio > 0
        and terrain
        and "psychic" in terrain.lower()
        and _is_grounded(defender_types, defender_ability, defender_item)
    ):
        return 0.0

    # Air Balloon ground immunity
    if move_type == "Ground" and def_iid == "airballoon":
        return 0.0
    # Bulletproof
    if eff_def_aid == "bulletproof" and "bullet" in flags:
        return 0.0

    eff = type_effectiveness(move_type, defender_types, defender_ability=eff_def_ability, attacker_ability=attacker_ability)
    if eff <= 0.0:
        return 0.0

    # Tinted Lens doubles resisted hits
    if atk_aid == "tintedlens" and eff < 1.0:
        eff *= 2.0

    # Filter / Solid Rock / Prism Armor (Prism Armor is not breakable)
    if eff > 1.0 and (eff_def_aid in ("filter", "solidrock") or def_aid == "prismarmor"):
        eff *= 0.75

    # Resist berries (e.g. Shuca Berry for Ground)
    if eff > 1.0 and def_iid == "shucaberry" and move_type == "Ground":
        eff *= 0.5

    # Multi-hit moves: MoveInfo.base_power stores the expected total; work per hit
    hits = 1.0
    bp = float(move.base_power)
    if move.multihit is not None:
        avg_hits = expected_hits(move.multihit)
        bp = bp / avg_hits
        hits = expected_hits(move.multihit, skill_link=(atk_aid == "skilllink"))

    # Technician (per-hit base power)
    if atk_aid == "technician" and bp <= 60.0:
        bp *= 1.5

    # Power-boosting attacker abilities
    if atk_aid == "toughclaws":
        if _is_contact(move, mid):
            bp_mult *= 1.3
    elif atk_aid == "sheerforce":
        if move.has_secondary:
            bp_mult *= 1.3
    elif atk_aid == "sharpness":
        if "slicing" in flags:
            bp_mult *= 1.5
    elif atk_aid == "strongjaw":
        if "bite" in flags:
            bp_mult *= 1.5
    elif atk_aid == "megalauncher":
        if "pulse" in flags:
            bp_mult *= 1.5
    elif atk_aid == "ironfist":
        if "punch" in flags:
            bp_mult *= 1.2
    w = (weather or "").lower()
    if atk_aid == "sandforce" and "sand" in w and move_type in ("Rock", "Ground", "Steel"):
        bp_mult *= 1.3
    if move_type == "Fairy" and (atk_aid == "fairyaura" or def_aid == "fairyaura"):
        bp_mult *= 1.33
    bp *= bp_mult

    # Weather modifiers (Mega Sol: the user's own moves act as if in sun)
    weather_mult = 1.0
    if _is_sun(weather, atk_aid):
        if move_type == "Fire":
            weather_mult = 1.5
        elif move_type == "Water":
            weather_mult = 0.5
    elif "rain" in w or "primordial" in w:
        if move_type == "Water":
            weather_mult = 1.5
        elif move_type == "Fire":
            weather_mult = 0.5

    # Terrain modifiers
    t = (terrain or "").lower()
    terrain_mult = 1.0
    if t:
        atk_grounded = _is_grounded(attacker_types, attacker_ability, attacker_item)
        def_grounded = _is_grounded(defender_types, defender_ability, defender_item)
        if "grassy" in t:
            if move_type == "Grass" and atk_grounded:
                terrain_mult *= 1.3
            if mid in ("earthquake", "bulldoze", "magnitude") and def_grounded:
                terrain_mult *= 0.5
        elif "electric" in t:
            if move_type == "Electric" and atk_grounded:
                terrain_mult *= 1.3
        elif "psychic" in t:
            if move_type == "Psychic" and atk_grounded:
                terrain_mult *= 1.3
        elif "misty" in t:
            if move_type == "Dragon" and def_grounded:
                terrain_mult *= 0.5

    # STAB & Adaptability (Protean / Libero: every attack is STAB)
    if move_type in attacker_types or atk_aid in ("protean", "libero"):
        stab = 2.0 if atk_aid == "adaptability" else 1.5
    else:
        stab = 1.0

    # Offensive stat multipliers from abilities
    abil_mult = 1.0
    if atk_aid in ("hugepower", "purepower"):
        if move.category == "Physical":
            abil_mult = 2.0
    elif atk_aid == "dragonsmaw":
        if move_type == "Dragon":
            abil_mult = 1.5
    elif atk_aid == "transistor":
        if move_type == "Electric":
            abil_mult = 1.3
    elif atk_aid == "firemane":
        if move_type == "Fire":
            abil_mult = 1.5
    elif atk_aid == "solarpower":
        if move.category == "Special" and _is_sun(weather):
            abil_mult = 1.5
    elif atk_aid == "supremeoverlord":
        abil_mult = 1.15

    # Defensive ability multipliers (breakable ones are ignored by Mold Breaker)
    def_abil_mult = 1.0
    multiscale_full = False
    if eff_def_aid:
        if eff_def_aid in ("multiscale",) and defender_hp_frac >= 0.99:
            multiscale_full = True
        elif eff_def_aid == "fluffy":
            if _is_contact(move, mid):
                def_abil_mult *= 0.5
            if move_type == "Fire":
                def_abil_mult *= 2.0
        elif eff_def_aid == "furcoat" and move.category == "Physical":
            def_abil_mult *= 0.5
        elif eff_def_aid == "icescales" and move.category == "Special":
            def_abil_mult *= 0.5
        elif eff_def_aid == "auraguard" and _is_contact(move, mid):
            def_abil_mult *= 0.5
    if def_aid == "shadowshield" and defender_hp_frac >= 0.99:
        multiscale_full = True  # not breakable

    # Parental Bond: single-target non-multi-hit attacks hit twice, 2nd hit at 0.25x
    if atk_aid == "parentalbond" and move.multihit is None and "noparentalbond" not in flags:
        # Multiscale only softens the first hit
        hit_mult = 0.75 if multiscale_full else 1.25
    elif multiscale_full:
        # Multi-hit moves: only the first hit is halved
        hit_mult = (hits - 0.5) if hits > 1.0 else 0.5
    else:
        hit_mult = hits

    # Weather stat boosts (Sand SpD for Rock, Snow Def for Ice)
    eff_def = float(def_stat)
    if "sand" in w and "Rock" in defender_types and move.category == "Special":
        eff_def *= 1.5
    if ("snow" in w or "hail" in w) and "Ice" in defender_types and move.category == "Physical":
        eff_def *= 1.5

    # Screens (Singles = 0.5x); Infiltrator bypasses them
    screen_mult = 1.0
    if defender_screens and atk_aid != "infiltrator":
        if defender_screens.get("aurora_veil", 0) > 0:
            screen_mult = 0.5
        elif move.category == "Physical" and defender_screens.get("reflect", 0) > 0:
            screen_mult = 0.5
        elif move.category == "Special" and defender_screens.get("light_screen", 0) > 0:
            screen_mult = 0.5

    item_mult = _item_damage_mult(attacker_item, move, move_type)
    if atk_iid == "expertbelt" and eff > 1.0:
        item_mult *= 1.2

    eff_atk = float(atk_stat) * mega_offense_boost * abil_mult
    if move.category == "Physical" and attacker_burned and atk_aid != "guts":
        eff_atk *= 0.5
    elif move.category == "Physical" and attacker_burned and atk_aid == "guts":
        eff_atk *= 1.5

    raw = (((22.0 * bp * (eff_atk / max(45.0, eff_def))) / 50.0) + 2.0)
    dmg = raw * stab * eff * 0.925 * item_mult * weather_mult * terrain_mult * def_abil_mult * screen_mult * hit_mult
    return max(0.0, min(1.8, dmg / max(80.0, defender_hp_max)))


@dataclass
class _SimField:
    """Per-cell copy of the field so Mega onStart effects never mutate ``BattleState``."""

    weather: Optional[str]
    terrain: Optional[str]
    trick_room: bool
    team_size: int = 3


@dataclass
class _SimActor:
    """Compact mutable snapshot of one active Pokemon for 2-ply lookahead."""

    species: str
    types: list[str]
    hp_frac: float
    hp_max: float
    atk: float
    dfn: float
    spa: float
    spd: float
    spe: float
    ability: str
    item: str
    status: Optional[str]
    boosts: dict[str, int]
    disguise_intact: bool = False
    is_mega: bool = False

    def clone(self) -> "_SimActor":
        return _SimActor(
            self.species, self.types, self.hp_frac, self.hp_max, self.atk, self.dfn, self.spa,
            self.spd, self.spe, self.ability, self.item, self.status, dict(self.boosts),
            self.disguise_intact, self.is_mega,
        )


def _actor_speed(actor: _SimActor, weather: Optional[str]) -> float:
    return actor.spe * _boost_multiplier(actor.boosts.get("spe", 0)) * _weather_speed_mult(actor.ability, weather)


def _boost(actor: _SimActor, stat: str, delta: int) -> None:
    if _nid(actor.ability) == "contrary":
        delta = -delta
    actor.boosts[stat] = max(-6, min(6, actor.boosts.get(stat, 0) + delta))


def _apply_intimidate(target: _SimActor) -> None:
    aid = _nid(target.ability)
    if aid in _INTIMIDATE_IMMUNE:
        return
    if aid == "guarddog":
        _boost(target, "atk", 1)
        return
    _boost(target, "atk", -1)
    if aid == "defiant":
        _boost(target, "atk", 2)
    elif aid == "competitive":
        _boost(target, "spa", 2)


def _apply_on_start(actor: _SimActor, foe: _SimActor, fld: _SimField, _depth: int = 0) -> None:
    """Apply the switch-in / Mega Evolution ``onStart`` effect of ``actor``'s ability to a sim cell."""
    aid = _nid(actor.ability)
    if aid in _WEATHER_SETTERS:
        fld.weather = _WEATHER_SETTERS[aid]
    elif aid in _TERRAIN_SETTERS:
        fld.terrain = _TERRAIN_SETTERS[aid]
    elif aid == "intimidate":
        if foe.hp_frac > 0.0:
            _apply_intimidate(foe)
    elif aid == "specialorder":
        _boost(actor, "spa", 1)
    elif aid == "trace" and _depth == 0:
        fid = _nid(foe.ability)
        if fid and fid not in _UNTRACEABLE:
            actor.ability = foe.ability
            _apply_on_start(actor, foe, fld, _depth + 1)


class TacticalSearchAgent(BattleAgent):
    """2-ply simultaneous game-matrix agent with full mechanics & joint 6->3 preview."""

    # Bonus for trios bringing exactly one Mega. The 1v1 matchup matrix (which now uses the real
    # Mega form) still misses the Mega's value as a win condition beyond one exchange (setup,
    # sweeping, carry-over); A/B runs without it brought the Mega less and lost (~54% vs ~58%).
    _MEGA_TRIO_BONUS = 0.18

    def __init__(
        self,
        meta_sets: Optional[Sequence[PokemonSet]] = None,
        seed: Optional[int] = None,
        name: str = "TacticalSearchAgent",
    ) -> None:
        super().__init__(name=name)
        self.belief = OpponentBeliefTracker(meta_sets=meta_sets)
        self._meta_by_species: dict[str, list[PokemonSet]] = {}
        if meta_sets:
            for ps in meta_sets:
                key = normalize_id(ps.species)
                self._meta_by_species.setdefault(key, []).append(ps)
        self._rng = random.Random(seed)
        self._consecutive_switches = 0
        self._last_move_was_protect = False
        self._turns_on_field: dict[str, int] = {}
        self._last_active_species: Optional[str] = None
        self._disguise_broken: set[str] = set()

    def reset(self, side_id: str) -> None:
        super().reset(side_id)
        self._consecutive_switches = 0
        self._last_move_was_protect = False
        self._turns_on_field.clear()
        self._last_active_species = None
        self._disguise_broken.clear()

    # ------------------------------------------------------------------
    # Exact Lv50 Opponent Stat Estimation
    # ------------------------------------------------------------------
    def _estimate_opp_stats_exact(
        self,
        opp_belief: SpeciesBelief,
        opp_obs: ObservedPokemon,
        opp_side: Optional[SideState] = None,
        override_mega_form: Optional[str] = None,
    ) -> dict[str, float]:
        """Compute realistic Lv50 stats using exact Champions SP formula & meta priors.

        Mega forms use their own base stats (``override_mega_form`` models a Pokemon that has
        not Mega Evolved yet doing so this turn); the SP spread / nature comes from the meta set
        holding the matching Mega Stone when available.
        """
        dex = get_champions_dex()
        target_mega = dex.get_mega_form(override_mega_form or opp_obs.species)
        sp_key = _nid(opp_obs.species)
        meta_cands = self._meta_by_species.get(sp_key)
        if not meta_cands:
            base_key = target_mega.base_id if target_mega is not None else _nid(opp_obs.species.split("-Mega")[0])
            meta_cands = self._meta_by_species.get(base_key)
        if target_mega is not None:
            s_bs_default: dict[str, int] = target_mega.base_stats
        else:
            info = dex.get_species(opp_obs.species)
            s_bs_default = info.base_stats if info is not None else opp_belief.base_stats

        # If we have a matching meta set, compute exact Lv50 stats from its SP & nature!
        if meta_cands:
            best_set = meta_cands[0]
            if target_mega is not None:
                for ps in meta_cands:
                    if _nid(ps.item) == target_mega.stone_id:
                        best_set = ps
                        break
            elif opp_obs.revealed_item:
                rid = _nid(opp_obs.revealed_item)
                for ps in meta_cands:
                    if _nid(ps.item) == rid:
                        best_set = ps
                        break
            s_bs = target_mega.base_stats if target_mega is not None else (best_set.base_stats or s_bs_default)
            sp = best_set.sp or {}
            nat = best_set.nature or "Hardy"
            try:
                hp = float(calc_lv50_stat("hp", int(s_bs.get("hp", 85)), int(sp.get("hp", 0)), nat))
                atk = float(calc_lv50_stat("atk", int(s_bs.get("atk", 95)), int(sp.get("atk", 0)), nat))
                dfn = float(calc_lv50_stat("def", int(s_bs.get("def", 90)), int(sp.get("def", 0)), nat))
                spa = float(calc_lv50_stat("spa", int(s_bs.get("spa", 95)), int(sp.get("spa", 0)), nat))
                spd = float(calc_lv50_stat("spd", int(s_bs.get("spd", 90)), int(sp.get("spd", 0)), nat))
                spe = float(calc_lv50_stat("spe", int(s_bs.get("spe", 90)), int(sp.get("spe", 0)), nat))
            except ValueError:
                hp, atk, dfn, spa, spd, spe = self._fallback_lv50_stats(s_bs_default, 1.0)
        else:
            hp, atk, dfn, spa, spd, spe = self._fallback_lv50_stats(s_bs_default, 1.0)

        if target_mega is not None and override_mega_form:
            item_id = target_mega.stone_id
        else:
            item_id = _nid(opp_obs.revealed_item or opp_belief.likely_item or "")
        if item_id == "assaultvest":
            spd *= 1.5
        if item_id == "choicescarf":
            spe *= 1.5
        if opp_obs.status == "par":
            spe *= 0.5
        if opp_side and opp_side.screens.get("tailwind", 0) > 0:
            spe *= 2.0
        return {"hp": hp, "atk": atk, "def": dfn, "spa": spa, "spd": spd, "spe": spe}

    @staticmethod
    def _fallback_lv50_stats(bs: dict[str, int], mega_mult: float = 1.0) -> tuple[float, float, float, float, float, float]:
        b_hp = int(bs.get("hp", 85))
        b_atk = int(bs.get("atk", 95))
        b_def = int(bs.get("def", 90))
        b_spa = int(bs.get("spa", 95))
        b_spd = int(bs.get("spd", 90))
        b_spe = int(bs.get("spe", 90))
        fast = b_spe >= 80
        phys = b_atk >= b_spa
        nat = ("Jolly" if fast else "Adamant") if phys else ("Timid" if fast else "Modest")
        hp = float(calc_lv50_stat("hp", b_hp, 2 if fast else 32, nat))
        atk = float(calc_lv50_stat("atk", b_atk, 32 if phys else 0, nat)) * mega_mult
        dfn = float(calc_lv50_stat("def", b_def, 4, nat)) * mega_mult
        spa = float(calc_lv50_stat("spa", b_spa, 0 if phys else 32, nat)) * mega_mult
        spd = float(calc_lv50_stat("spd", b_spd, 4, nat)) * mega_mult
        spe = float(calc_lv50_stat("spe", b_spe, 32 if fast else 4, nat)) * mega_mult
        return hp, atk, dfn, spa, spd, spe

    # ------------------------------------------------------------------
    # Joint 6->3 Team Preview (All 20 Trios x 3 Leads)
    # ------------------------------------------------------------------
    def _pair_matchup_score(
        self,
        own: OwnPokemonSlot,
        opp_species: str,
        *,
        assume_own_mega: bool = False,
    ) -> float:
        """Signed 1v1 matchup score in roughly [-1.2, +1.2] for Team Preview.

        ``assume_own_mega``: evaluate ``own`` as its Mega form (true Lv50 stats, typing, ability
        and onStart effect). Opponents that likely carry a Mega Stone are scored as a blend of
        their base and Mega forms.
        """
        own_stats: dict[str, float] = {k: float(v) for k, v in own.stats.items()}
        own_types = self.belief.get_types(own.species)
        own_ability = own.ability
        own_item = own.item
        if assume_own_mega:
            mega_info = get_champions_dex().resolve_mega_form(own.species, own.item)
            if mega_info is not None:
                own_types = list(mega_info.types)
                own_ability = mega_info.ability_id
                post = self._own_mega_stats(own, mega_info)
                if post is not None:
                    own_stats = post

        dummy_obs = ObservedPokemon(species=opp_species)
        opp_belief = self.belief.estimate_observed(dummy_obs)
        opp_stats = self._estimate_opp_stats_exact(opp_belief, dummy_obs)
        s_base = self._pair_core(
            own, own_stats, own_types, own_ability, own_item,
            opp_stats, list(opp_belief.types), opp_belief.likely_ability, opp_belief.likely_item, opp_belief,
        )
        if opp_belief.mega_prob >= 0.40 and opp_belief.likely_mega_form:
            opp_mega = get_champions_dex().get_mega_form(opp_belief.likely_mega_form)
            if opp_mega is not None:
                mega_stats = self._estimate_opp_stats_exact(
                    opp_belief, dummy_obs, override_mega_form=opp_mega.mega_id
                )
                s_mega = self._pair_core(
                    own, own_stats, own_types, own_ability, own_item,
                    mega_stats, list(opp_mega.types), opp_mega.ability, opp_mega.stone_name, opp_belief,
                )
                w = min(0.85, opp_belief.mega_prob)
                return (1.0 - w) * s_base + w * s_mega
        return s_base

    def _pair_core(
        self,
        own: OwnPokemonSlot,
        own_stats: dict[str, float],
        own_types: Sequence[str],
        own_ability: Optional[str],
        own_item: Optional[str],
        opp_stats: dict[str, float],
        opp_types: Sequence[str],
        opp_ability: Optional[str],
        opp_item: Optional[str],
        opp_belief: SpeciesBelief,
    ) -> float:
        own_aid = _nid(own_ability or "")
        opp_aid = _nid(opp_ability or "")
        # Switch-in / Mega onStart effects for a 1v1 (ours applied after theirs: we usually lead)
        weather: Optional[str] = None
        terrain: Optional[str] = None
        opp_atk_mult = 1.0
        own_atk_mult = 1.0
        own_spa_mult = 1.0
        for aid, is_own in ((opp_aid, False), (own_aid, True)):
            if aid in _WEATHER_SETTERS:
                weather = _WEATHER_SETTERS[aid]
            elif aid in _TERRAIN_SETTERS:
                terrain = _TERRAIN_SETTERS[aid]
            elif aid == "intimidate":
                target_aid = opp_aid if is_own else own_aid
                if target_aid not in _INTIMIDATE_IMMUNE and target_aid not in ("defiant", "competitive", "contrary", "guarddog"):
                    if is_own:
                        opp_atk_mult *= 2.0 / 3.0
                    else:
                        own_atk_mult *= 2.0 / 3.0
            elif aid == "specialorder" and is_own:
                own_spa_mult *= 1.5
        noguard = own_aid == "noguard" or opp_aid == "noguard"

        # Our best attack vs opponent
        best_off = 0.0
        has_prio_ko = False
        for mv_id in own.moves:
            mi = lookup_move_info(mv_id)
            if mi.category == "Status" or mi.base_power <= 0:
                continue
            if mi.category == "Physical":
                atk = own_stats.get("atk", 120.0) * own_atk_mult
            else:
                atk = own_stats.get("spa", 120.0) * own_spa_mult
            opp_df = opp_stats["def"] if mi.category == "Physical" else opp_stats["spd"]
            dmg = _estimate_damage_frac(
                mi, atk, opp_df, own_types, opp_types, opp_stats["hp"],
                attacker_ability=own_ability,
                defender_ability=opp_ability,
                attacker_item=own_item,
                defender_item=opp_item,
                weather=weather,
                terrain=terrain,
            ) * (1.0 if noguard else mi.accuracy)
            if dmg > best_off:
                best_off = dmg
                has_prio_ko = mi.priority > 0 and dmg >= 0.65

        # Opponent's best attack vs us
        opp_best = 0.0
        opp_moves = opp_belief.likely_moves or [(f"{t} STAB", 0.5) for t in opp_types]
        for mv_name, _ in opp_moves[:5]:
            mi = lookup_move_info(mv_name)
            if mi.category == "Status" or mi.base_power <= 0:
                continue
            o_atk = opp_stats["atk"] * opp_atk_mult if mi.category == "Physical" else opp_stats["spa"]
            my_df = own_stats.get("def", 100.0) if mi.category == "Physical" else own_stats.get("spd", 100.0)
            if _nid(own_item or "") == "assaultvest" and mi.category == "Special":
                my_df *= 1.5
            dmg = _estimate_damage_frac(
                mi, o_atk, my_df, opp_types, own_types, float(own.hp_max or 175),
                attacker_ability=opp_ability,
                defender_ability=own_ability,
                attacker_item=opp_item,
                defender_item=own_item,
                weather=weather,
                terrain=terrain,
            ) * (1.0 if noguard else mi.accuracy)
            if dmg > opp_best:
                opp_best = dmg

        own_spe = own_stats.get("spe", 100.0) * (1.5 if _nid(own_item or "") == "choicescarf" else 1.0)
        own_spe *= _weather_speed_mult(own_ability, weather)
        opp_spe = opp_stats["spe"] * _weather_speed_mult(opp_ability, weather)
        speed_edge = 0.18 if (own_spe > opp_spe + 2.0 or has_prio_ko) else (-0.12 if opp_spe > own_spe + 2.0 else 0.0)
        # Focus Sash / Multiscale / Disguise give reliable 1v1 insurance
        sash_edge = 0.14 if _nid(own_item or "") == "focussash" or own_aid in ("multiscale", "disguise", "sturdy") else 0.0
        # Cap damages so 1.8 overkill doesn't distort average
        return min(1.15, best_off) - min(1.15, opp_best) + speed_edge + sash_edge

    @staticmethod
    def _own_mega_stats(mon: OwnPokemonSlot, mega_info: MegaFormInfo) -> Optional[dict[str, float]]:
        st = mon.stats
        try:
            post = infer_mega_lv50_stats(
                mega_info.base_id, mega_info.mega_id, int(mon.hp_max or 0),
                int(st.get("atk", 0)), int(st.get("def", 0)), int(st.get("spa", 0)),
                int(st.get("spd", 0)), int(st.get("spe", 0)),
            )
        except (TypeError, ValueError):
            return None
        if post is None:
            return None
        return {k: float(v) for k, v in post.items()}

    def score_team_previews(self, state: BattleState, req: RequestState) -> list[tuple[str, float]]:
        """Score all valid 3-mon combinations x 3 leads for joint coverage, synergy & lead strength."""
        n = len(req.party)
        k = min(req.max_team_size, n)
        if k <= 0:
            return [("team 1", 1.0)]
        opp_species = state.get_opponent_side(self.side_id).preview_species
        if not opp_species:
            return [(f"team {''.join(str(i) for i in range(1, k + 1))}", 1.0)]
        n_opp = len(opp_species)

        dex = get_champions_dex()
        mega_infos: list[Optional[MegaFormInfo]] = [dex.resolve_mega_form(mon.species, mon.item) for mon in req.party]
        if dex.loaded:
            is_mega_slot = [mi is not None for mi in mega_infos]
        else:  # no exported Dex: fall back to the Mega Stone name heuristic
            is_mega_slot = []
            for mon in req.party:
                iid = _nid(mon.item)
                is_mega_slot.append(
                    iid not in ("eviolite", "lightclay", "whiteherb", "expertbelt")
                    and iid.endswith(("ite", "itex", "itey", "itez"))
                )

        # Matchup matrices: base form for everyone, Mega form for Mega Stone holders
        mat_base: list[list[float]] = [
            [self._pair_matchup_score(mon, opp_sp) for opp_sp in opp_species]
            for mon in req.party
        ]
        mat_mega: list[Optional[list[float]]] = [
            [self._pair_matchup_score(mon, opp_sp, assume_own_mega=True) for opp_sp in opp_species]
            if mega_infos[i] is not None else None
            for i, mon in enumerate(req.party)
        ]
        mega_gain = [
            (sum(mat_mega[i]) - sum(mat_base[i])) if mat_mega[i] is not None else -1e9
            for i in range(n)
        ]
        base_types = [self.belief.get_types(mon.species) for mon in req.party]

        # Lead affinity (hazard setters, pivots, fast sash/scarf, intimidate / weather / terrain)
        lead_abilities = ("intimidate", "drought", "drizzle", "sandstream", "snowwarning", "grassysurge", "electricsurge")
        lead_bonus_base: list[float] = []
        lead_bonus_mega: list[float] = []
        for i, mon in enumerate(req.party):
            lb = 0.0
            mids = {_nid(m) for m in mon.moves}
            if "stealthrock" in mids or "spikes" in mids:
                lb += 0.22
            if _nid(mon.item) == "focussash":
                lb += 0.20
            if any(m in mids for m in ("uturn", "voltswitch", "flipturn", "partingshot")):
                lb += 0.14
            if "suckerpunch" in mids and _nid(mon.ability) == "supremeoverlord":
                lb -= 0.18  # Prefer saving Kingambit for late game
            abil_lb = 0.12 if _nid(mon.ability) in lead_abilities else 0.0
            lead_bonus_base.append(lb + abil_lb)
            mi = mega_infos[i]
            mega_abil_lb = 0.12 if (mi is not None and mi.ability_id in lead_abilities) else 0.0
            lead_bonus_mega.append(lb + max(abil_lb, mega_abil_lb))

        scored: list[tuple[str, float]] = []
        for combo in itertools.combinations(range(n), k):
            # Penalize bringing 2+ Mega Stone holders (can only Mega Evolve 1 per battle)
            mega_slots = [i for i in combo if is_mega_slot[i]]
            mega_cnt = len(mega_slots)
            mega_pen = -2.5 * max(0, mega_cnt - 1) + (self._MEGA_TRIO_BONUS if mega_cnt == 1 else 0.0)
            # The one Pokemon that actually Mega Evolves (largest Mega gain)
            megaing = max(mega_slots, key=lambda i: mega_gain[i]) if mega_slots else None
            if megaing is not None and mat_mega[megaing] is None:
                megaing = None
            rows = {i: (mat_mega[i] if i == megaing else mat_base[i]) for i in combo}

            # Joint coverage across every opponent Pokemon:
            # We want at least ONE good answer to EVERY opponent mon (min-max + mean best)
            best_per_opp = [max(rows[i][j] for i in combo) for j in range(n_opp)]
            mean_best = sum(best_per_opp) / n_opp
            worst_uncovered = min(best_per_opp)
            avg_all = sum(rows[i][j] for i in combo for j in range(n_opp)) / (k * n_opp)

            # Defensive synergy: avoid bringing 3 mons all weak to the same common attacking type
            combo_types = [
                list(mega_infos[i].types) if (i == megaing and mega_infos[i] is not None) else base_types[i]
                for i in combo
            ]
            shared_hole_pen = 0.0
            for atk_type in ("Ground", "Fire", "Water", "Ice", "Fairy", "Ghost", "Dragon", "Fighting", "Electric"):
                weaks = sum(1 for ts in combo_types if type_effectiveness(atk_type, ts) > 1.0)
                resists = sum(1 for ts in combo_types if type_effectiveness(atk_type, ts) < 1.0)
                if weaks >= 2 and resists == 0:
                    shared_hole_pen -= 0.18

            trio_base = (
                1.10 * mean_best
                + 0.75 * worst_uncovered
                + 0.45 * avg_all
                + mega_pen
                + shared_hole_pen
            )

            # Evaluate each of the k lead choices
            for lead_pos in range(k):
                lead_idx = combo[lead_pos]
                others = [i for i in combo if i != lead_idx]
                lead_row = rows[lead_idx]
                lead_avg = sum(lead_row) / n_opp
                lead_worst = min(lead_row)
                lb = lead_bonus_mega[lead_idx] if lead_idx == megaing else lead_bonus_base[lead_idx]
                total = trio_base + 0.55 * lead_avg + 0.20 * lead_worst + lb
                order_str = "".join(str(idx + 1) for idx in ([lead_idx] + others))
                scored.append((f"team {order_str}", total))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def choose_team_preview(self, state: BattleState, req: RequestState) -> str:
        scored = self.score_team_previews(state, req)
        return scored[0][0] if scored else "team 123"

    # ------------------------------------------------------------------
    # Helpers for 2-ply Simultaneous Simulation
    # ------------------------------------------------------------------
    def _entry_hazard_frac(self, mon: OwnPokemonSlot, own_side: SideState) -> float:
        if normalize_id(mon.item) == "heavydutyboots":
            return 0.0
        types = self.belief.get_types(mon.species)
        frac = 0.0
        if own_side.hazards.get("stealth_rock", 0) > 0:
            frac += 0.125 * type_effectiveness("Rock", types)
        spikes = own_side.hazards.get("spikes", 0)
        if spikes > 0 and _is_grounded(types, mon.ability, mon.item):
            frac += (0.125, 0.167, 0.25)[min(3, spikes) - 1]
        return frac

    def _entry_hazard_frac_types(self, types: Sequence[str], ability: Optional[str], item: Optional[str], side: SideState) -> float:
        if item and normalize_id(item) == "heavydutyboots":
            return 0.0
        frac = 0.0
        if side.hazards.get("stealth_rock", 0) > 0:
            frac += 0.125 * type_effectiveness("Rock", types)
        spikes = side.hazards.get("spikes", 0)
        if spikes > 0 and _is_grounded(types, ability, item):
            frac += (0.125, 0.167, 0.25)[min(3, spikes) - 1]
        return frac

    def _make_own_actor(
        self,
        mon: OwnPokemonSlot,
        obs: Optional[ObservedPokemon],
        own_side: SideState,
        mega: bool = False,
    ) -> _SimActor:
        """Snapshot of our Pokemon; ``mega=True`` builds its exact Mega form (stats/typing/ability).

        Once Mega Evolved, Showdown's request already carries the Mega species, stats and ability.
        """
        species = mon.species
        ability = mon.ability
        stats: dict[str, float] = mon.stats  # type: ignore[assignment]
        mega_info: Optional[MegaFormInfo] = None
        if mega and not (obs is not None and obs.is_mega):
            mega_info = get_champions_dex().resolve_mega_form(mon.species, mon.item)
        if mega_info is not None:
            species = mega_info.mega_name
            types = list(mega_info.types)
            ability = mega_info.ability_id
            post = self._own_mega_stats(mon, mega_info)
            if post is not None:
                stats = post
        else:
            types = list(self.belief.get_types(mon.species))
        boosts = dict(obs.boosts) if obs is not None else {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0}
        item_id = _nid(mon.item)
        spe = float(stats.get("spe", 110))
        if item_id == "choicescarf":
            spe *= 1.5
        if obs is not None and obs.status == "par":
            spe *= 0.5
        if own_side.screens.get("tailwind", 0) > 0:
            spe *= 2.0
        spd = float(stats.get("spd", 100))
        if item_id == "assaultvest":
            spd *= 1.5
        disguise = (
            _nid(ability) == "disguise"
            and mon.hp_frac >= 0.99
            and f"own:{_nid(mon.species)}" not in self._disguise_broken
        )
        return _SimActor(
            species=species,
            types=types,
            hp_frac=mon.hp_frac,
            hp_max=float(mon.hp_max or 175),
            atk=float(stats.get("atk", 110)),
            dfn=float(stats.get("def", 100)),
            spa=float(stats.get("spa", 110)),
            spd=spd,
            spe=spe,
            ability=ability,
            item=mon.item,
            status=mon.status,
            boosts=boosts,
            disguise_intact=disguise,
            is_mega=(mega_info is not None) or (obs.is_mega if obs else False),
        )

    def _make_opp_actor(
        self,
        opp_obs: ObservedPokemon,
        opp_belief: SpeciesBelief,
        opp_side: SideState,
        override_mega_form: Optional[str] = None,
    ) -> _SimActor:
        """Snapshot of the opponent; ``override_mega_form`` = it Mega Evolves into that form now."""
        st = self._estimate_opp_stats_exact(opp_belief, opp_obs, opp_side, override_mega_form=override_mega_form)
        mega_info = get_champions_dex().get_mega_form(override_mega_form) if override_mega_form else None
        if mega_info is not None:
            species = mega_info.mega_name
            types = list(mega_info.types)
            abil = mega_info.ability
            item = mega_info.stone_name
        else:
            species = opp_obs.species
            types = list(opp_belief.types)
            abil = opp_obs.revealed_ability or opp_belief.likely_ability or ""
            item = opp_obs.revealed_item or opp_belief.likely_item or ""
        disguise = (
            _nid(abil) == "disguise"
            and opp_obs.hp_frac >= 0.99
            and f"opp:{_nid(opp_obs.species)}" not in self._disguise_broken
        )
        return _SimActor(
            species=species,
            types=types,
            hp_frac=opp_obs.hp_frac,
            hp_max=st["hp"],
            atk=st["atk"],
            dfn=st["def"],
            spa=st["spa"],
            spd=st["spd"],
            spe=st["spe"],
            ability=abil,
            item=item,
            status=opp_obs.status,
            boosts=dict(opp_obs.boosts),
            disguise_intact=disguise,
            is_mega=opp_obs.is_mega or mega_info is not None,
        )

    def _actor_damage(
        self,
        atk_actor: _SimActor,
        def_actor: _SimActor,
        move: MoveInfo,
        state: BattleState | _SimField,
        def_screens: dict[str, int],
    ) -> float:
        if move.category == "Status" or move.base_power <= 0:
            return 0.0
        def_aid = _nid(def_actor.ability)
        atk_aid = _nid(atk_actor.ability)
        def_unaware = def_aid == "unaware" and atk_aid not in _MOLD_BREAKERS
        atk_unaware = atk_aid == "unaware"

        if move.category == "Physical":
            a_boost = 0 if def_unaware else atk_actor.boosts.get("atk", 0)
            d_boost = 0 if atk_unaware else def_actor.boosts.get("def", 0)
            a_stat = atk_actor.atk * _boost_multiplier(a_boost)
            d_stat = def_actor.dfn * _boost_multiplier(d_boost)
        else:
            a_boost = 0 if def_unaware else atk_actor.boosts.get("spa", 0)
            d_boost = 0 if atk_unaware else def_actor.boosts.get("spd", 0)
            a_stat = atk_actor.spa * _boost_multiplier(a_boost)
            d_stat = def_actor.spd * _boost_multiplier(d_boost)

        acc = 1.0 if (atk_aid == "noguard" or def_aid == "noguard") else move.accuracy
        return _estimate_damage_frac(
            move,
            a_stat,
            d_stat,
            atk_actor.types,
            def_actor.types,
            def_actor.hp_max,
            attacker_ability=atk_actor.ability,
            defender_ability=def_actor.ability,
            attacker_item=atk_actor.item,
            defender_item=def_actor.item,
            attacker_burned=(atk_actor.status == "brn"),
            defender_hp_frac=def_actor.hp_frac,
            weather=state.weather,
            terrain=state.terrain,
            defender_screens=def_screens,
        ) * acc

    def _best_attack_between(
        self,
        atk_actor: _SimActor,
        def_actor: _SimActor,
        move_ids: Sequence[str],
        state: BattleState | _SimField,
        def_screens: dict[str, int],
    ) -> tuple[float, int]:
        """Return `(best_dmg_frac, priority_of_best)` for Turn-2 continuation."""
        best_dmg = 0.0
        best_prio = 0
        for mid in move_ids:
            mi = lookup_move_info(mid)
            if mi.category == "Status" or mi.base_power <= 0:
                continue
            d = self._actor_damage(atk_actor, def_actor, mi, state, def_screens)
            prio = _effective_priority(mi, atk_actor.types, atk_actor.ability, atk_actor.item, state.terrain)
            # Prefer priority if it already KOs
            if d >= def_actor.hp_frac and best_dmg >= def_actor.hp_frac:
                if prio > best_prio:
                    best_dmg, best_prio = d, prio
            elif d > best_dmg:
                best_dmg, best_prio = d, prio
        return best_dmg, best_prio

    def _apply_hit(
        self,
        attacker: _SimActor,
        defender: _SimActor,
        move: MoveInfo,
        dmg: float,
    ) -> float:
        """Apply direct damage to defender + recoil/drain/stat-drops to attacker. Returns actual HP lost."""
        if dmg <= 0.0 or defender.hp_frac <= 0.0:
            return 0.0
        atk_aid = _nid(attacker.ability)
        def_aid = _nid(defender.ability)
        mold = atk_aid in _MOLD_BREAKERS
        # Parental Bond / multi-hit moves land a second hit after Sash / Sturdy / Disguise
        two_hits = move.multihit is not None or (
            atk_aid == "parentalbond" and "noparentalbond" not in move.flags
        )
        if defender.disguise_intact and not mold:
            defender.disguise_intact = False
            chip = min(defender.hp_frac, 0.125)
            defender.hp_frac = max(0.0, defender.hp_frac - chip)
            if not two_hits:
                return chip
            # Follow-up hit(s): Parental Bond's 2nd hit is 0.2 of the 1.25x total
            follow = dmg * (0.2 if move.multihit is None else 0.6)
            dealt_f = min(defender.hp_frac, follow)
            defender.hp_frac = max(0.0, defender.hp_frac - dealt_f)
            return chip + dealt_f

        start_hp = defender.hp_frac
        has_sash = start_hp >= 0.99 and (
            _nid(defender.item) == "focussash" or (def_aid == "sturdy" and not mold)
        )
        if has_sash and dmg >= start_hp and not two_hits:
            defender.hp_frac = 0.01
            dealt = start_hp - 0.01
        else:
            dealt = min(start_hp, dmg)
            defender.hp_frac = max(0.0, start_hp - dealt)

        mid = _nid(move.name)
        # Recoil
        if mid in _RECOIL_FRAC and atk_aid not in ("rockhead", "magicguard"):
            recoil = dealt * (defender.hp_max / max(80.0, attacker.hp_max)) * _RECOIL_FRAC[mid]
            attacker.hp_frac = max(0.0, attacker.hp_frac - recoil)
        # Life Orb chip
        if _nid(attacker.item) == "lifeorb" and atk_aid not in ("magicguard", "sheerforce"):
            attacker.hp_frac = max(0.0, attacker.hp_frac - 0.10)
        # Drain recovery
        if mid in _DRAIN_FRAC:
            heal = dealt * (defender.hp_max / max(80.0, attacker.hp_max)) * _DRAIN_FRAC[mid]
            attacker.hp_frac = min(1.0, attacker.hp_frac + heal)
        # Stat-drop nukes (Contrary turns them into boosts)
        if mid in _SELF_DROP_MOVES:
            for st, dlt in _SELF_DROP_MOVES[mid].items():
                _boost(attacker, st, dlt)
        # Speed-boosting attacks (Scale Shot / Flame Charge / Trailblaze)
        if mid in _SPEED_GAIN_ATTACKS:
            _boost(attacker, "spe", 1)
            if mid == "scaleshot":
                _boost(attacker, "def", -1)

        # Defender reactions
        if def_aid == "spicyspray" and attacker.status is None and "Fire" not in attacker.types and atk_aid not in ("thermalexchange", "waterveil", "waterbubble"):
            attacker.status = "brn"
        if defender.hp_frac > 0.0:
            if def_aid == "watercompaction" and move.move_type == "Water":
                _boost(defender, "def", 2)
            elif def_aid == "thermalexchange" and move.move_type == "Fire":
                _boost(defender, "atk", 1)
            elif def_aid == "berserk" and start_hp > 0.5 >= defender.hp_frac:
                _boost(defender, "spa", 1)
        else:
            if def_aid == "innardsout" and not mold:
                attacker.hp_frac = max(0.0, attacker.hp_frac - start_hp * defender.hp_max / max(80.0, attacker.hp_max))
            if atk_aid == "eelevate":
                _boost(attacker, "atk" if attacker.atk >= attacker.spa else "spa", 1)
        return dealt

    def _opp_plausible_actions(
        self,
        opp_actor: _SimActor,
        opp_belief: SpeciesBelief,
        own_actor: _SimActor,
        state: BattleState,
        own_side: SideState,
        opp_side: SideState,
        req: RequestState,
        opp_obs: Optional[ObservedPokemon] = None,
    ) -> list[tuple[str, Any, float]]:
        """Build opponent's plausible responses: top attacks, recovery/setup, best switch-in,
        and (if it still holds an unused Mega Stone) Mega Evolving this turn."""
        actions: list[tuple[str, Any, float]] = []
        raw_moves = list(opp_belief.likely_moves)
        if not raw_moves:
            for ot in opp_belief.types:
                raw_moves.append((f"{ot} STAB", 0.6))

        atk_scored: list[tuple[MoveInfo, float, float]] = []
        status_cands: list[tuple[MoveInfo, float]] = []
        for mv_name, prior_p in raw_moves:
            mi = lookup_move_info(mv_name)
            if mi.category == "Status" or mi.base_power <= 0:
                if mi.tag in ("recovery", "setup", "status", "hazard") and prior_p >= 0.35:
                    status_cands.append((mi, prior_p))
            else:
                dmg = self._actor_damage(opp_actor, own_actor, mi, state, own_side.screens)
                atk_scored.append((mi, dmg, max(0.25, prior_p)))

        atk_scored.sort(key=lambda x: x[1] * x[2], reverse=True)
        for i, (mi, dmg, _) in enumerate(atk_scored[:2]):
            w = 0.58 if i == 0 else 0.22
            actions.append(("move", mi, w))

        # Opponent recovery / setup if opponent is not getting OHKO'd cleanly
        if status_cands and (not atk_scored or atk_scored[0][1] < own_actor.hp_frac):
            for smi, _ in status_cands:
                if smi.tag == "recovery" and opp_actor.hp_frac < 0.55:
                    actions.append(("move", smi, 0.14))
                    break
                if smi.tag == "setup" and opp_actor.hp_frac >= 0.70 and (not atk_scored or atk_scored[0][1] < 0.55):
                    actions.append(("move", smi, 0.12))
                    break

        # Shadow Tag (Mega Gengar) traps non-Ghost, non-Shadow-Tag opponents
        own_aid = _nid(own_actor.ability)
        opp_trapped = own_aid == "shadowtag" and "Ghost" not in opp_actor.types and _nid(opp_actor.ability) != "shadowtag"

        # Opponent defensive switch-in candidate (from revealed alive bench OR preview species if unrevealed slots exist)
        opp_alive_bench: list[tuple[str, ObservedPokemon]] = []
        if not opp_trapped:
            for mon in opp_side.team.values():
                if not mon.active and not mon.fainted:
                    opp_alive_bench.append((mon.species, mon))
            # If opponent still has unrevealed slots among their 3 brought mons, consider best preview answer
            unrevealed_alive = opp_side.alive_count(state.team_size) - sum(1 for m in opp_side.team.values() if not m.fainted)
            if unrevealed_alive > 0 and opp_side.preview_species:
                seen_ids = {_nid(m.species.split("-Mega")[0]) for m in opp_side.team.values()}
                for sp in opp_side.preview_species:
                    if _nid(sp) not in seen_ids:
                        opp_alive_bench.append((sp, ObservedPokemon(species=sp, hp_frac=1.0)))

        if opp_alive_bench and req.active_slot is not None:
            # Find opponent's best switch-in against our active Pokemon's moves
            best_sw_actor: Optional[_SimActor] = None
            best_sw_moves: list[str] = []
            best_sw_score = -999.0
            own_mv_ids = [m.move_id for m in req.moves if not m.disabled and m.pp > 0]
            for sp, ob in opp_alive_bench:
                b = self.belief.estimate_observed(ob, opp_mega_used=opp_side.mega_used)
                sw_act = self._make_opp_actor(ob, b, opp_side)
                haz = self._entry_hazard_frac_types(sw_act.types, sw_act.ability, sw_act.item, opp_side)
                if sw_act.hp_frac - haz <= 0.08:
                    continue
                inc_dmg, _ = self._best_attack_between(own_actor, sw_act, own_mv_ids, state, opp_side.screens)
                sw_mvs = [m for m, _ in (b.likely_moves or [])[:4]]
                ret_dmg, _ = self._best_attack_between(sw_act, own_actor, sw_mvs, state, own_side.screens)
                sc = (ret_dmg - 1.4 * (inc_dmg + haz))
                if sc > best_sw_score:
                    best_sw_score = sc
                    best_sw_actor = sw_act
                    best_sw_moves = sw_mvs
            # Only model opponent switching if they actually have a good switch-in AND current matchup looks bad for them
            own_best_vs_cur, _ = self._best_attack_between(own_actor, opp_actor, own_mv_ids, state, opp_side.screens)
            opp_best_vs_us = atk_scored[0][1] if atk_scored else 0.0
            if best_sw_actor is not None and best_sw_score > 0.10 and own_best_vs_cur > max(0.45, opp_best_vs_us * 1.15):
                actions.append(("switch", (best_sw_actor, best_sw_moves), 0.24))

        if not actions:
            actions.append(("move", MoveInfo("Neutral", "Normal", "Physical", 75), 1.0))

        # Normalize probabilities
        tot = sum(w for _, _, w in actions) or 1.0
        actions = [(kind, payload, w / tot) for kind, payload, w in actions]

        # Opponent may Mega Evolve + attack this turn
        if (
            opp_obs is not None
            and not opp_obs.is_mega
            and not opp_side.mega_used
            and opp_belief.mega_prob >= 0.25
            and opp_belief.likely_mega_form
        ):
            mega_act = self._make_opp_actor(opp_obs, opp_belief, opp_side, override_mega_form=opp_belief.likely_mega_form)
            if mega_act.is_mega:
                mega_moves = [m for m, _ in (opp_belief.likely_moves or [])[:4]]
                mega_atks: list[tuple[MoveInfo, float]] = []
                for mv_name, prior_p in raw_moves:
                    mi = lookup_move_info(mv_name)
                    if mi.category == "Status" or mi.base_power <= 0:
                        continue
                    mega_atks.append((mi, self._actor_damage(mega_act, own_actor, mi, state, own_side.screens) * max(0.25, prior_p)))
                mega_atks.sort(key=lambda x: x[1], reverse=True)
                n_mega = 2 if opp_belief.mega_prob >= 0.65 else 1
                n_mega = max(0, min(n_mega, 5 - len(actions), len(mega_atks)))
                if n_mega > 0:
                    p_mega_now = min(0.85, opp_belief.mega_prob * 0.90)
                    actions = [(kind, payload, w * (1.0 - p_mega_now)) for kind, payload, w in actions]
                    raw_w = [0.72, 0.28][:n_mega]
                    rw_tot = sum(raw_w)
                    for (mi, _), rw in zip(mega_atks[:n_mega], raw_w):
                        actions.append(("mega_move", (mega_act, mi, mega_moves), p_mega_now * rw / rw_tot))
        return actions

    def _turn2_continuation(
        self,
        my_act: _SimActor,
        my_moves: Sequence[str],
        opp_act: _SimActor,
        opp_moves: Sequence[str],
        state: BattleState | _SimField,
        own_side: SideState,
        opp_side: SideState,
    ) -> float:
        """Estimate expected Turn-2 exchange value when both Pokemon survive Turn 1."""
        if my_act.hp_frac <= 0.0 or opp_act.hp_frac <= 0.0:
            return 0.0
        my_dmg, my_prio = self._best_attack_between(my_act, opp_act, my_moves, state, opp_side.screens)
        opp_dmg, opp_prio = self._best_attack_between(opp_act, my_act, opp_moves, state, own_side.screens)

        my_spe = _actor_speed(my_act, state.weather)
        opp_spe = _actor_speed(opp_act, state.weather)
        if state.trick_room:
            my_spe, opp_spe = -my_spe, -opp_spe

        if my_prio != opp_prio:
            my_first_prob = 1.0 if my_prio > opp_prio else 0.0
        elif abs(my_spe - opp_spe) <= 5.0:
            my_first_prob = 0.5
        else:
            my_first_prob = 1.0 if my_spe > opp_spe else 0.0

        # Expected Turn-2 KO / HP swing (discounted by 0.55)
        val = 0.0
        for we_first, fp in ((True, my_first_prob), (False, 1.0 - my_first_prob)):
            if fp <= 0.0:
                continue
            m_hp = my_act.hp_frac
            o_hp = opp_act.hp_frac
            if we_first:
                o_hp = max(0.0, o_hp - my_dmg)
                if o_hp > 0.0:
                    m_hp = max(0.0, m_hp - opp_dmg)
            else:
                m_hp = max(0.0, m_hp - opp_dmg)
                if m_hp > 0.0:
                    o_hp = max(0.0, o_hp - my_dmg)
            swing = ((m_hp - my_act.hp_frac) - (o_hp - opp_act.hp_frac)) * 55.0
            if o_hp <= 0.0:
                swing += 58.0
            if m_hp <= 0.0:
                swing -= 52.0
            val += fp * swing
        return val

    def _mega_timing_adjustment(
        self,
        m_after: _SimActor,
        own_active: OwnPokemonSlot,
        mega_info: Optional[MegaFormInfo],
        req: RequestState,
        opp_side: SideState,
        team_size: int,
        opp_fainted: bool,
        pivoted_out: bool,
    ) -> float:
        """Small state-dependent value of Mega Evolving *now* that the 2-ply search cannot see:
        carry-over of the Mega form, the once-per-battle opportunity cost and pre-Mega abilities."""
        adj = 0.0
        other_mega_hp = max(
            (
                mon.hp_frac for mon in req.party
                if not mon.active and not mon.fainted and get_champions_dex().is_mega_stone(mon.item)
            ),
            default=0.0,
        )
        if other_mega_hp > 0.0:
            adj -= (45.0 if m_after.hp_frac <= 0.0 else 12.0) * other_mega_hp
        if m_after.hp_frac > 0.0:
            opp_rem = max(0, opp_side.alive_count(team_size) - (1 if opp_fainted else 0))
            adj += m_after.hp_frac * (4.0 + 1.5 * min(2, opp_rem))
            base_aid = _nid(own_active.ability)
            mega_aid = mega_info.ability_id if mega_info is not None else base_aid
            if (
                base_aid == "speedboost" and mega_aid != "speedboost"
                and m_after.boosts.get("spe", 0) < 2 and m_after.hp_frac > 0.25
            ):
                adj -= 16.0
            if base_aid == "intimidate" and mega_aid != "intimidate" and pivoted_out:
                adj -= 8.0
        return adj

    def _simulate_cell(
        self,
        my_action: str,
        own_active: OwnPokemonSlot,
        own_obs: Optional[ObservedPokemon],
        req: RequestState,
        opp_action: tuple[str, Any],
        opp_obs: ObservedPokemon,
        opp_belief: SpeciesBelief,
        state: BattleState,
        own_side: SideState,
        opp_side: SideState,
        *,
        actor_cache: Optional[dict[str, _SimActor]] = None,
    ) -> float:
        """Simulate one simultaneous (my_action, opp_action) pair + Turn-2 continuation.

        ``actor_cache`` holds the prebuilt own base / own Mega / opponent actors for this turn.
        """
        opp_kind, opp_payload = opp_action
        is_mega = my_action.startswith("move ") and my_action.endswith(" mega")
        cache = actor_cache if actor_cache is not None else {}
        fld = _SimField(state.weather, state.terrain, state.trick_room, state.team_size)

        # Determine our active actor & moves
        if my_action.startswith("switch "):
            sw_slot = int(my_action.split()[1])
            cand = req.party[sw_slot - 1]
            my_act = self._make_own_actor(cand, None, own_side, mega=False)
            haz = self._entry_hazard_frac(cand, own_side)
            my_act.hp_frac = max(0.0, my_act.hp_frac - haz)
            if my_act.hp_frac <= 0.01:
                return -220.0
            my_moves = list(cand.moves)
            my_start_hp = cand.hp_frac
            my_move_info: Optional[MoveInfo] = None
        else:
            mv_slot = int(my_action.split()[1])
            mv_opt = req.moves[mv_slot - 1]
            my_move_info = lookup_move_info(mv_opt.move_id)
            key = "own_mega" if is_mega else "own_base"
            base_actor = cache.get(key)
            if base_actor is None:
                base_actor = self._make_own_actor(own_active, own_obs, own_side, mega=is_mega)
                cache[key] = base_actor
            my_act = base_actor.clone()
            my_moves = [m.move_id for m in req.moves if not m.disabled and m.pp > 0]
            my_start_hp = own_active.hp_frac

        # Determine opponent actor & moves
        opp_cur_moves = [m for m, _ in (opp_belief.likely_moves or [])[:4]]
        opp_megaing = False
        if opp_kind == "switch":
            sw_opp_act, sw_opp_moves = opp_payload
            opp_act = sw_opp_act.clone()
            opp_haz = self._entry_hazard_frac_types(opp_act.types, opp_act.ability, opp_act.item, opp_side)
            opp_act.hp_frac = max(0.0, opp_act.hp_frac - opp_haz)
            opp_start_hp = sw_opp_act.hp_frac
            opp_moves = list(sw_opp_moves)
            opp_move_info: Optional[MoveInfo] = None
        elif opp_kind == "mega_move":
            mega_opp_act, opp_move_info, mega_moves = opp_payload
            opp_act = mega_opp_act.clone()
            opp_start_hp = opp_obs.hp_frac
            opp_moves = list(mega_moves) or opp_cur_moves
            opp_megaing = True
        else:
            opp_cur = cache.get("opp_cur")
            if opp_cur is None:
                opp_cur = self._make_opp_actor(opp_obs, opp_belief, opp_side)
                cache["opp_cur"] = opp_cur
            opp_act = opp_cur.clone()
            opp_start_hp = opp_obs.hp_frac
            opp_moves = opp_cur_moves
            opp_move_info = opp_payload

        # Intimidate drop on voluntary switch-in!
        if my_action.startswith("switch ") and _nid(my_act.ability) == "intimidate":
            _apply_intimidate(opp_act)

        # Mega Evolution happens after switches and before any move (Showdown order 103 -> 104 -> 200);
        # the faster (pre-Mega Speed) side Mega Evolves first, so the slower one's weather wins.
        if is_mega or opp_megaing:
            starters: list[tuple[float, _SimActor, _SimActor]] = []
            if is_mega:
                pre = cache.get("own_base")
                pre_spe = _actor_speed(pre, fld.weather) if pre is not None else my_act.spe
                starters.append((pre_spe, my_act, opp_act))
            if opp_megaing:
                pre_o = cache.get("opp_cur")
                pre_o_spe = _actor_speed(pre_o, fld.weather) if pre_o is not None else opp_act.spe
                starters.append((pre_o_spe, opp_act, my_act))
            starters.sort(key=lambda x: x[0], reverse=not fld.trick_room)
            for _, actor, foe in starters:
                _apply_on_start(actor, foe, fld)

        # Case 1: We voluntarily switch
        if my_action.startswith("switch "):
            if opp_move_info is not None and opp_move_info.category != "Status":
                inc = self._actor_damage(opp_act, my_act, opp_move_info, fld, own_side.screens)
                self._apply_hit(opp_act, my_act, opp_move_info, inc)
            if my_act.hp_frac <= 0.0:
                return -195.0
            t2 = self._turn2_continuation(my_act, my_moves, opp_act, opp_moves, fld, own_side, opp_side)
            hp_loss = (my_act.hp_frac - my_start_hp) * 100.0
            # Regenerator heals the Pokemon we switch out
            regen = 0.0
            if _nid(own_active.ability) == "regenerator" and not own_active.fainted:
                regen = min(1.0 / 3.0, 1.0 - own_active.hp_frac) * 30.0
            # Small anti-ping-pong damping for repeated switches
            switch_tax = -22.0 - 28.0 * self._consecutive_switches
            return hp_loss + t2 + switch_tax + regen

        # Case 2: We use a move
        assert my_move_info is not None
        mid = _nid(my_move_info.name)

        # First Impression fails after Turn 1 on the field!
        if mid == "firstimpression" and self._turns_on_field.get(_nid(own_active.species), 0) >= 1:
            return -220.0

        # Sucker Punch fails if opponent uses Status or switches!
        sucker_fails = (mid == "suckerpunch") and (
            opp_kind == "switch" or (opp_move_info is not None and opp_move_info.category == "Status")
        )

        # Check immunity / zero-damage attack early (against active target when opp stays)
        my_raw_dmg = 0.0 if (sucker_fails or my_move_info.category == "Status") else self._actor_damage(
            my_act, opp_act, my_move_info, fld, opp_side.screens
        )
        if my_move_info.category != "Status" and my_move_info.base_power > 0 and not sucker_fails and my_raw_dmg <= 0.0 and opp_kind != "switch":
            return -185.0

        # Resolve move order (switches and Mega Evolution already happened before moves;
        # post-Mega Speed / priority apply from this turn in Gen 9)
        if opp_kind == "switch":
            order_branches = [(True, 1.0)]
        else:
            assert opp_move_info is not None
            my_prio = _effective_priority(my_move_info, my_act.types, my_act.ability, my_act.item, fld.terrain)
            opp_prio = _effective_priority(opp_move_info, opp_act.types, opp_act.ability, opp_act.item, fld.terrain)
            my_spe = _actor_speed(my_act, fld.weather)
            opp_spe = _actor_speed(opp_act, fld.weather)
            if fld.trick_room:
                my_spe, opp_spe = -my_spe, -opp_spe
            if my_prio != opp_prio:
                order_branches = [(my_prio > opp_prio, 1.0)]
            elif abs(my_spe - opp_spe) <= 5.0:
                order_branches = [(True, 0.5), (False, 0.5)]
            else:
                order_branches = [(my_spe > opp_spe, 1.0)]

        my_self_drop = mid in _SELF_DROP_MOVES and _nid(my_act.ability) != "contrary"
        mega_info: Optional[MegaFormInfo] = None
        if is_mega:
            mega_info = get_champions_dex().resolve_mega_form(own_active.species, own_active.item)

        total_val = 0.0
        for we_first, branch_p in order_branches:
            m = my_act.clone()
            o = opp_act.clone()

            extra_bonus = 0.0
            i_protect = my_move_info.tag == "protect" and not self._last_move_was_protect
            opp_blocked = i_protect
            pivoted_out = False

            def do_my_action() -> None:
                nonlocal extra_bonus, pivoted_out
                if m.hp_frac <= 0.0:
                    return
                if my_move_info.category == "Status":
                    extra_bonus += self._apply_my_status_move(
                        my_move_info, m, o, fld, own_side, opp_side
                    )
                elif not sucker_fails:
                    dmg = self._actor_damage(m, o, my_move_info, fld, opp_side.screens)
                    self._apply_hit(m, o, my_move_info, dmg)
                    if my_move_info.tag == "pivot" and m.hp_frac > 0.0 and o.hp_frac > 0.0:
                        pivoted_out = True
                        extra_bonus += 18.0
                        if _nid(m.ability) == "regenerator":
                            m.hp_frac = min(1.0, m.hp_frac + 1.0 / 3.0)
                else:
                    extra_bonus -= 25.0

            def do_opp_action() -> None:
                nonlocal extra_bonus
                if o.hp_frac <= 0.0 or opp_move_info is None:
                    return
                if opp_blocked:
                    # Champions: Piercing Drill / Unseen Fist contact moves hit through Protect at 0.25x
                    if (
                        opp_move_info.category != "Status"
                        and _nid(o.ability) in _PROTECT_PIERCERS
                        and _is_contact(opp_move_info, _nid(opp_move_info.name))
                    ):
                        o_dmg = 0.25 * self._actor_damage(o, m, opp_move_info, fld, own_side.screens)
                        self._apply_hit(o, m, opp_move_info, o_dmg)
                    return
                if opp_move_info.category == "Status":
                    if opp_move_info.tag == "recovery":
                        o.hp_frac = min(1.0, o.hp_frac + 0.5)
                    elif opp_move_info.tag == "setup":
                        o_mid = _nid(opp_move_info.name)
                        for st, dlt in _SETUP_DELTAS.get(o_mid, {"atk": 1}).items():
                            _boost(o, st, dlt)
                        extra_bonus -= 22.0
                else:
                    o_dmg = self._actor_damage(o, m, opp_move_info, fld, own_side.screens)
                    self._apply_hit(o, m, opp_move_info, o_dmg)

            if we_first:
                do_my_action()
                do_opp_action()
            else:
                do_opp_action()
                if m.hp_frac > 0.0:
                    do_my_action()
                elif (
                    opp_move_info is not None
                    and my_move_info.category != "Status"
                    and my_move_info.base_power > 0
                    and not sucker_fails
                ):
                    # Even if opponent's mean roll KOs us, account for miss chance / low roll survival
                    # so we ALWAYS click our highest-impact attack instead of tying with Status moves!
                    survive_p = max(0.08, 1.0 - opp_move_info.accuracy)
                    potential_dmg = self._actor_damage(m, o, my_move_info, fld, opp_side.screens)
                    extra_bonus += survive_p * (min(o.hp_frac, potential_dmg) * 85.0 + (95.0 if potential_dmg >= o.hp_frac else 0.0))

            # Passive end-of-turn effects (Leftovers / Grassy Terrain / Burn / Poison / Sand / abilities)
            w_low = (fld.weather or "").lower()
            for actor in (m, o):
                if actor.hp_frac <= 0.0:
                    continue
                a_aid = _nid(actor.ability)
                if _nid(actor.item) == "leftovers":
                    actor.hp_frac = min(1.0, actor.hp_frac + 0.0625)
                if actor is m and fld.terrain and "grassy" in fld.terrain.lower() and _is_grounded(m.types, m.ability, m.item):
                    m.hp_frac = min(1.0, m.hp_frac + 0.0625)
                if actor.status in ("brn", "psn", "tox") and a_aid != "magicguard":
                    actor.hp_frac = max(0.0, actor.hp_frac - 0.08)
                if (
                    "sand" in w_low
                    and not any(t in actor.types for t in ("Rock", "Ground", "Steel"))
                    and a_aid not in ("sandforce", "sandrush", "sandveil", "overcoat", "magicguard")
                    and _nid(actor.item) != "safetygoggles"
                ):
                    actor.hp_frac = max(0.0, actor.hp_frac - 0.0625)
                if a_aid == "solarpower" and _is_sun(fld.weather):
                    actor.hp_frac = max(0.0, actor.hp_frac - 0.125)
                if a_aid == "speedboost" and actor.hp_frac > 0.0:
                    _boost(actor, "spe", 1)

            hp_swing = ((m.hp_frac - my_start_hp) - (o.hp_frac - opp_start_hp)) * 100.0
            ko_swing = 0.0
            if o.hp_frac <= 0.0:
                ko_swing += 140.0
                # Clean KO tie-breaker: prefer 100% accurate, non-locking, non-recoil, high-margin KO moves
                ko_swing += my_move_info.accuracy * 8.0 + min(0.5, max(0.0, my_raw_dmg - opp_start_hp)) * 12.0
                if mid in ("outrage", "thrash", "petaldance"):
                    ko_swing -= 9.0
                if my_self_drop:
                    ko_swing -= 6.0
                if mid in _RECOIL_FRAC:
                    ko_swing -= 5.0
            if m.hp_frac <= 0.0:
                ko_swing -= 120.0

            # Turn-2 continuation (evaluates boosted sweeps, 2HKO tempo, pivot switches, and safe sacks!)
            t2 = 0.0
            if m.hp_frac > 0.0 and o.hp_frac > 0.0:
                if pivoted_out:
                    # Pivot brings in our best healthy bench mon for free!
                    t2 = self._best_bench_continuation(req, o, opp_moves, fld, own_side, opp_side)
                else:
                    t2 = self._turn2_continuation(m, my_moves, o, opp_moves, fld, own_side, opp_side)
            elif m.hp_frac <= 0.0 and o.hp_frac > 0.0:
                # Sacking a doomed active grants a FREE safe switch-in for our best remaining bench mon!
                # Crediting part of that prevents hard-switching a win-con into a fatal hit.
                t2 = 0.45 * self._best_bench_continuation(req, o, opp_moves, fld, own_side, opp_side)

            # Setup sweep value against opponent's remaining alive team (only if we survived with healthy HP!)
            if my_move_info.tag == "setup" and m.hp_frac >= 0.30 and _nid(o.ability) != "unaware":
                opp_alive = opp_side.alive_count(state.team_size)
                # Boosting against an opponent we still lose Turn-2 to is bad; boosting when we dominate Turn-2 is huge!
                if t2 > 15.0:
                    extra_bonus += 22.0 + 10.0 * max(0, opp_alive - 1)
                elif m.hp_frac < 0.35:
                    extra_bonus -= 25.0

            if is_mega:
                extra_bonus += self._mega_timing_adjustment(
                    m, own_active, mega_info, req, opp_side, state.team_size,
                    opp_fainted=o.hp_frac <= 0.0, pivoted_out=pivoted_out,
                )

            total_val += branch_p * (hp_swing + ko_swing + t2 + extra_bonus)

        return total_val

    def _apply_my_status_move(
        self,
        info: MoveInfo,
        m: _SimActor,
        o: _SimActor,
        state: BattleState | _SimField,
        own_side: SideState,
        opp_side: SideState,
    ) -> float:
        mid = _nid(info.name)
        o_aid = _nid(o.ability)
        m_aid = _nid(m.ability)
        if info.tag == "protect":
            if self._last_move_was_protect:
                return -160.0
            has_passive = (_nid(m.item) == "leftovers" and m.hp_frac < 0.85) or (o.status in ("brn", "psn", "tox"))
            return 10.0 if has_passive else -32.0

        # Magic Bounce reflects hazards and targeted status moves back at us
        if o_aid == "magicbounce" and "reflectable" in info.flags and m_aid not in _MOLD_BREAKERS:
            return -110.0
        # Prankster-boosted status moves fail against Dark-type targets
        if m_aid == "prankster" and "Dark" in o.types and info.tag == "status" and "reflectable" in info.flags:
            return -95.0

        if info.tag == "recovery":
            if mid == "rest":
                if m.hp_frac < 0.38:
                    m.hp_frac = 1.0
                    m.status = "slp"
                    return 28.0
                return -65.0
            if m.hp_frac < 0.65:
                heal = 0.5
                if mid in _SUN_HEAL_MOVES:
                    w = (state.weather or "").lower()
                    if _is_sun(state.weather, m_aid):
                        heal = 2.0 / 3.0
                    elif w and ("rain" in w or "sand" in w or "snow" in w or "hail" in w):
                        heal = 0.25
                healed = min(1.0, m.hp_frac + heal) - m.hp_frac
                m.hp_frac = min(1.0, m.hp_frac + heal)
                return healed * 75.0
            return -45.0

        if info.tag == "setup":
            # Never boost in front of Unaware unless it's pure Speed boost
            deltas = _SETUP_DELTAS.get(mid, {"atk": 1})
            if o_aid == "unaware" and "spe" not in deltas:
                return -65.0
            if mid == "bellydrum":
                if m.hp_frac <= 0.52:
                    return -120.0
                m.hp_frac -= 0.5
            # Cap over-boosting (diminishing returns past +2)
            cur_max = max(m.boosts.get("atk", 0), m.boosts.get("spa", 0))
            if cur_max >= 3:
                return -40.0
            for st, dlt in deltas.items():
                _boost(m, st, dlt)
            return 18.0  # Main payoff comes naturally from Turn-2 continuation!

        if info.tag == "hazard":
            opp_alive = opp_side.alive_count(state.team_size)
            if mid == "stealthrock" and opp_side.hazards.get("stealth_rock", 0) == 0 and opp_alive >= 2:
                return 55.0 + 10.0 * (opp_alive - 2)
            if mid == "spikes" and opp_side.hazards.get("spikes", 0) < 2 and opp_alive >= 2:
                return 38.0
            return -55.0

        if info.tag == "status":
            if o.status is not None:
                return -55.0
            if o_aid == "goodasgold":
                return -95.0
            if mid == "thunderwave":
                if "Ground" in o.types or "Electric" in o.types:
                    return -95.0
                o.status = "par"
                o.spe *= 0.5
                return 42.0 if o.spe * 2.0 > m.spe else 22.0
            if mid == "willowisp":
                if "Fire" in o.types or o_aid in ("thermalexchange", "waterveil", "waterbubble", "flashfire"):
                    return -95.0
                o.status = "brn"
                return 55.0 if o.atk >= o.spa else 18.0
            if mid == "toxic":
                if "Poison" in o.types or "Steel" in o.types:
                    return -95.0
                o.status = "tox"
                return 48.0
            if mid == "spore":
                if "Grass" in o.types:
                    return -95.0
                o.status = "slp"
                return 68.0
            if mid == "taunt":
                return 32.0 if o.hp_frac >= 0.5 else -15.0
            return 28.0

        if info.tag == "screen":
            if mid == "trickroom":
                return 55.0 if (not state.trick_room and m.spe < o.spe) else -55.0
            return 42.0

        return -15.0

    def _best_bench_continuation(
        self,
        req: RequestState,
        opp_act: _SimActor,
        opp_moves: Sequence[str],
        state: BattleState | _SimField,
        own_side: SideState,
        opp_side: SideState,
    ) -> float:
        best = -20.0
        for mon in req.party:
            if mon.active or mon.fainted:
                continue
            cand = self._make_own_actor(mon, None, own_side, mega=False)
            haz = self._entry_hazard_frac(mon, own_side)
            cand.hp_frac = max(0.0, cand.hp_frac - haz)
            if cand.hp_frac <= 0.05:
                continue
            sc = self._turn2_continuation(cand, mon.moves, opp_act, opp_moves, state, own_side, opp_side) - haz * 80.0
            if sc > best:
                best = sc
        return best

    def _score_force_switch(
        self,
        cand: OwnPokemonSlot,
        opp_obs: ObservedPokemon,
        opp_belief: SpeciesBelief,
        state: BattleState,
        own_side: SideState,
        opp_side: SideState,
    ) -> float:
        my_act = self._make_own_actor(cand, None, own_side, mega=False)
        haz = self._entry_hazard_frac(cand, own_side)
        my_act.hp_frac = max(0.0, my_act.hp_frac - haz)
        if my_act.hp_frac <= 0.01:
            return -220.0
        opp_act = self._make_opp_actor(opp_obs, opp_belief, opp_side)
        if _nid(my_act.ability) == "intimidate":
            if _nid(opp_act.ability) not in ("clearbody", "defiant", "competitive", "contrary"):
                opp_act.boosts["atk"] = max(-6, opp_act.boosts.get("atk", 0) - 1)
        opp_moves = [m for m, _ in (opp_belief.likely_moves or [])[:4]]
        t2 = self._turn2_continuation(my_act, cand.moves, opp_act, opp_moves, state, own_side, opp_side)
        # Prefer bringing in a revenge killer that immediately KOs or walls the opponent
        my_dmg, my_prio = self._best_attack_between(my_act, opp_act, cand.moves, state, opp_side.screens)
        faster = _actor_speed(my_act, state.weather) >= _actor_speed(opp_act, state.weather)
        ko_ready = 38.0 if (my_dmg >= opp_act.hp_frac and (faster or my_prio > 0)) else 0.0
        return t2 + ko_ready + my_act.hp_frac * 25.0 - haz * 90.0

    # ------------------------------------------------------------------
    # Public Action Scoring & Selection
    # ------------------------------------------------------------------
    def score_actions(self, state: BattleState, req: RequestState) -> list[tuple[str, float]]:
        """Score every legal action using 2-ply simultaneous game-matrix search."""
        legal = extract_legal_actions(req)
        if not legal:
            return [("default", 0.0)]

        own_side = state.get_side(self.side_id)
        opp_side = state.get_opponent_side(self.side_id)
        opp_obs = opp_side.active_pokemon
        if opp_obs is None:
            return [(a, 0.0) for a in legal]

        # Track Disguise breaks & turns on field for First Impression accuracy
        if opp_obs.hp_frac < 0.99:
            self._disguise_broken.add(f"opp:{normalize_id(opp_obs.species)}")
        own_active = req.active_slot
        if own_active is not None:
            if own_active.hp_frac < 0.99:
                self._disguise_broken.add(f"own:{normalize_id(own_active.species)}")
            cur_sp_id = normalize_id(own_active.species)
            if cur_sp_id != self._last_active_species:
                self._turns_on_field[cur_sp_id] = 0
                self._last_active_species = cur_sp_id

        opp_belief = self.belief.estimate_observed(
            opp_obs, opp_mega_used=opp_side.mega_used and not opp_obs.is_mega
        )

        if req.force_switch:
            scored_sw: list[tuple[str, float]] = []
            for act in legal:
                if act.startswith("switch "):
                    slot = int(act.split()[1])
                    val = self._score_force_switch(req.party[slot - 1], opp_obs, opp_belief, state, own_side, opp_side)
                    scored_sw.append((act, val))
                else:
                    scored_sw.append((act, -100.0))
            scored_sw.sort(key=lambda x: x[1], reverse=True)
            return scored_sw

        if own_active is None:
            return [(a, 0.0) for a in legal]

        own_obs = own_side.active_pokemon
        own_actor = self._make_own_actor(own_active, own_obs, own_side, mega=False)
        opp_actor = self._make_opp_actor(opp_obs, opp_belief, opp_side)
        actor_cache: dict[str, _SimActor] = {"own_base": own_actor, "opp_cur": opp_actor}
        if req.can_mega_evo:
            actor_cache["own_mega"] = self._make_own_actor(own_active, own_obs, own_side, mega=True)
        opp_actions = self._opp_plausible_actions(
            opp_actor, opp_belief, own_actor, state, own_side, opp_side, req, opp_obs=opp_obs
        )

        # Build payoff matrix M[my_action][opp_action]
        scored: list[tuple[str, float]] = []
        for act in legal:
            if not (act.startswith("move ") or act.startswith("switch ")):
                scored.append((act, -100.0))
                continue
            cell_vals: list[tuple[float, float]] = []
            for opp_kind, opp_payload, prior_w in opp_actions:
                v = self._simulate_cell(
                    act, own_active, own_obs, req,
                    (opp_kind, opp_payload), opp_obs, opp_belief,
                    state, own_side, opp_side,
                    actor_cache=actor_cache,
                )
                cell_vals.append((v, prior_w))

            # Blend prior-weighted expectation (70%) + worst-case minimax caution (30%)
            # so the agent respects strong punish reads while staying solid!
            exp_v = sum(v * w for v, w in cell_vals)
            min_v = min(v for v, _ in cell_vals)
            combined = 0.72 * exp_v + 0.28 * min_v
            scored.append((act, combined))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored

    def choose_action(self, state: BattleState, req: RequestState) -> str:
        scored = self.score_actions(state, req)
        if not scored:
            return "default"
        best_act = max(scored, key=lambda item: item[1] + self._rng.uniform(-0.12, 0.12))[0]

        if best_act.startswith("switch "):
            self._consecutive_switches += 1
            self._last_move_was_protect = False
            self._last_active_species = None
        else:
            self._consecutive_switches = 0
            self._last_move_was_protect = False
            if req.active_slot is not None:
                sp_id = normalize_id(req.active_slot.species)
                self._turns_on_field[sp_id] = self._turns_on_field.get(sp_id, 0) + 1
            if best_act.startswith("move "):
                try:
                    slot = int(best_act.split()[1])
                    if 1 <= slot <= len(req.moves) and lookup_move_info(req.moves[slot - 1].move_id).tag == "protect":
                        self._last_move_was_protect = True
                except (ValueError, IndexError):
                    pass
        return best_act
