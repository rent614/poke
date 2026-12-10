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
from typing import TYPE_CHECKING, Optional, Sequence

from poke_md.agents.base import BattleAgent
from poke_md.agents.belief import MoveInfo, OpponentBeliefTracker, SpeciesBelief, lookup_move_info
from poke_md.agents.heuristic_agent import _boost_multiplier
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


def _is_grounded(types: Sequence[str], ability: Optional[str], item: Optional[str]) -> bool:
    if "Flying" in types:
        return False
    if ability and normalize_id(ability) == "levitate":
        return False
    if item and normalize_id(item) == "airballoon":
        return False
    return True


def _effective_priority(move: MoveInfo, attacker_types: Sequence[str], attacker_ability: Optional[str], attacker_item: Optional[str], terrain: Optional[str]) -> int:
    prio = move.priority
    mid = normalize_id(move.name)
    if mid == "grassyglide" and terrain and "grassy" in terrain.lower():
        if _is_grounded(attacker_types, attacker_ability, attacker_item):
            prio = max(prio, 1)
    if attacker_ability and normalize_id(attacker_ability) == "prankster" and move.category == "Status":
        prio = max(prio, 1)
    if attacker_ability and normalize_id(attacker_ability) == "galewings" and move.move_type == "Flying":
        prio = max(prio, 1)
    return prio


def _item_damage_mult(item: Optional[str], move: MoveInfo) -> float:
    if not item:
        return 1.0
    iid = normalize_id(item)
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
    if iid in _TYPE_BOOST_ITEMS and _TYPE_BOOST_ITEMS[iid] == move.move_type:
        return 1.2
    return 1.0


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
    """High-accuracy Lv50 Gen 9 / Champions damage fraction approximation."""
    if move.category == "Status" or move.base_power <= 0:
        return 0.0

    mid = normalize_id(move.name)
    def_aid = normalize_id(defender_ability or "")
    atk_aid = normalize_id(attacker_ability or "")
    def_iid = normalize_id(defender_item or "")
    atk_iid = normalize_id(attacker_item or "")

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
    if move.move_type == "Ground" and def_iid == "airballoon":
        return 0.0

    # Type effectiveness (Mold Breaker ignores defensive immunity abilities)
    eff_def_ability = None if atk_aid in ("moldbreaker", "teravolt", "turboblaze") else defender_ability
    eff = type_effectiveness(move.move_type, defender_types, defender_ability=eff_def_ability)
    if eff <= 0.0:
        return 0.0

    # Tinted Lens doubles resisted hits
    if atk_aid == "tintedlens" and eff < 1.0:
        eff *= 2.0

    # Filter / Solid Rock / Prism Armor
    if eff > 1.0 and def_aid in ("filter", "solidrock", "prismarmor") and eff_def_ability is not None:
        eff *= 0.75

    # Resist berries (e.g. Shuca Berry for Ground)
    if eff > 1.0 and def_iid == "shucaberry" and move.move_type == "Ground":
        eff *= 0.5

    bp = float(move.base_power)
    # Technician
    if atk_aid == "technician" and bp <= 60.0:
        bp *= 1.5

    # Weather modifiers
    w = (weather or "").lower()
    weather_mult = 1.0
    if "sun" in w or "sunny" in w or "desolate" in w:
        if move.move_type == "Fire":
            weather_mult = 1.5
        elif move.move_type == "Water":
            weather_mult = 0.5
    elif "rain" in w or "primordial" in w:
        if move.move_type == "Water":
            weather_mult = 1.5
        elif move.move_type == "Fire":
            weather_mult = 0.5

    # Terrain modifiers
    t = (terrain or "").lower()
    terrain_mult = 1.0
    atk_grounded = _is_grounded(attacker_types, attacker_ability, attacker_item)
    def_grounded = _is_grounded(defender_types, defender_ability, defender_item)
    if "grassy" in t:
        if move.move_type == "Grass" and atk_grounded:
            terrain_mult *= 1.3
        if mid in ("earthquake", "bulldoze", "magnitude") and def_grounded:
            terrain_mult *= 0.5
    elif "electric" in t:
        if move.move_type == "Electric" and atk_grounded:
            terrain_mult *= 1.3
    elif "psychic" in t:
        if move.move_type == "Psychic" and atk_grounded:
            terrain_mult *= 1.3
    elif "misty" in t:
        if move.move_type == "Dragon" and def_grounded:
            terrain_mult *= 0.5

    # STAB & Adaptability
    has_stab = move.move_type in attacker_types
    if has_stab:
        stab = 2.0 if atk_aid == "adaptability" else 1.5
    else:
        stab = 1.0

    # Offensive ability multipliers
    abil_mult = 1.0
    if atk_aid in ("hugepower", "purepower") and move.category == "Physical":
        abil_mult = 2.0
    elif atk_aid == "dragonsmaw" and move.move_type == "Dragon":
        abil_mult = 1.5
    elif atk_aid == "transistor" and move.move_type == "Electric":
        abil_mult = 1.3
    elif atk_aid in ("toughclaws", "sheerforce", "sharpness", "strongjaw"):
        abil_mult = 1.3
    elif atk_aid == "supremeoverlord":
        abil_mult = 1.15

    # Defensive ability multipliers
    def_abil_mult = 1.0
    if eff_def_ability is not None:
        if def_aid in ("multiscale", "shadowshield") and defender_hp_frac >= 0.99:
            def_abil_mult *= 0.5
        elif def_aid == "fluffy":
            if move.category == "Physical" and mid not in _NON_CONTACT_PHYSICAL:
                def_abil_mult *= 0.5
            if move.move_type == "Fire":
                def_abil_mult *= 2.0
        elif def_aid == "furcoat" and move.category == "Physical":
            def_abil_mult *= 0.5
        elif def_aid == "icescales" and move.category == "Special":
            def_abil_mult *= 0.5
        elif def_aid == "thickfat" and move.move_type in ("Fire", "Ice"):
            def_abil_mult *= 0.5
        elif def_aid == "purifyingsalt" and move.move_type == "Ghost":
            def_abil_mult *= 0.5

    # Weather stat boosts (Sand SpD for Rock, Snow Def for Ice)
    eff_def = float(def_stat)
    if "sand" in w and "Rock" in defender_types and move.category == "Special":
        eff_def *= 1.5
    if ("snow" in w or "hail" in w) and "Ice" in defender_types and move.category == "Physical":
        eff_def *= 1.5

    # Screens (Singles = 0.5x)
    screen_mult = 1.0
    if defender_screens:
        if defender_screens.get("aurora_veil", 0) > 0:
            screen_mult = 0.5
        elif move.category == "Physical" and defender_screens.get("reflect", 0) > 0:
            screen_mult = 0.5
        elif move.category == "Special" and defender_screens.get("light_screen", 0) > 0:
            screen_mult = 0.5

    item_mult = _item_damage_mult(attacker_item, move)
    if atk_iid == "expertbelt" and eff > 1.0:
        item_mult *= 1.2

    eff_atk = float(atk_stat) * mega_offense_boost * abil_mult
    if move.category == "Physical" and attacker_burned and atk_aid != "guts":
        eff_atk *= 0.5
    elif move.category == "Physical" and attacker_burned and atk_aid == "guts":
        eff_atk *= 1.5

    raw = (((22.0 * bp * (eff_atk / max(45.0, eff_def))) / 50.0) + 2.0)
    dmg = raw * stab * eff * 0.925 * item_mult * weather_mult * terrain_mult * def_abil_mult * screen_mult
    return max(0.0, min(1.8, dmg / max(80.0, defender_hp_max)))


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


class TacticalSearchAgent(BattleAgent):
    """2-ply simultaneous game-matrix agent with full mechanics & joint 6->3 preview."""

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
    ) -> dict[str, float]:
        """Compute realistic Lv50 stats using exact Champions SP formula & meta priors."""
        key = normalize_id(opp_obs.species)
        meta_cands = self._meta_by_species.get(key)
        bs = opp_belief.base_stats
        mega_mult = 1.15 if opp_obs.is_mega else 1.0

        # If we have a matching meta set, compute exact Lv50 stats from its SP & nature!
        if meta_cands:
            best_set = meta_cands[0]
            if opp_obs.revealed_item:
                rid = normalize_id(opp_obs.revealed_item)
                for ps in meta_cands:
                    if normalize_id(ps.item) == rid:
                        best_set = ps
                        break
            s_bs = best_set.base_stats or bs
            sp = best_set.sp or {}
            nat = best_set.nature or "Hardy"
            try:
                hp = float(calc_lv50_stat("hp", int(s_bs.get("hp", 85)), int(sp.get("hp", 0)), nat))
                atk = float(calc_lv50_stat("atk", int(s_bs.get("atk", 95)), int(sp.get("atk", 0)), nat)) * mega_mult
                dfn = float(calc_lv50_stat("def", int(s_bs.get("def", 90)), int(sp.get("def", 0)), nat)) * mega_mult
                spa = float(calc_lv50_stat("spa", int(s_bs.get("spa", 95)), int(sp.get("spa", 0)), nat)) * mega_mult
                spd = float(calc_lv50_stat("spd", int(s_bs.get("spd", 90)), int(sp.get("spd", 0)), nat)) * mega_mult
                spe = float(calc_lv50_stat("spe", int(s_bs.get("spe", 90)), int(sp.get("spe", 0)), nat)) * mega_mult
            except ValueError:
                hp, atk, dfn, spa, spd, spe = self._fallback_lv50_stats(bs, mega_mult)
        else:
            hp, atk, dfn, spa, spd, spe = self._fallback_lv50_stats(bs, mega_mult)

        item_id = normalize_id(opp_obs.revealed_item or opp_belief.likely_item or "")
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
    def _fallback_lv50_stats(bs: dict[str, int], mega_mult: float) -> tuple[float, float, float, float, float, float]:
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
    def _pair_matchup_score(self, own: OwnPokemonSlot, opp_species: str) -> float:
        """Signed 1v1 matchup score in roughly [-1.2, +1.2] for Team Preview."""
        dummy_obs = ObservedPokemon(species=opp_species)
        opp_belief = self.belief.estimate_observed(dummy_obs)
        own_types = self.belief.get_types(own.species)
        opp_stats = self._estimate_opp_stats_exact(opp_belief, dummy_obs)

        # Our best attack vs opponent
        best_off = 0.0
        has_prio_ko = False
        for mv_id in own.moves:
            mi = lookup_move_info(mv_id)
            if mi.category == "Status" or mi.base_power <= 0:
                continue
            atk = float(own.stats.get("atk", 120) if mi.category == "Physical" else own.stats.get("spa", 120))
            opp_df = opp_stats["def"] if mi.category == "Physical" else opp_stats["spd"]
            dmg = _estimate_damage_frac(
                mi, atk, opp_df, own_types, opp_belief.types, opp_stats["hp"],
                attacker_ability=own.ability,
                defender_ability=opp_belief.likely_ability,
                attacker_item=own.item,
                defender_item=opp_belief.likely_item,
            ) * mi.accuracy
            if dmg > best_off:
                best_off = dmg
                has_prio_ko = mi.priority > 0 and dmg >= 0.65

        # Opponent's best attack vs us
        opp_best = 0.0
        opp_moves = opp_belief.likely_moves or [(f"{t} STAB", 0.5) for t in opp_belief.types]
        for mv_name, _ in opp_moves[:5]:
            mi = lookup_move_info(mv_name)
            if mi.category == "Status" or mi.base_power <= 0:
                continue
            o_atk = opp_stats["atk"] if mi.category == "Physical" else opp_stats["spa"]
            my_df = float(own.stats.get("def", 100) if mi.category == "Physical" else own.stats.get("spd", 100))
            if normalize_id(own.item) == "assaultvest" and mi.category == "Special":
                my_df *= 1.5
            dmg = _estimate_damage_frac(
                mi, o_atk, my_df, opp_belief.types, own_types, float(own.hp_max or 175),
                attacker_ability=opp_belief.likely_ability,
                defender_ability=own.ability,
                attacker_item=opp_belief.likely_item,
                defender_item=own.item,
            ) * mi.accuracy
            if dmg > opp_best:
                opp_best = dmg

        own_spe = float(own.stats.get("spe", 100)) * (1.5 if normalize_id(own.item) == "choicescarf" else 1.0)
        speed_edge = 0.18 if (own_spe > opp_stats["spe"] + 2.0 or has_prio_ko) else (-0.12 if opp_stats["spe"] > own_spe + 2.0 else 0.0)
        # Focus Sash / Multiscale / Disguise give reliable 1v1 insurance
        sash_edge = 0.14 if normalize_id(own.item) == "focussash" or normalize_id(own.ability) in ("multiscale", "disguise", "sturdy") else 0.0
        # Cap damages so 1.8 overkill doesn't distort average
        return min(1.15, best_off) - min(1.15, opp_best) + speed_edge + sash_edge

    def score_team_previews(self, state: BattleState, req: RequestState) -> list[tuple[str, float]]:
        """Score all valid 3-mon combinations x 3 leads for joint coverage, synergy & lead strength."""
        n = len(req.party)
        k = min(req.max_team_size, n)
        if k <= 0:
            return [("team 1", 1.0)]
        opp_species = state.get_opponent_side(self.side_id).preview_species
        if not opp_species:
            return [(f"team {''.join(str(i) for i in range(1, k + 1))}", 1.0)]

        # Precompute 6 x |opp| matchup matrix
        mat: list[list[float]] = [
            [self._pair_matchup_score(mon, opp_sp) for opp_sp in opp_species]
            for mon in req.party
        ]
        is_mega_slot = [normalize_id(mon.item).endswith("ite") or normalize_id(mon.item) in {"charizarditex", "charizarditey", "mewtwonitex", "mewtwonitey", "garchompitez"} for mon in req.party]
        # More accurate mega check via common stone suffix / name
        for i, mon in enumerate(req.party):
            iid = normalize_id(mon.item)
            if iid in ("eviolite", "whiteherb", "expertbelt"):
                is_mega_slot[i] = False
            elif iid.endswith(("ite", "itex", "itey", "itez")) and iid not in ("eviolite", "lightclay"):
                is_mega_slot[i] = True

        # Lead affinity (hazard setters, pivots, fast sash/scarf, intimidate)
        lead_bonus: list[float] = []
        for mon in req.party:
            lb = 0.0
            mids = {normalize_id(m) for m in mon.moves}
            if "stealthrock" in mids or "spikes" in mids:
                lb += 0.22
            if normalize_id(mon.item) == "focussash":
                lb += 0.20
            if any(m in mids for m in ("uturn", "voltswitch", "flipturn", "partingshot")):
                lb += 0.14
            if normalize_id(mon.ability) in ("intimidate", "drought", "drizzle", "sandstream", "grassysurge"):
                lb += 0.12
            if "suckerpunch" in mids and normalize_id(mon.ability) == "supremeoverlord":
                lb -= 0.18  # Prefer saving Kingambit for late game
            lead_bonus.append(lb)

        scored: list[tuple[str, float]] = []
        for combo in itertools.combinations(range(n), k):
            # Penalize bringing 2+ Mega Stone holders (can only Mega Evolve 1 per battle)
            mega_cnt = sum(1 for i in combo if is_mega_slot[i])
            mega_pen = -2.5 * max(0, mega_cnt - 1) + (0.18 if mega_cnt == 1 else 0.0)

            # Joint coverage across every opponent Pokemon:
            # We want at least ONE good answer to EVERY opponent mon (min-max + mean best)
            best_per_opp = [max(mat[i][j] for i in combo) for j in range(len(opp_species))]
            mean_best = sum(best_per_opp) / len(best_per_opp)
            worst_uncovered = min(best_per_opp)
            avg_all = sum(mat[i][j] for i in combo for j in range(len(opp_species))) / (k * len(opp_species))

            # Defensive synergy: avoid bringing 3 mons all weak to the same common attacking type
            combo_types = [self.belief.get_types(req.party[i].species) for i in combo]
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
                lead_avg = sum(mat[lead_idx]) / len(opp_species)
                lead_worst = min(mat[lead_idx])
                total = trio_base + 0.55 * lead_avg + 0.20 * lead_worst + lead_bonus[lead_idx]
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
        types = list(self.belief.get_types(mon.species))
        boosts = dict(obs.boosts) if obs is not None else {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0}
        spe = float(mon.stats.get("spe", 110))
        if normalize_id(mon.item) == "choicescarf":
            spe *= 1.5
        if obs is not None and obs.status == "par":
            spe *= 0.5
        if own_side.screens.get("tailwind", 0) > 0:
            spe *= 2.0
        if mega:
            spe *= 1.08
        spd = float(mon.stats.get("spd", 100))
        if normalize_id(mon.item) == "assaultvest":
            spd *= 1.5
        disguise = (
            normalize_id(mon.ability) == "disguise"
            and mon.hp_frac >= 0.99
            and f"own:{normalize_id(mon.species)}" not in self._disguise_broken
        )
        return _SimActor(
            species=mon.species,
            types=types,
            hp_frac=mon.hp_frac,
            hp_max=float(mon.hp_max or 175),
            atk=float(mon.stats.get("atk", 110)) * (1.16 if mega else 1.0),
            dfn=float(mon.stats.get("def", 100)) * (1.10 if mega else 1.0),
            spa=float(mon.stats.get("spa", 110)) * (1.16 if mega else 1.0),
            spd=spd * (1.10 if mega else 1.0),
            spe=spe,
            ability=mon.ability,
            item=mon.item,
            status=mon.status,
            boosts=boosts,
            disguise_intact=disguise,
            is_mega=mega or (obs.is_mega if obs else False),
        )

    def _make_opp_actor(
        self,
        opp_obs: ObservedPokemon,
        opp_belief: SpeciesBelief,
        opp_side: SideState,
    ) -> _SimActor:
        st = self._estimate_opp_stats_exact(opp_belief, opp_obs, opp_side)
        abil = opp_obs.revealed_ability or opp_belief.likely_ability or ""
        item = opp_obs.revealed_item or opp_belief.likely_item or ""
        disguise = (
            normalize_id(abil) == "disguise"
            and opp_obs.hp_frac >= 0.99
            and f"opp:{normalize_id(opp_obs.species)}" not in self._disguise_broken
        )
        return _SimActor(
            species=opp_obs.species,
            types=list(opp_belief.types),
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
            is_mega=opp_obs.is_mega,
        )

    def _actor_damage(
        self,
        atk_actor: _SimActor,
        def_actor: _SimActor,
        move: MoveInfo,
        state: BattleState,
        def_screens: dict[str, int],
    ) -> float:
        if move.category == "Status" or move.base_power <= 0:
            return 0.0
        def_unaware = normalize_id(def_actor.ability) == "unaware"
        atk_unaware = normalize_id(atk_actor.ability) == "unaware"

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
        ) * move.accuracy

    def _best_attack_between(
        self,
        atk_actor: _SimActor,
        def_actor: _SimActor,
        move_ids: Sequence[str],
        state: BattleState,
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
        if defender.disguise_intact:
            defender.disguise_intact = False
            chip = min(defender.hp_frac, 0.125)
            defender.hp_frac = max(0.0, defender.hp_frac - chip)
            return chip

        start_hp = defender.hp_frac
        has_sash = (
            (normalize_id(defender.item) == "focussash" or normalize_id(defender.ability) == "sturdy")
            and start_hp >= 0.99
        )
        if has_sash and dmg >= start_hp:
            defender.hp_frac = 0.01
            dealt = start_hp - 0.01
        else:
            dealt = min(start_hp, dmg)
            defender.hp_frac = max(0.0, start_hp - dealt)

        mid = normalize_id(move.name)
        # Recoil
        if mid in _RECOIL_FRAC and normalize_id(attacker.ability) not in ("rockhead", "magicguard"):
            recoil = dealt * (defender.hp_max / max(80.0, attacker.hp_max)) * _RECOIL_FRAC[mid]
            attacker.hp_frac = max(0.0, attacker.hp_frac - recoil)
        # Life Orb chip
        if normalize_id(attacker.item) == "lifeorb" and normalize_id(attacker.ability) not in ("magicguard", "sheerforce"):
            attacker.hp_frac = max(0.0, attacker.hp_frac - 0.10)
        # Drain recovery
        if mid in _DRAIN_FRAC:
            heal = dealt * (defender.hp_max / max(80.0, attacker.hp_max)) * _DRAIN_FRAC[mid]
            attacker.hp_frac = min(1.0, attacker.hp_frac + heal)
        # Stat-drop nukes
        if mid in _SELF_DROP_MOVES:
            for st, dlt in _SELF_DROP_MOVES[mid].items():
                attacker.boosts[st] = max(-6, min(6, attacker.boosts.get(st, 0) + dlt))
        # Speed-boosting attacks (Scale Shot / Flame Charge / Trailblaze)
        if mid in _SPEED_GAIN_ATTACKS:
            attacker.boosts["spe"] = min(6, attacker.boosts.get("spe", 0) + 1)
            if mid == "scaleshot":
                attacker.boosts["def"] = max(-6, attacker.boosts.get("def", 0) - 1)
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
    ) -> list[tuple[str, Any, float]]:
        """Build opponent's plausible responses: top attacks, recovery/setup, and best switch-in."""
        actions: list[tuple[str, Any, float]] = []
        raw_moves = list(opp_belief.likely_moves)
        if not raw_moves:
            for ot in opp_belief.types:
                cat = "Physical" if opp_actor.atk >= opp_actor.spa else "Special"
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

        # Opponent defensive switch-in candidate (from revealed alive bench OR preview species if unrevealed slots exist)
        opp_alive_bench: list[tuple[str, ObservedPokemon]] = []
        for mon in opp_side.team.values():
            if not mon.active and not mon.fainted:
                opp_alive_bench.append((mon.species, mon))
        # If opponent still has unrevealed slots among their 3 brought mons, consider best preview answer
        unrevealed_alive = opp_side.alive_count(state.team_size) - sum(1 for m in opp_side.team.values() if not m.fainted)
        if unrevealed_alive > 0 and opp_side.preview_species:
            seen_ids = {normalize_id(m.species) for m in opp_side.team.values()}
            for sp in opp_side.preview_species:
                if normalize_id(sp) not in seen_ids:
                    opp_alive_bench.append((sp, ObservedPokemon(species=sp, hp_frac=1.0)))

        if opp_alive_bench and req.active_slot is not None:
            # Find opponent's best switch-in against our active Pokemon's moves
            best_sw_actor: Optional[_SimActor] = None
            best_sw_moves: list[str] = []
            best_sw_score = -999.0
            own_mv_ids = [m.move_id for m in req.moves if not m.disabled and m.pp > 0]
            for sp, ob in opp_alive_bench:
                b = self.belief.estimate_observed(ob)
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
        return [(kind, payload, w / tot) for kind, payload, w in actions]

    def _turn2_continuation(
        self,
        my_act: _SimActor,
        my_moves: Sequence[str],
        opp_act: _SimActor,
        opp_moves: Sequence[str],
        state: BattleState,
        own_side: SideState,
        opp_side: SideState,
    ) -> float:
        """Estimate expected Turn-2 exchange value when both Pokemon survive Turn 1."""
        if my_act.hp_frac <= 0.0 or opp_act.hp_frac <= 0.0:
            return 0.0
        my_dmg, my_prio = self._best_attack_between(my_act, opp_act, my_moves, state, opp_side.screens)
        opp_dmg, opp_prio = self._best_attack_between(opp_act, my_act, opp_moves, state, own_side.screens)

        my_spe = my_act.spe * _boost_multiplier(my_act.boosts.get("spe", 0))
        opp_spe = opp_act.spe * _boost_multiplier(opp_act.boosts.get("spe", 0))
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
    ) -> float:
        """Simulate one simultaneous (my_action, opp_action) pair + Turn-2 continuation."""
        opp_kind, opp_payload = opp_action
        is_mega = my_action.startswith("move ") and my_action.endswith(" mega")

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
            my_act = self._make_own_actor(own_active, own_obs, own_side, mega=is_mega)
            my_moves = [m.move_id for m in req.moves if not m.disabled and m.pp > 0]
            my_start_hp = own_active.hp_frac

        # Determine opponent actor & moves
        opp_cur_act = self._make_opp_actor(opp_obs, opp_belief, opp_side)
        opp_cur_moves = [m for m, _ in (opp_belief.likely_moves or [])[:4]]
        if opp_kind == "switch":
            sw_opp_act, sw_opp_moves = opp_payload
            opp_act = _SimActor(**sw_opp_act.__dict__)
            opp_act.boosts = dict(sw_opp_act.boosts)
            opp_haz = self._entry_hazard_frac_types(opp_act.types, opp_act.ability, opp_act.item, opp_side)
            opp_act.hp_frac = max(0.0, opp_act.hp_frac - opp_haz)
            opp_start_hp = sw_opp_act.hp_frac
            opp_moves = list(sw_opp_moves)
            opp_move_info: Optional[MoveInfo] = None
        else:
            opp_act = opp_cur_act
            opp_start_hp = opp_obs.hp_frac
            opp_moves = opp_cur_moves
            opp_move_info = opp_payload

        # Intimidate drop on voluntary switch-in!
        if my_action.startswith("switch ") and normalize_id(my_act.ability) == "intimidate":
            if normalize_id(opp_act.ability) not in ("clearbody", "defiant", "competitive", "contrary", "innerfocus", "oblivious"):
                opp_act.boosts["atk"] = max(-6, opp_act.boosts.get("atk", 0) - 1)
            elif normalize_id(opp_act.ability) == "defiant":
                opp_act.boosts["atk"] = min(6, opp_act.boosts.get("atk", 0) + 2)

        # Case 1: We voluntarily switch
        if my_action.startswith("switch "):
            if opp_move_info is not None and opp_move_info.category != "Status":
                inc = self._actor_damage(opp_act, my_act, opp_move_info, state, own_side.screens)
                self._apply_hit(opp_act, my_act, opp_move_info, inc)
            if my_act.hp_frac <= 0.0:
                return -195.0
            t2 = self._turn2_continuation(my_act, my_moves, opp_act, opp_moves, state, own_side, opp_side)
            hp_loss = (my_act.hp_frac - my_start_hp) * 100.0
            # Small anti-ping-pong damping for repeated switches
            switch_tax = -22.0 - 28.0 * self._consecutive_switches
            return hp_loss + t2 + switch_tax

        # Case 2: We use a move
        assert my_move_info is not None
        mid = normalize_id(my_move_info.name)

        # First Impression fails after Turn 1 on the field!
        if mid == "firstimpression" and self._turns_on_field.get(normalize_id(own_active.species), 0) >= 1:
            return -220.0

        # Sucker Punch fails if opponent uses Status or switches!
        sucker_fails = (mid == "suckerpunch") and (
            opp_kind == "switch" or (opp_move_info is not None and opp_move_info.category == "Status")
        )

        # Check immunity / zero-damage attack early (against active target when opp stays)
        my_raw_dmg = 0.0 if (sucker_fails or my_move_info.category == "Status") else self._actor_damage(
            my_act, opp_act, my_move_info, state, opp_side.screens
        )
        if my_move_info.category != "Status" and my_move_info.base_power > 0 and not sucker_fails and my_raw_dmg <= 0.0 and opp_kind != "switch":
            return -185.0

        # Resolve move order (switches already happened before moves)
        if opp_kind == "switch":
            order_branches = [(True, 1.0)]
        else:
            assert opp_move_info is not None
            my_prio = _effective_priority(my_move_info, my_act.types, my_act.ability, my_act.item, state.terrain)
            opp_prio = _effective_priority(opp_move_info, opp_act.types, opp_act.ability, opp_act.item, state.terrain)
            my_spe = my_act.spe * _boost_multiplier(my_act.boosts.get("spe", 0))
            opp_spe = opp_act.spe * _boost_multiplier(opp_act.boosts.get("spe", 0))
            if state.trick_room:
                my_spe, opp_spe = -my_spe, -opp_spe
            if my_prio != opp_prio:
                order_branches = [(my_prio > opp_prio, 1.0)]
            elif abs(my_spe - opp_spe) <= 5.0:
                order_branches = [(True, 0.5), (False, 0.5)]
            else:
                order_branches = [(my_spe > opp_spe, 1.0)]

        total_val = 0.0
        for we_first, branch_p in order_branches:
            m = _SimActor(**my_act.__dict__)
            m.boosts = dict(my_act.boosts)
            o = _SimActor(**opp_act.__dict__)
            o.boosts = dict(opp_act.boosts)

            extra_bonus = 0.0
            opp_blocked = (my_move_info.tag == "protect" and not self._last_move_was_protect)
            pivoted_out = False

            def do_my_action() -> None:
                nonlocal extra_bonus, pivoted_out
                if m.hp_frac <= 0.0:
                    return
                if my_move_info.category == "Status":
                    extra_bonus += self._apply_my_status_move(
                        my_move_info, m, o, state, own_side, opp_side
                    )
                elif not sucker_fails:
                    dmg = self._actor_damage(m, o, my_move_info, state, opp_side.screens)
                    self._apply_hit(m, o, my_move_info, dmg)
                    if my_move_info.tag == "pivot" and m.hp_frac > 0.0 and o.hp_frac > 0.0:
                        pivoted_out = True
                        extra_bonus += 18.0
                else:
                    extra_bonus -= 25.0

            def do_opp_action() -> None:
                nonlocal extra_bonus
                if o.hp_frac <= 0.0 or opp_move_info is None or opp_blocked:
                    return
                if opp_move_info.category == "Status":
                    if opp_move_info.tag == "recovery":
                        o.hp_frac = min(1.0, o.hp_frac + 0.5)
                    elif opp_move_info.tag == "setup":
                        o_mid = normalize_id(opp_move_info.name)
                        for st, dlt in _SETUP_DELTAS.get(o_mid, {"atk": 1}).items():
                            o.boosts[st] = max(-6, min(6, o.boosts.get(st, 0) + dlt))
                        extra_bonus -= 22.0
                else:
                    o_dmg = self._actor_damage(o, m, opp_move_info, state, own_side.screens)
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
                    potential_dmg = self._actor_damage(m, o, my_move_info, state, opp_side.screens)
                    extra_bonus += survive_p * (min(o.hp_frac, potential_dmg) * 85.0 + (95.0 if potential_dmg >= o.hp_frac else 0.0))

            # Passive end-of-turn recovery / chip (Leftovers / Grassy Terrain / Burn / Poison)
            if m.hp_frac > 0.0:
                if normalize_id(m.item) == "leftovers":
                    m.hp_frac = min(1.0, m.hp_frac + 0.0625)
                if state.terrain and "grassy" in state.terrain.lower() and _is_grounded(m.types, m.ability, m.item):
                    m.hp_frac = min(1.0, m.hp_frac + 0.0625)
                if m.status in ("brn", "psn", "tox") and normalize_id(m.ability) != "magicguard":
                    m.hp_frac = max(0.0, m.hp_frac - 0.08)
            if o.hp_frac > 0.0:
                if normalize_id(o.item) == "leftovers":
                    o.hp_frac = min(1.0, o.hp_frac + 0.0625)
                if o.status in ("brn", "psn", "tox") and normalize_id(o.ability) != "magicguard":
                    o.hp_frac = max(0.0, o.hp_frac - 0.08)

            hp_swing = ((m.hp_frac - my_start_hp) - (o.hp_frac - opp_start_hp)) * 100.0
            ko_swing = 0.0
            if o.hp_frac <= 0.0:
                ko_swing += 140.0
                # Clean KO tie-breaker: prefer 100% accurate, non-locking, non-recoil, high-margin KO moves
                ko_swing += my_move_info.accuracy * 8.0 + min(0.5, max(0.0, my_raw_dmg - opp_start_hp)) * 12.0
                if mid in ("outrage", "thrash", "petaldance"):
                    ko_swing -= 9.0
                if mid in _SELF_DROP_MOVES:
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
                    t2 = self._best_bench_continuation(req, o, opp_moves, state, own_side, opp_side)
                else:
                    t2 = self._turn2_continuation(m, my_moves, o, opp_moves, state, own_side, opp_side)
            elif m.hp_frac <= 0.0 and o.hp_frac > 0.0:
                # Sacking a doomed active grants a FREE safe switch-in for our best remaining bench mon!
                # Crediting part of that prevents hard-switching a win-con into a fatal hit.
                t2 = 0.45 * self._best_bench_continuation(req, o, opp_moves, state, own_side, opp_side)

            # Setup sweep value against opponent's remaining alive team (only if we survived with healthy HP!)
            if my_move_info.tag == "setup" and m.hp_frac >= 0.30 and normalize_id(o.ability) != "unaware":
                opp_alive = opp_side.alive_count(state.team_size)
                # Boosting against an opponent we still lose Turn-2 to is bad; boosting when we dominate Turn-2 is huge!
                if t2 > 15.0:
                    extra_bonus += 22.0 + 10.0 * max(0, opp_alive - 1)
                elif m.hp_frac < 0.35:
                    extra_bonus -= 25.0

            total_val += branch_p * (hp_swing + ko_swing + t2 + extra_bonus)

        if is_mega:
            total_val += 18.0
        return total_val

    def _apply_my_status_move(
        self,
        info: MoveInfo,
        m: _SimActor,
        o: _SimActor,
        state: BattleState,
        own_side: SideState,
        opp_side: SideState,
    ) -> float:
        mid = normalize_id(info.name)
        if info.tag == "protect":
            if self._last_move_was_protect:
                return -160.0
            has_passive = (normalize_id(m.item) == "leftovers" and m.hp_frac < 0.85) or (o.status in ("brn", "psn", "tox"))
            return 10.0 if has_passive else -32.0

        if info.tag == "recovery":
            if mid == "rest":
                if m.hp_frac < 0.38:
                    m.hp_frac = 1.0
                    m.status = "slp"
                    return 28.0
                return -65.0
            if m.hp_frac < 0.65:
                healed = min(1.0, m.hp_frac + 0.5) - m.hp_frac
                m.hp_frac = min(1.0, m.hp_frac + 0.5)
                return healed * 75.0
            return -45.0

        if info.tag == "setup":
            # Never boost in front of Unaware unless it's pure Speed boost
            deltas = _SETUP_DELTAS.get(mid, {"atk": 1})
            if normalize_id(o.ability) == "unaware" and "spe" not in deltas:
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
                m.boosts[st] = max(-6, min(6, m.boosts.get(st, 0) + dlt))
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
            if normalize_id(o.ability) == "goodasgold":
                return -95.0
            if mid == "thunderwave":
                if "Ground" in o.types or "Electric" in o.types:
                    return -95.0
                o.status = "par"
                o.spe *= 0.5
                return 42.0 if o.spe * 2.0 > m.spe else 22.0
            if mid == "willowisp":
                if "Fire" in o.types:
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
        state: BattleState,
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
        if normalize_id(my_act.ability) == "intimidate":
            if normalize_id(opp_act.ability) not in ("clearbody", "defiant", "competitive", "contrary"):
                opp_act.boosts["atk"] = max(-6, opp_act.boosts.get("atk", 0) - 1)
        opp_moves = [m for m, _ in (opp_belief.likely_moves or [])[:4]]
        t2 = self._turn2_continuation(my_act, cand.moves, opp_act, opp_moves, state, own_side, opp_side)
        # Prefer bringing in a revenge killer that immediately KOs or walls the opponent
        my_dmg, my_prio = self._best_attack_between(my_act, opp_act, cand.moves, state, opp_side.screens)
        ko_ready = 38.0 if (my_dmg >= opp_act.hp_frac and (my_act.spe >= opp_act.spe or my_prio > 0)) else 0.0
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

        opp_belief = self.belief.estimate_observed(opp_obs)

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
        opp_actions = self._opp_plausible_actions(
            opp_actor, opp_belief, own_actor, state, own_side, opp_side, req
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
