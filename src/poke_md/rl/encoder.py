"""Fixed-size observation and action-space encoder for Regulation M-D Singles RL."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Optional, Sequence

from poke_md.agents.belief import OpponentBeliefTracker, lookup_move_info
from poke_md.mechanics.champions_dex import get_champions_dex
from poke_md.mechanics.type_chart import TYPES, type_effectiveness
from poke_md.showdown.protocol import (
    BattleState,
    ObservedPokemon,
    OwnPokemonSlot,
    RequestState,
    extract_legal_actions,
    normalize_id,
)

if TYPE_CHECKING:
    from poke_md.mechanics.team import PokemonSet

# ---------------------------------------------------------------------------
# Action Spaces
# ---------------------------------------------------------------------------
# Battle actions (14 discrete actions):
#   0..3  -> "move 1" .. "move 4"
#   4..7  -> "move 1 mega" .. "move 4 mega"
#   8..13 -> "switch 1" .. "switch 6"
NUM_BATTLE_ACTIONS = 14

# Team Preview 6->3 actions (60 strategically distinct choices):
#   6 choices for lead x C(5, 2)=10 choices for unordered back-2 slots.
ALL_PREVIEW_ORDERS: list[str] = []
for _lead in range(1, 7):
    _others = [s for s in range(1, 7) if s != _lead]
    for _b1, _b2 in itertools.combinations(_others, 2):
        ALL_PREVIEW_ORDERS.append(f"{_lead}{_b1}{_b2}")

NUM_PREVIEW_ACTIONS = len(ALL_PREVIEW_ORDERS)  # 60
_PREVIEW_TO_IDX: dict[str, int] = {order: i for i, order in enumerate(ALL_PREVIEW_ORDERS)}

_TYPE_TO_IDX: dict[str, int] = {t.lower(): i for i, t in enumerate(TYPES)}
_NUM_TYPES = len(TYPES)  # 18

_STATUS_MAP: dict[str, int] = {
    "brn": 0,
    "par": 1,
    "psn": 2,
    "tox": 3,
    "slp": 4,
    "frz": 5,
}
_NUM_STATUS = len(_STATUS_MAP)  # 6


def action_to_index(action: str) -> int:
    """Convert a Showdown choice string into a discrete action index in [0, 13], or -1."""
    parts = action.strip().lower().split()
    if len(parts) < 2:
        return -1
    kind = parts[0]
    try:
        slot = int(parts[1])
    except ValueError:
        return -1

    if kind == "move" and 1 <= slot <= 4:
        is_mega = len(parts) >= 3 and parts[2] == "mega"
        return (4 + slot - 1) if is_mega else (slot - 1)
    if kind == "switch" and 1 <= slot <= 6:
        return 8 + (slot - 1)
    return -1


def index_to_action(idx: int) -> str:
    """Convert a discrete battle action index [0..13] back to a Showdown choice string."""
    if 0 <= idx <= 3:
        return f"move {idx + 1}"
    if 4 <= idx <= 7:
        return f"move {idx - 3} mega"
    if 8 <= idx <= 13:
        return f"switch {idx - 7}"
    raise ValueError(f"Action index out of range [0..13]: {idx}")


def preview_to_index(preview_cmd: str) -> int:
    """Convert `'team 253'` or `'253'` into canonical 6->3 preview index in [0, 59], or -1."""
    raw = preview_cmd.strip().lower()
    if raw.startswith("team"):
        raw = raw[4:].strip()
    digits = [ch for ch in raw if ch in "123456"]
    if len(digits) < 3:
        return -1
    lead = digits[0]
    back = sorted(digits[1:3])
    if lead in back or back[0] == back[1]:
        return -1
    canonical = f"{lead}{back[0]}{back[1]}"
    return _PREVIEW_TO_IDX.get(canonical, -1)


def index_to_preview(idx: int) -> str:
    """Convert a preview index [0..59] into `'team <lead><b1><b2>'`."""
    if not (0 <= idx < NUM_PREVIEW_ACTIONS):
        raise ValueError(f"Preview index out of range [0..{NUM_PREVIEW_ACTIONS - 1}]: {idx}")
    return f"team {ALL_PREVIEW_ORDERS[idx]}"


# ---------------------------------------------------------------------------
# Feature dimensions
# ---------------------------------------------------------------------------
# Per-Pokemon preview slot: 18 types + 6 summary features (has_mega, has_hazard, has_pivot, has_setup, has_sash, avg_bp) = 24
_PREVIEW_SLOT_DIM = _NUM_TYPES + 6  # 24
# 6 own slots (144) + 6 opp slots (144) + 6x6 pairwise matchup matrix (36) = 324
PREVIEW_OBS_DIM = 6 * _PREVIEW_SLOT_DIM + 6 * _PREVIEW_SLOT_DIM + 36  # 324

# Battle state encoding:
# - Global/field: turn_norm, weather(5), terrain(5), trick_room, own_mega_used, opp_mega_used,
#   own_hazards(4), opp_hazards(4), own_screens(4), opp_screens(4), force_switch, trapped, can_mega = 33
# - Own active: 18 types + hp_frac + status(6) + boosts(5) + stats(5) = 35
# - Opp active: 18 types + hp_frac + status(6) + boosts(5) + is_mega + revealed_move_count = 32
# - Active 4 move slots: each [available, bp_norm, acc, priority_norm, is_phys, is_spec, is_status, stab, eff_log, pp_frac] = 10 -> 40
# - Own party (3 brought slots padded to 3): each [present, active, fainted, hp_frac, status_any, best_eff_vs_opp, worst_inc_eff, is_mega_item] = 8 -> 24
# - Opp team summary (3 slots): each [seen, active, fainted, hp_frac, status_any, is_mega] = 6 -> 18
BATTLE_OBS_DIM = 33 + 35 + 32 + 40 + 24 + 18  # 182


def _is_mega_stone(item: str) -> bool:
    dex = get_champions_dex()
    if dex.loaded:
        return dex.is_mega_stone(item)
    low = item.strip().lower()
    if not low or low == "eviolite":
        return False
    return low.endswith("ite") or low.endswith("ite x") or low.endswith("ite y") or low.endswith("ite z")


def _type_vec(types: Sequence[str]) -> list[float]:
    vec = [0.0] * _NUM_TYPES
    for t in types:
        idx = _TYPE_TO_IDX.get(t.lower())
        if idx is not None:
            vec[idx] = 1.0
    return vec


def _status_vec(status: Optional[str]) -> list[float]:
    vec = [0.0] * _NUM_STATUS
    if status:
        idx = _STATUS_MAP.get(status.lower())
        if idx is not None:
            vec[idx] = 1.0
    return vec


class StateEncoder:
    """Encodes Showdown battle states and team previews into dense float vectors."""

    def __init__(self, meta_sets: Optional[Sequence[PokemonSet]] = None) -> None:
        self.belief = OpponentBeliefTracker(meta_sets=meta_sets)

    def encode_legal_mask(self, req: RequestState) -> list[bool]:
        """Return a length-14 boolean mask indicating legal discrete battle actions."""
        mask = [False] * NUM_BATTLE_ACTIONS
        for act in extract_legal_actions(req):
            idx = action_to_index(act)
            if 0 <= idx < NUM_BATTLE_ACTIONS:
                mask[idx] = True
        return mask

    # ------------------------------------------------------------------
    # Team Preview (6 -> 3) Encoding
    # ------------------------------------------------------------------
    def _encode_own_preview_slot(self, mon: Optional[OwnPokemonSlot]) -> list[float]:
        if mon is None:
            return [0.0] * _PREVIEW_SLOT_DIM
        types = self.belief.get_types(mon.species)
        tvec = _type_vec(types)
        move_ids = {normalize_id(m) for m in mon.moves}
        has_mega = 1.0 if _is_mega_stone(mon.item) else 0.0
        has_hazard = 1.0 if any(m in move_ids for m in ("stealthrock", "spikes", "toxicspikes", "stickyweb")) else 0.0
        has_pivot = 1.0 if any(m in move_ids for m in ("uturn", "voltswitch", "flipturn", "partingshot")) else 0.0
        has_setup = 1.0 if any(lookup_move_info(m).tag == "setup" for m in mon.moves) else 0.0
        has_sash = 1.0 if normalize_id(mon.item) == "focussash" else 0.0
        bps = [lookup_move_info(m).base_power for m in mon.moves if lookup_move_info(m).base_power > 0]
        avg_bp = (sum(bps) / len(bps) / 150.0) if bps else 0.0
        return tvec + [has_mega, has_hazard, has_pivot, has_setup, has_sash, avg_bp]

    def _encode_opp_preview_slot(self, species: Optional[str]) -> list[float]:
        if not species:
            return [0.0] * _PREVIEW_SLOT_DIM
        ob = self.belief.estimate_from_species(species)
        tvec = _type_vec(ob.types)
        moves = [m for m, _ in ob.likely_moves]
        move_ids = {normalize_id(m) for m in moves}
        has_mega = 1.0 if ob.is_mega_candidate else 0.0
        has_hazard = 1.0 if any(m in move_ids for m in ("stealthrock", "spikes", "toxicspikes", "stickyweb")) else 0.0
        has_pivot = 1.0 if any(m in move_ids for m in ("uturn", "voltswitch", "flipturn", "partingshot")) else 0.0
        has_setup = 1.0 if any(lookup_move_info(m).tag == "setup" for m in moves) else 0.0
        has_sash = 1.0 if ob.likely_item and normalize_id(ob.likely_item) == "focussash" else 0.0
        bps = [lookup_move_info(m).base_power for m in moves if lookup_move_info(m).base_power > 0]
        avg_bp = (sum(bps) / len(bps) / 150.0) if bps else 0.5
        return tvec + [has_mega, has_hazard, has_pivot, has_setup, has_sash, avg_bp]

    def _pairwise_matchup(self, own: Optional[OwnPokemonSlot], opp_species: Optional[str]) -> float:
        if own is None or not opp_species:
            return 0.0
        own_types = self.belief.get_types(own.species)
        ob = self.belief.estimate_from_species(opp_species)
        best_off = 0.0
        for mv_id in own.moves:
            info = lookup_move_info(mv_id)
            if info.base_power <= 0:
                continue
            eff = type_effectiveness(info.move_type, ob.types, defender_ability=ob.likely_ability)
            stab = 1.5 if info.move_type in own_types else 1.0
            best_off = max(best_off, info.base_power * stab * eff)
        worst_inc = 0.0
        for ot in ob.types:
            eff = type_effectiveness(ot, own_types, defender_ability=own.ability)
            worst_inc = max(worst_inc, 90.0 * 1.5 * eff)
        return max(-2.0, min(2.0, (best_off - 0.85 * worst_inc) / 200.0))

    def encode_team_preview(
        self,
        state: BattleState,
        req: RequestState,
        side_id: str,
    ) -> list[float]:
        """Encode 6v6 Team Preview state into a fixed-length vector of size PREVIEW_OBS_DIM."""
        opp_side = state.get_opponent_side(side_id)
        own_slots: list[Optional[OwnPokemonSlot]] = [
            req.party[i] if i < len(req.party) else None for i in range(6)
        ]
        opp_slots: list[Optional[str]] = [
            opp_side.preview_species[i] if i < len(opp_side.preview_species) else None
            for i in range(6)
        ]

        feats: list[float] = []
        for mon in own_slots:
            feats.extend(self._encode_own_preview_slot(mon))
        for sp in opp_slots:
            feats.extend(self._encode_opp_preview_slot(sp))
        for mon in own_slots:
            for sp in opp_slots:
                feats.append(self._pairwise_matchup(mon, sp))

        assert len(feats) == PREVIEW_OBS_DIM, f"Expected {PREVIEW_OBS_DIM}, got {len(feats)}"
        return feats

    # ------------------------------------------------------------------
    # In-Battle State Encoding
    # ------------------------------------------------------------------
    def encode_battle_state(
        self,
        state: BattleState,
        req: RequestState,
        side_id: str,
    ) -> list[float]:
        """Encode current in-battle state into a fixed-length vector of size BATTLE_OBS_DIM."""
        own_side = state.get_side(side_id)
        opp_side = state.get_opponent_side(side_id)
        own_active = req.active_slot
        own_obs = own_side.active_pokemon
        opp_obs = opp_side.active_pokemon

        feats: list[float] = []

        # 1. Global & field (33)
        feats.append(min(1.0, state.turn / 50.0))
        weather_key = (state.weather or "").lower()
        for w in ("sunnyday", "raindance", "sandstorm", "snow", "hail"):
            feats.append(1.0 if w in weather_key else 0.0)
        terrain_key = (state.terrain or "").lower()
        for t in ("electric", "grassy", "misty", "psychic"):
            feats.append(1.0 if t in terrain_key else 0.0)
        feats.append(1.0 if terrain_key else 0.0)
        feats.append(1.0 if state.trick_room else 0.0)
        feats.append(1.0 if own_side.mega_used else 0.0)
        feats.append(1.0 if opp_side.mega_used else 0.0)
        for hkey, denom in (("stealth_rock", 1.0), ("spikes", 3.0), ("toxic_spikes", 2.0), ("sticky_web", 1.0)):
            feats.append(own_side.hazards.get(hkey, 0) / denom)
        for hkey, denom in (("stealth_rock", 1.0), ("spikes", 3.0), ("toxic_spikes", 2.0), ("sticky_web", 1.0)):
            feats.append(opp_side.hazards.get(hkey, 0) / denom)
        for skey in ("reflect", "light_screen", "aurora_veil", "tailwind"):
            feats.append(float(own_side.screens.get(skey, 0)))
        for skey in ("reflect", "light_screen", "aurora_veil", "tailwind"):
            feats.append(float(opp_side.screens.get(skey, 0)))
        feats.append(1.0 if req.force_switch else 0.0)
        feats.append(1.0 if req.trapped else 0.0)
        feats.append(1.0 if req.can_mega_evo else 0.0)

        # 2. Own active (35)
        if own_active is not None:
            own_types = self.belief.get_types(own_active.species)
            feats.extend(_type_vec(own_types))
            feats.append(own_active.hp_frac)
            feats.extend(_status_vec(own_active.status))
            boosts = own_obs.boosts if own_obs else {}
            for bk in ("atk", "def", "spa", "spd", "spe"):
                feats.append(boosts.get(bk, 0) / 6.0)
            for sk in ("atk", "def", "spa", "spd", "spe"):
                feats.append(min(2.0, own_active.stats.get(sk, 100) / 200.0))
        else:
            own_types = ["Normal"]
            feats.extend([0.0] * 35)

        # 3. Opponent active (32)
        opp_belief = self.belief.estimate_observed(opp_obs) if opp_obs is not None else None
        opp_types = opp_belief.types if opp_belief is not None else ["Normal"]
        if opp_obs is not None:
            feats.extend(_type_vec(opp_types))
            feats.append(opp_obs.hp_frac)
            feats.extend(_status_vec(opp_obs.status))
            for bk in ("atk", "def", "spa", "spd", "spe"):
                feats.append(opp_obs.boosts.get(bk, 0) / 6.0)
            feats.append(1.0 if opp_obs.is_mega else 0.0)
            feats.append(min(1.0, len(opp_obs.revealed_moves) / 4.0))
        else:
            feats.extend([0.0] * 32)

        # 4. Active 4 move slots (4 * 10 = 40)
        for m_idx in range(4):
            if m_idx < len(req.moves):
                mv = req.moves[m_idx]
                info = lookup_move_info(mv.move_id)
                avail = 1.0 if (not mv.disabled and mv.pp > 0) else 0.0
                eff = (
                    type_effectiveness(
                        info.move_type,
                        opp_types,
                        defender_ability=opp_belief.likely_ability if opp_belief else None,
                    )
                    if info.category != "Status"
                    else 1.0
                )
                eff_scaled = min(2.0, eff / 2.0)
                stab = 1.0 if info.move_type in own_types else 0.0
                pp_frac = (mv.pp / mv.max_pp) if mv.max_pp > 0 else 0.0
                feats.extend(
                    [
                        avail,
                        min(2.0, info.base_power / 120.0),
                        info.accuracy,
                        max(-1.0, min(1.0, info.priority / 4.0)),
                        1.0 if info.category == "Physical" else 0.0,
                        1.0 if info.category == "Special" else 0.0,
                        1.0 if info.category == "Status" else 0.0,
                        stab,
                        eff_scaled,
                        pp_frac,
                    ]
                )
            else:
                feats.extend([0.0] * 10)

        # 5. Own brought party (up to 3 slots * 8 = 24)
        for s_idx in range(3):
            if s_idx < len(req.party):
                mon = req.party[s_idx]
                m_types = self.belief.get_types(mon.species)
                best_eff = 0.0
                for mv_id in mon.moves:
                    info = lookup_move_info(mv_id)
                    if info.base_power > 0:
                        best_eff = max(
                            best_eff,
                            type_effectiveness(
                                info.move_type,
                                opp_types,
                                defender_ability=opp_belief.likely_ability if opp_belief else None,
                            ),
                        )
                worst_inc = max(
                    (type_effectiveness(ot, m_types, defender_ability=mon.ability) for ot in opp_types),
                    default=1.0,
                )
                feats.extend(
                    [
                        1.0,
                        1.0 if mon.active else 0.0,
                        1.0 if mon.fainted else 0.0,
                        mon.hp_frac,
                        1.0 if (mon.status and mon.status != "fnt") else 0.0,
                        min(2.0, best_eff / 2.0),
                        min(2.0, worst_inc / 2.0),
                        1.0 if _is_mega_stone(mon.item) else 0.0,
                    ]
                )
            else:
                feats.extend([0.0] * 8)

        # 6. Opponent observed team (up to 3 slots * 6 = 18)
        opp_list: list[ObservedPokemon] = list(opp_side.team.values())
        for o_idx in range(3):
            if o_idx < len(opp_list):
                om = opp_list[o_idx]
                feats.extend(
                    [
                        1.0,
                        1.0 if om.active else 0.0,
                        1.0 if om.fainted else 0.0,
                        om.hp_frac,
                        1.0 if (om.status and om.status != "fnt") else 0.0,
                        1.0 if om.is_mega else 0.0,
                    ]
                )
            else:
                feats.extend([0.0] * 6)

        assert len(feats) == BATTLE_OBS_DIM, f"Expected {BATTLE_OBS_DIM}, got {len(feats)}"
        return feats
