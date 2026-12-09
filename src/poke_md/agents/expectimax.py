"""1-ply Simultaneous Expectimax Lookahead Agent for Pokemon Champions Reg M-D Singles."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Optional, Sequence

from poke_md.agents.base import BattleAgent
from poke_md.agents.belief import MoveInfo, OpponentBeliefTracker, SpeciesBelief, lookup_move_info
from poke_md.agents.heuristic_agent import HeuristicAgent, _boost_multiplier
from poke_md.mechanics.type_chart import type_effectiveness
from poke_md.showdown.protocol import (
    BattleState,
    MoveOption,
    ObservedPokemon,
    OwnPokemonSlot,
    RequestState,
    extract_legal_actions,
    normalize_id,
)

if TYPE_CHECKING:
    from poke_md.mechanics.team import PokemonSet


def _estimate_lv50_damage_frac(
    move: MoveInfo,
    atk_stat: float,
    def_stat: float,
    attacker_types: Sequence[str],
    defender_types: Sequence[str],
    defender_ability: Optional[str],
    defender_hp_max: float = 175.0,
    attacker_burned: bool = False,
    item_mult: float = 1.0,
    mega_offense_boost: float = 1.0,
    defender_item: Optional[str] = None,
    attacker_ability: Optional[str] = None,
) -> float:
    """Fast Lv50 Gen 9 damage fraction approximation (0.0 .. 1.5)."""
    if move.category == "Status" or move.base_power <= 0:
        return 0.0
    if move.move_type == "Ground" and defender_item and normalize_id(defender_item) == "airballoon":
        return 0.0
    eff = type_effectiveness(move.move_type, defender_types, defender_ability=defender_ability)
    if eff <= 0.0:
        return 0.0
    stab = 1.5 if move.move_type in attacker_types else 1.0
    abil_mult = 1.0
    if attacker_ability:
        aid = normalize_id(attacker_ability)
        if aid in ("hugepower", "purepower") and move.category == "Physical":
            abil_mult = 2.0
        elif aid == "dragonsmaw" and move.move_type == "Dragon":
            abil_mult = 1.5
        elif aid == "transistor" and move.move_type == "Electric":
            abil_mult = 1.3
        elif aid in ("toughclaws", "sheerforce", "adaptability"):
            abil_mult = 1.3
    eff_atk = atk_stat * mega_offense_boost * abil_mult
    if move.category == "Physical" and attacker_burned:
        eff_atk *= 0.5
    # Standard Lv50 formula: (((22 * BP * A / D) / 50) + 2) * STAB * eff * 0.925 (mean roll)
    raw = (((22.0 * move.base_power * (eff_atk / max(45.0, def_stat))) / 50.0) + 2.0)
    dmg = raw * stab * eff * 0.925 * item_mult
    return max(0.0, min(1.5, dmg / max(80.0, defender_hp_max)))


def _estimate_opp_stats(opp_belief: SpeciesBelief, opp_obs: ObservedPokemon) -> dict[str, float]:
    bs = opp_belief.base_stats
    mega_mult = 1.16 if opp_obs.is_mega else 1.0
    item_id = normalize_id(opp_belief.likely_item or "")
    hp = (bs.get("hp", 85) + 75.0 + 12.0)
    atk = (bs.get("atk", 95) + 20.0 + 16.0) * mega_mult * (1.5 if item_id == "choiceband" else 1.0)
    df = (bs.get("def", 90) + 20.0 + 12.0) * mega_mult
    spa = (bs.get("spa", 95) + 20.0 + 16.0) * mega_mult * (1.5 if item_id == "choicespecs" else 1.0)
    spd = (bs.get("spd", 90) + 20.0 + 12.0) * mega_mult * (1.5 if item_id == "assaultvest" else 1.0)
    spe = (bs.get("spe", 90) + 20.0 + 16.0) * mega_mult * (1.5 if item_id == "choicescarf" else 1.0)
    if opp_obs.status == "par":
        spe *= 0.5
    return {"hp": hp, "atk": atk, "def": df, "spa": spa, "spd": spd, "spe": spe}


def _own_item_damage_mult(item: str, category: str) -> float:
    iid = normalize_id(item)
    if iid == "choiceband" and category == "Physical":
        return 1.5
    if iid == "choicespecs" and category == "Special":
        return 1.5
    if iid == "lifeorb":
        return 1.3
    return 1.0


def _own_speed(mon: OwnPokemonSlot, obs: Optional[ObservedPokemon], mega: bool = False) -> float:
    spe = float(mon.stats.get("spe", 110))
    if obs is not None:
        spe *= _boost_multiplier(obs.boosts.get("spe", 0))
        if obs.status == "par":
            spe *= 0.5
    if normalize_id(mon.item) == "choicescarf":
        spe *= 1.5
    if mega:
        spe *= 1.12
    return spe


class ExpectimaxAgent(BattleAgent):
    """1-ply simultaneous-game Expectimax agent combining Lv50 damage calc, speed/priority KO order, and switches."""

    def __init__(
        self,
        meta_sets: Optional[Sequence[PokemonSet]] = None,
        seed: Optional[int] = None,
        name: str = "ExpectimaxAgent",
    ) -> None:
        super().__init__(name=name)
        self.belief = OpponentBeliefTracker(meta_sets=meta_sets)
        self._preview_helper = HeuristicAgent(meta_sets=meta_sets, seed=seed)
        self._rng = random.Random(seed)
        self._consecutive_switches = 0
        self._last_move_was_protect = False

    def reset(self, side_id: str) -> None:
        super().reset(side_id)
        self._preview_helper.reset(side_id)
        self._consecutive_switches = 0
        self._last_move_was_protect = False

    def choose_team_preview(self, state: BattleState, req: RequestState) -> str:
        return self._preview_helper.choose_team_preview(state, req)

    def _opp_candidate_moves(
        self,
        opp_belief: SpeciesBelief,
        opp_obs: ObservedPokemon,
        opp_stats: dict[str, float],
        target_mon: OwnPokemonSlot,
        target_types: Sequence[str],
    ) -> list[tuple[MoveInfo, float, float]]:
        """Return opponent's top plausible attacking moves as `(MoveInfo, dmg_frac, prob_weight)`."""
        raw_names: list[tuple[str, float]] = list(opp_belief.likely_moves)
        if not raw_names:
            # Synthesize generic STAB threats when species is unknown
            synth: list[tuple[MoveInfo, float, float]] = []
            for ot in opp_belief.types:
                cat = "Physical" if opp_stats["atk"] >= opp_stats["spa"] else "Special"
                mi = MoveInfo(name=f"{ot} STAB", move_type=ot, category=cat, base_power=90)
                atk = opp_stats["atk"] * _boost_multiplier(opp_obs.boosts.get("atk", 0)) if cat == "Physical" else opp_stats["spa"] * _boost_multiplier(opp_obs.boosts.get("spa", 0))
                df = float(target_mon.stats.get("def", 100) if cat == "Physical" else target_mon.stats.get("spd", 100))
                if normalize_id(target_mon.item) == "assaultvest" and cat == "Special":
                    df *= 1.5
                dmg = _estimate_lv50_damage_frac(
                    mi, atk, df, opp_belief.types, target_types, target_mon.ability,
                    defender_hp_max=float(target_mon.hp_max or 175),
                    attacker_burned=(opp_obs.status == "brn"),
                    defender_item=target_mon.item,
                    attacker_ability=opp_belief.likely_ability,
                )
                synth.append((mi, dmg, 1.0))
            return synth

        scored: list[tuple[MoveInfo, float, float]] = []
        for mv_name, prior_p in raw_names:
            mi = lookup_move_info(mv_name)
            if mi.category == "Status" or mi.base_power <= 0:
                continue
            atk = (
                opp_stats["atk"] * _boost_multiplier(opp_obs.boosts.get("atk", 0))
                if mi.category == "Physical"
                else opp_stats["spa"] * _boost_multiplier(opp_obs.boosts.get("spa", 0))
            )
            df = float(target_mon.stats.get("def", 100) if mi.category == "Physical" else target_mon.stats.get("spd", 100))
            if normalize_id(target_mon.item) == "assaultvest" and mi.category == "Special":
                df *= 1.5
            dmg = _estimate_lv50_damage_frac(
                mi, atk, df, opp_belief.types, target_types, target_mon.ability,
                defender_hp_max=float(target_mon.hp_max or 175),
                attacker_burned=(opp_obs.status == "brn"),
                defender_item=target_mon.item,
                attacker_ability=opp_belief.likely_ability,
            )
            scored.append((mi, dmg, max(0.25, prior_p)))

        if not scored:
            return [(MoveInfo("Neutral", "Normal", "Physical", 75), 0.25, 1.0)]

        # Weight opponent toward their strongest punishing moves (adversarial minimax bias)
        scored.sort(key=lambda x: x[1] * x[2], reverse=True)
        top = scored[:3]
        # Give highest weight to the opponent's best move (0.65) and runner-ups (0.25, 0.10)
        fixed_weights = [0.65, 0.25, 0.10]
        total_w = sum(fixed_weights[: len(top)])
        return [(mi, dmg, fixed_weights[i] / total_w) for i, (mi, dmg, _) in enumerate(top)]

    def _entry_hazard_frac(self, mon: OwnPokemonSlot, own_side) -> float:
        if normalize_id(mon.item) == "heavydutyboots":
            return 0.0
        types = self.belief.get_types(mon.species)
        frac = 0.0
        if own_side.hazards.get("stealth_rock", 0) > 0:
            frac += 0.125 * type_effectiveness("Rock", types)
        spikes = own_side.hazards.get("spikes", 0)
        if spikes > 0 and "Flying" not in types and normalize_id(mon.ability) != "levitate":
            frac += (0.125, 0.167, 0.25)[min(3, spikes) - 1]
        return frac

    def _evaluate_move_1ply(
        self,
        own: OwnPokemonSlot,
        own_obs: Optional[ObservedPokemon],
        mv: MoveOption,
        is_mega: bool,
        opp_obs: ObservedPokemon,
        opp_belief: SpeciesBelief,
        opp_stats: dict[str, float],
        state: BattleState,
    ) -> float:
        info = lookup_move_info(mv.move_id)
        own_types = self.belief.get_types(own.species)
        own_side = state.get_side(self.side_id)
        opp_side = state.get_opponent_side(self.side_id)

        opp_moves = self._opp_candidate_moves(opp_belief, opp_obs, opp_stats, own, own_types)
        own_spe = _own_speed(own, own_obs, mega=is_mega)
        opp_spe = opp_stats["spe"] * _boost_multiplier(opp_obs.boosts.get("spe", 0))
        if state.trick_room:
            own_spe, opp_spe = -own_spe, -opp_spe

        mega_off = 1.18 if is_mega else 1.0
        mega_def = 1.12 if is_mega else 1.0

        # Estimate our direct damage if attacking
        if info.category != "Status" and info.base_power > 0:
            atk = float(own.stats.get("atk", 120) if info.category == "Physical" else own.stats.get("spa", 120))
            if own_obs is not None:
                atk *= _boost_multiplier(own_obs.boosts.get("atk" if info.category == "Physical" else "spa", 0))
            opp_df = (
                opp_stats["def"] * _boost_multiplier(opp_obs.boosts.get("def", 0))
                if info.category == "Physical"
                else opp_stats["spd"] * _boost_multiplier(opp_obs.boosts.get("spd", 0))
            )
            my_dmg = _estimate_lv50_damage_frac(
                info, atk, opp_df, own_types, opp_belief.types, opp_belief.likely_ability,
                defender_hp_max=opp_stats["hp"],
                attacker_burned=(own_obs.status == "brn" if own_obs else False),
                item_mult=_own_item_damage_mult(own.item, info.category),
                mega_offense_boost=mega_off,
                defender_item=opp_obs.revealed_item or opp_belief.likely_item,
                attacker_ability=own.ability,
            ) * info.accuracy
            if my_dmg <= 0.0:
                return -180.0
        else:
            my_dmg = 0.0

        # Expected 1-ply value across opponent's top responses (with 50/50 speed-tie expectation)
        expected_val = 0.0
        for opp_mi, raw_opp_dmg, prob in opp_moves:
            opp_dmg = (raw_opp_dmg / mega_def) * opp_mi.accuracy
            if info.priority != opp_mi.priority:
                first_probs = [(True, 1.0)] if info.priority > opp_mi.priority else [(False, 1.0)]
            elif abs(own_spe - opp_spe) <= 6.0:
                first_probs = [(True, 0.5), (False, 0.5)]
            elif own_spe > opp_spe:
                first_probs = [(True, 1.0)]
            else:
                first_probs = [(False, 1.0)]

            branch_val = 0.0
            for we_go_first, fp in first_probs:
                my_hp = own.hp_frac
                opp_hp = opp_obs.hp_frac
                own_has_sash = normalize_id(own.item) == "focussash" and my_hp >= 0.99
                opp_has_sash = normalize_id(opp_belief.likely_item or "") == "focussash" and opp_hp >= 0.99

                status_bonus = 0.0
                if info.category == "Status":
                    status_bonus = self._status_1ply_value(info, own, own_obs, opp_obs, opp_belief, state, own_side, opp_side, opp_dmg)
                    if info.tag == "protect":
                        opp_dmg_eff = 0.0
                    else:
                        opp_dmg_eff = opp_dmg
                    if info.tag == "recovery":
                        heal = 1.0 if normalize_id(info.name) == "rest" else 0.5
                        if we_go_first:
                            my_hp = min(1.0, my_hp + heal)
                            my_hp = max(0.0, my_hp - opp_dmg_eff)
                        else:
                            my_hp = max(0.0, my_hp - opp_dmg_eff)
                            if my_hp > 0.0:
                                my_hp = min(1.0, my_hp + heal)
                    else:
                        my_hp = max(0.0, my_hp - opp_dmg_eff)
                        if my_hp <= 0.0 and own_has_sash:
                            my_hp = 0.01
                else:
                    if we_go_first:
                        dealt = min(opp_hp, my_dmg)
                        if opp_has_sash and dealt >= opp_hp:
                            opp_hp = 0.01
                        else:
                            opp_hp = max(0.0, opp_hp - dealt)
                        if opp_hp > 0.0:
                            if own_has_sash and opp_dmg >= my_hp:
                                my_hp = 0.01
                            else:
                                my_hp = max(0.0, my_hp - opp_dmg)
                    else:
                        if own_has_sash and opp_dmg >= my_hp:
                            my_hp = 0.01
                        else:
                            my_hp = max(0.0, my_hp - opp_dmg)
                        if my_hp > 0.0:
                            dealt = min(opp_hp, my_dmg)
                            if opp_has_sash and dealt >= opp_hp:
                                opp_hp = 0.01
                            else:
                                opp_hp = max(0.0, opp_hp - dealt)

                hp_swing = (my_hp - own.hp_frac) - (opp_hp - opp_obs.hp_frac)
                ko_swing = 0.0
                if opp_hp <= 0.0:
                    ko_swing += 1.35
                if my_hp <= 0.0:
                    ko_swing -= 1.10

                next_turn_tempo = 0.0
                if my_hp > 0.0 and opp_hp > 0.0 and info.category != "Status":
                    if my_dmg >= opp_hp and own_spe >= opp_spe:
                        next_turn_tempo += 0.35
                    elif opp_dmg >= my_hp and opp_spe > own_spe:
                        next_turn_tempo -= 0.20

                pivot_bonus = 0.25 if (info.tag == "pivot" and my_hp > 0.0 and opp_hp > 0.0) else 0.0
                branch_val += fp * (hp_swing * 100.0 + ko_swing * 100.0 + next_turn_tempo * 55.0 + pivot_bonus * 50.0 + status_bonus)
            expected_val += prob * branch_val

        if is_mega:
            # Mega Evolution immediately improves stats for the rest of the match
            expected_val += 18.0
        return expected_val

    def _status_1ply_value(
        self,
        info: MoveInfo,
        own: OwnPokemonSlot,
        own_obs: Optional[ObservedPokemon],
        opp_obs: ObservedPokemon,
        opp_belief: SpeciesBelief,
        state: BattleState,
        own_side,
        opp_side,
        opp_dmg: float,
    ) -> float:
        mid = normalize_id(info.name)
        opp_types = opp_belief.types
        # Never set up or set hazards if we are about to get OHKO'd without Focus Sash
        about_to_die = opp_dmg >= own.hp_frac and not (normalize_id(own.item) == "focussash" and own.hp_frac >= 0.99)

        if info.tag == "recovery":
            if normalize_id(info.name) == "rest":
                return 35.0 if (own.hp_frac < 0.38 and opp_dmg < 0.35) else -55.0
            if own.hp_frac < 0.55 and opp_dmg < 0.45:
                return 52.0
            return -35.0
        if info.tag == "hazard":
            if mid == "stealthrock" and opp_side.hazards["stealth_rock"] == 0 and opp_side.alive_count(state.team_size) >= 2:
                return 60.0 if (not about_to_die or normalize_id(own.item) == "focussash") else -40.0
            if mid == "spikes" and opp_side.hazards["spikes"] < 2 and opp_side.alive_count(state.team_size) >= 2 and not about_to_die:
                return 42.0
            return -40.0
        if info.tag == "setup":
            boosts = own_obs.boosts if own_obs else {}
            cur = max(boosts.get("atk", 0), boosts.get("spa", 0), boosts.get("def", 0))
            if not about_to_die and own.hp_frac - opp_dmg >= 0.35 and cur < 2:
                return 65.0
            return -30.0
        if info.tag == "status":
            if opp_obs.status is not None or about_to_die:
                return -30.0
            if mid == "thunderwave" and ("Ground" in opp_types or "Electric" in opp_types):
                return -80.0
            if mid == "willowisp" and "Fire" in opp_types:
                return -80.0
            if mid == "toxic" and ("Poison" in opp_types or "Steel" in opp_types):
                return -80.0
            if mid == "spore" and "Grass" in opp_types:
                return -80.0
            return 52.0
        if info.tag == "screen":
            if not about_to_die:
                return 48.0
            return -20.0
        if info.tag == "protect":
            if self._last_move_was_protect:
                return -140.0
            has_passive = (normalize_id(own.item) == "leftovers" and own.hp_frac < 0.85) or (opp_obs.status in ("psn", "tox", "brn"))
            return 8.0 if has_passive else -28.0
        return -10.0

    def _evaluate_switch_1ply(
        self,
        cand: OwnPokemonSlot,
        opp_obs: ObservedPokemon,
        opp_belief: SpeciesBelief,
        opp_stats: dict[str, float],
        state: BattleState,
        is_force_switch: bool,
    ) -> float:
        own_side = state.get_side(self.side_id)
        cand_types = self.belief.get_types(cand.species)
        hazard_dmg = self._entry_hazard_frac(cand, own_side)
        hp_after_haz = cand.hp_frac - hazard_dmg
        if hp_after_haz <= 0.01:
            return -200.0

        opp_moves = self._opp_candidate_moves(opp_belief, opp_obs, opp_stats, cand, cand_types)
        exp_inc_dmg = sum(dmg * prob for _, dmg, prob in opp_moves)
        hp_after_entry = hp_after_haz if is_force_switch else max(0.0, hp_after_haz - exp_inc_dmg)
        if hp_after_entry <= 0.01 and not is_force_switch:
            return -150.0

        # Evaluate our best counter-attack on the following turn
        best_counter = 0.0
        for mv_id in cand.moves:
            mi = lookup_move_info(mv_id)
            if mi.category == "Status" or mi.base_power <= 0:
                continue
            atk = float(cand.stats.get("atk", 115) if mi.category == "Physical" else cand.stats.get("spa", 115))
            opp_df = opp_stats["def"] if mi.category == "Physical" else opp_stats["spd"]
            dmg = _estimate_lv50_damage_frac(
                mi, atk, opp_df, cand_types, opp_belief.types, opp_belief.likely_ability,
                defender_hp_max=opp_stats["hp"],
                item_mult=_own_item_damage_mult(cand.item, mi.category),
            )
            best_counter = max(best_counter, dmg)

        cand_spe = _own_speed(cand, None)
        opp_spe = opp_stats["spe"] * _boost_multiplier(opp_obs.boosts.get("spe", 0))
        outspeed_bonus = 28.0 if (cand_spe >= opp_spe and best_counter >= opp_obs.hp_frac) else 0.0

        if is_force_switch:
            return best_counter * 90.0 - exp_inc_dmg * 85.0 + outspeed_bonus + hp_after_haz * 35.0 - hazard_dmg * 80.0

        # Voluntary switch: must be on the SAME hp-delta scale as moves (giving up 1 free turn to opponent!)
        # Only worthwhile when incoming mon takes low chip AND strongly threatens opponent next turn.
        switch_turn_hp_loss = -(exp_inc_dmg + hazard_dmg) * 100.0
        positional_gain = (best_counter - 1.25 * exp_inc_dmg) * 55.0 + outspeed_bonus - 35.0 - 30.0 * self._consecutive_switches
        return switch_turn_hp_loss + positional_gain

    def score_actions(self, state: BattleState, req: RequestState) -> list[tuple[str, float]]:
        """Score every legal action using 1-ply Expectimax lookahead and return sorted best-first."""
        legal = extract_legal_actions(req)
        if not legal:
            return [("default", 0.0)]

        own_side = state.get_side(self.side_id)
        opp_side = state.get_opponent_side(self.side_id)
        opp_obs = opp_side.active_pokemon
        if opp_obs is None:
            return [(a, 0.0) for a in legal]

        opp_belief = self.belief.estimate_observed(opp_obs)
        opp_stats = _estimate_opp_stats(opp_belief, opp_obs)
        own_active = req.active_slot
        own_obs = own_side.active_pokemon

        scored: list[tuple[str, float]] = []
        for act in legal:
            if act.startswith("switch "):
                slot = int(act.split()[1])
                cand = req.party[slot - 1]
                val = self._evaluate_switch_1ply(cand, opp_obs, opp_belief, opp_stats, state, req.force_switch)
                scored.append((act, val))
            elif act.startswith("move ") and own_active is not None:
                parts = act.split()
                slot = int(parts[1])
                is_mega = len(parts) >= 3 and parts[2] == "mega"
                mv = req.moves[slot - 1]
                val = self._evaluate_move_1ply(own_active, own_obs, mv, is_mega, opp_obs, opp_belief, opp_stats, state)
                scored.append((act, val))
            else:
                scored.append((act, -50.0))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored

    def choose_action(self, state: BattleState, req: RequestState) -> str:
        scored = self.score_actions(state, req)
        if not scored:
            return "default"
        # Tiny tie-break jitter
        best_act = max(scored, key=lambda item: item[1] + self._rng.uniform(-0.15, 0.15))[0]
        if best_act.startswith("switch "):
            self._consecutive_switches += 1
            self._last_move_was_protect = False
        else:
            self._consecutive_switches = 0
            self._last_move_was_protect = False
            if best_act.startswith("move "):
                try:
                    slot = int(best_act.split()[1])
                    if 1 <= slot <= len(req.moves) and lookup_move_info(req.moves[slot - 1].move_id).tag == "protect":
                        self._last_move_was_protect = True
                except (ValueError, IndexError):
                    pass
        return best_act
