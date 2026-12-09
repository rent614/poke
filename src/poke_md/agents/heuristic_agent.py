"""Strong Phase-1 Heuristic + Belief-Aware Battle Agent for Regulation M-D Singles."""

from __future__ import annotations

import itertools
import random
from typing import TYPE_CHECKING, Optional, Sequence

from poke_md.agents.base import BattleAgent
from poke_md.agents.belief import OpponentBeliefTracker, SpeciesBelief, lookup_move_info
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


def _boost_multiplier(stage: int) -> float:
    if stage >= 0:
        return (2.0 + stage) / 2.0
    return 2.0 / (2.0 - stage)


def _is_mega_stone(item: str) -> bool:
    low = item.strip().lower()
    if not low or low in ("eviolite", "white herb"):
        return False
    return low.endswith("ite") or low.endswith("ite x") or low.endswith("ite y") or low.endswith("ite z")


class HeuristicAgent(BattleAgent):
    """Belief-aware heuristic agent with 6->3 team-preview optimizer and Mega/switch logic."""

    def __init__(
        self,
        meta_sets: Optional[Sequence[PokemonSet]] = None,
        seed: Optional[int] = None,
        name: str = "HeuristicAgent",
    ) -> None:
        super().__init__(name=name)
        self.belief = OpponentBeliefTracker(meta_sets=meta_sets)
        self._rng = random.Random(seed)
        self._consecutive_switches = 0

    def reset(self, side_id: str) -> None:
        super().reset(side_id)
        self._consecutive_switches = 0

    # ------------------------------------------------------------------
    # Team Preview (6 -> 3)
    # ------------------------------------------------------------------
    def _mon_vs_species_score(self, own: OwnPokemonSlot, opp: SpeciesBelief) -> float:
        own_types = self.belief.get_types(own.species)
        best_offense = 0.0
        for mv_id in own.moves:
            info = lookup_move_info(mv_id)
            if info.category == "Status" or info.base_power <= 0:
                continue
            eff = type_effectiveness(info.move_type, opp.types, defender_ability=opp.likely_ability)
            stab = 1.5 if info.move_type in own_types else 1.0
            score = info.base_power * stab * eff * info.accuracy
            if score > best_offense:
                best_offense = score

        # Estimate incoming threat from opponent's likely moves (or STABs if unknown)
        worst_threat = 0.0
        if opp.likely_moves:
            for mv_name, prob in opp.likely_moves:
                info = lookup_move_info(mv_name)
                if info.category == "Status" or info.base_power <= 0:
                    continue
                eff = type_effectiveness(info.move_type, own_types, defender_ability=own.ability)
                stab = 1.5 if info.move_type in opp.types else 1.0
                threat = info.base_power * stab * eff * max(0.35, prob)
                if threat > worst_threat:
                    worst_threat = threat
        else:
            for otype in opp.types:
                eff = type_effectiveness(otype, own_types, defender_ability=own.ability)
                threat = 90.0 * 1.5 * eff
                if threat > worst_threat:
                    worst_threat = threat

        return (best_offense - 0.85 * worst_threat) / 100.0

    def choose_team_preview(self, state: BattleState, req: RequestState) -> str:
        opp_side = state.get_opponent_side(self.side_id)
        opp_species = opp_side.preview_species
        opp_beliefs = [self.belief.estimate_from_species(sp) for sp in opp_species]

        party = req.party
        pick_n = min(req.max_team_size, len(party))
        if not opp_beliefs or len(party) <= pick_n:
            return "team " + "".join(str(i) for i in range(1, pick_n + 1))

        # Precompute 6x6 matchup scores
        matchup: dict[int, list[float]] = {}
        for mon in party:
            matchup[mon.slot] = [self._mon_vs_species_score(mon, ob) for ob in opp_beliefs]

        best_combo: tuple[int, ...] = tuple(range(1, pick_n + 1))
        best_score = float("-inf")

        for combo in itertools.combinations([m.slot for m in party], pick_n):
            mons = [party[s - 1] for s in combo]
            # Coverage: for each opponent species, reward having at least one strong answer
            coverage = 0.0
            for j in range(len(opp_beliefs)):
                scores_vs_j = [matchup[s][j] for s in combo]
                coverage += max(scores_vs_j) + 0.25 * (sum(scores_vs_j) / len(scores_vs_j))

            # Regulation M-D rule: only 1 Mega Evolution per battle -> penalize bringing 2+ Mega stones
            mega_count = sum(1 for m in mons if _is_mega_stone(m.item))
            mega_bonus = 0.35 if mega_count == 1 else (-1.2 * (mega_count - 1) if mega_count > 1 else 0.0)

            # Diversity bonus (distinct primary types)
            unique_types = {t for m in mons for t in self.belief.get_types(m.species)}
            diversity_bonus = 0.08 * len(unique_types)

            total = coverage + mega_bonus + diversity_bonus
            if total > best_score:
                best_score = total
                best_combo = combo

        # Pick best lead among the chosen 3 (prefer hazard/sash/fast pivot with strong average matchup)
        def lead_score(slot: int) -> float:
            mon = party[slot - 1]
            avg_mu = sum(matchup[slot]) / max(1, len(matchup[slot]))
            bonus = 0.0
            move_ids = {normalize_id(m) for m in mon.moves}
            if "stealthrock" in move_ids or "spikes" in move_ids:
                bonus += 0.35
            if normalize_id(mon.item) == "focussash":
                bonus += 0.30
            if any(m in move_ids for m in ("uturn", "voltswitch", "flipturn", "partingshot")):
                bonus += 0.20
            return avg_mu + bonus

        ordered = sorted(best_combo, key=lead_score, reverse=True)
        return "team " + "".join(str(s) for s in ordered)

    # ------------------------------------------------------------------
    # In-battle move & switch evaluation
    # ------------------------------------------------------------------
    def _estimate_attack_score(
        self,
        own: OwnPokemonSlot,
        own_obs: Optional[ObservedPokemon],
        mv: MoveOption,
        opp_obs: ObservedPokemon,
        opp_belief: SpeciesBelief,
        state: BattleState,
    ) -> float:
        info = lookup_move_info(mv.move_id)
        own_types = self.belief.get_types(own.species)
        opp_types = opp_belief.types
        own_side = state.get_side(self.side_id)
        opp_side = state.get_opponent_side(self.side_id)

        if info.category == "Status":
            return self._score_status_move(info.name, info.tag, own, own_obs, opp_obs, opp_belief, state, own_side, opp_side)

        eff = type_effectiveness(info.move_type, opp_types, defender_ability=opp_belief.likely_ability)
        if eff == 0.0:
            return -50.0

        stab = 1.5 if info.move_type in own_types else 1.0

        # Use actual offensive stat + boosts when available
        atk_stat = own.stats.get("atk", 120) if info.category == "Physical" else own.stats.get("spa", 120)
        if own_obs is not None:
            stage_key = "atk" if info.category == "Physical" else "spa"
            atk_stat = int(atk_stat * _boost_multiplier(own_obs.boosts.get(stage_key, 0)))
            if info.category == "Physical" and own_obs.status == "brn":
                atk_stat = int(atk_stat * 0.5)

        def_stage_key = "def" if info.category == "Physical" else "spd"
        def_mult = _boost_multiplier(opp_obs.boosts.get(def_stage_key, 0))
        est_def = 115.0 * def_mult

        # Approximate fraction of opponent HP dealt (rough Lv50 formula proxy)
        raw_damage_frac = ((0.44 * info.base_power * (atk_stat / max(40.0, est_def))) / 165.0) * stab * eff
        expected_dmg = raw_damage_frac * info.accuracy

        score = expected_dmg * 100.0
        # Strong bonus for likely KO (especially with priority!)
        if expected_dmg >= opp_obs.hp_frac:
            score += 45.0
            if info.priority > 0:
                score += 20.0
        elif info.priority > 0 and own.hp_frac < 0.35:
            score += 15.0

        # Pivot moves gain extra value when matchup is awkward
        if info.tag == "pivot":
            score += 12.0

        return score

    def _score_status_move(
        self,
        move_name: str,
        tag: str,
        own: OwnPokemonSlot,
        own_obs: Optional[ObservedPokemon],
        opp_obs: ObservedPokemon,
        opp_belief: SpeciesBelief,
        state: BattleState,
        own_side,
        opp_side,
    ) -> float:
        mid = normalize_id(move_name)
        opp_types = opp_belief.types

        if tag == "recovery":
            if own.hp_frac < 0.45:
                return 72.0
            if own.hp_frac < 0.65:
                return 42.0
            return -10.0

        if tag == "hazard":
            if mid == "stealthrock" and opp_side.hazards["stealth_rock"] == 0 and opp_side.alive_count(state.team_size) >= 2:
                return 62.0 if state.turn <= 4 else 35.0
            if mid == "spikes" and opp_side.hazards["spikes"] < 2 and opp_side.alive_count(state.team_size) >= 2:
                return 48.0 if state.turn <= 5 else 20.0
            if mid == "toxicspikes" and opp_side.hazards["toxic_spikes"] == 0 and opp_side.alive_count(state.team_size) >= 2:
                return 45.0
            return -15.0

        if tag == "setup":
            boosts = own_obs.boosts if own_obs else {}
            already_boosted = max(boosts.get("atk", 0), boosts.get("spa", 0), boosts.get("def", 0))
            if own.hp_frac > 0.65 and already_boosted < 2:
                return 55.0
            if own.hp_frac > 0.50 and already_boosted == 0:
                return 35.0
            return -5.0

        if tag == "screen":
            if mid == "reflect" and own_side.screens["reflect"] == 0:
                return 50.0
            if mid == "lightscreen" and own_side.screens["light_screen"] == 0:
                return 50.0
            if mid == "tailwind" and own_side.screens["tailwind"] == 0:
                return 48.0
            return -15.0

        if tag == "status":
            if mid == "taunt":
                return 28.0 if state.turn <= 3 else 10.0
            if opp_obs.status is not None:
                return -20.0
            if mid == "thunderwave" and ("Ground" in opp_types or "Electric" in opp_types):
                return -40.0
            if mid == "willowisp" and "Fire" in opp_types:
                return -40.0
            if mid == "toxic" and ("Poison" in opp_types or "Steel" in opp_types):
                return -40.0
            if mid == "spore" and "Grass" in opp_types:
                return -40.0
            return 46.0

        if tag == "protect":
            return 12.0 if own.hp_frac < 0.7 else 2.0

        return 5.0

    def _switch_score(
        self,
        candidate: OwnPokemonSlot,
        opp_obs: ObservedPokemon,
        opp_belief: SpeciesBelief,
        state: BattleState,
    ) -> float:
        own_types = self.belief.get_types(candidate.species)
        own_side = state.get_side(self.side_id)

        # Estimate Stealth Rock / Spikes chip on entry
        hazard_penalty = 0.0
        if own_side.hazards["stealth_rock"] > 0 and normalize_id(candidate.item) != "heavydutyboots":
            sr_eff = type_effectiveness("Rock", own_types)
            hazard_penalty += 12.5 * sr_eff
        if own_side.hazards["spikes"] > 0 and "Flying" not in own_types and normalize_id(candidate.ability) != "levitate":
            if normalize_id(candidate.item) != "heavydutyboots":
                hazard_penalty += 8.0 * own_side.hazards["spikes"]

        if candidate.hp_frac * 100.0 <= hazard_penalty + 2.0:
            return -80.0

        # Best offensive move candidate has against active opponent
        best_off = 0.0
        for mv_id in candidate.moves:
            info = lookup_move_info(mv_id)
            if info.category == "Status" or info.base_power <= 0:
                continue
            eff = type_effectiveness(info.move_type, opp_belief.types, defender_ability=opp_belief.likely_ability)
            stab = 1.5 if info.move_type in own_types else 1.0
            best_off = max(best_off, info.base_power * stab * eff * 0.55)

        # Worst incoming threat from opponent's observed/predicted moves
        worst_inc = 0.0
        opp_moves = opp_belief.likely_moves or [(t, 0.8) for t in opp_belief.types]
        for mv_name, prob in opp_moves:
            if mv_name in opp_belief.types:
                eff = type_effectiveness(mv_name, own_types, defender_ability=candidate.ability)
                worst_inc = max(worst_inc, 90.0 * 1.5 * eff * 0.5)
            else:
                info = lookup_move_info(mv_name)
                if info.category == "Status" or info.base_power <= 0:
                    continue
                eff = type_effectiveness(info.move_type, own_types, defender_ability=candidate.ability)
                stab = 1.5 if info.move_type in opp_belief.types else 1.0
                worst_inc = max(worst_inc, info.base_power * stab * eff * max(0.4, prob) * 0.55)

        hp_bonus = candidate.hp_frac * 35.0
        return best_off - 1.05 * worst_inc + hp_bonus - hazard_penalty

    def choose_action(self, state: BattleState, req: RequestState) -> str:
        legal = extract_legal_actions(req)
        if not legal:
            return "default"
        if len(legal) == 1:
            return legal[0]

        own_side = state.get_side(self.side_id)
        opp_side = state.get_opponent_side(self.side_id)
        opp_obs = opp_side.active_pokemon

        if opp_obs is None:
            return legal[0]

        opp_belief = self.belief.estimate_observed(opp_obs)
        own_active = req.active_slot
        own_obs = own_side.active_pokemon

        # Force switch: pick best bench Pokemon
        if req.force_switch:
            best_sw = legal[0]
            best_val = float("-inf")
            for act in legal:
                if act.startswith("switch "):
                    slot = int(act.split()[1])
                    cand = req.party[slot - 1]
                    val = self._switch_score(cand, opp_obs, opp_belief, state)
                    if val > best_val:
                        best_val = val
                        best_sw = act
            self._consecutive_switches = 0
            return best_sw

        # Score all legal moves and switches
        scored: list[tuple[float, str]] = []
        best_move_score = float("-inf")

        for act in legal:
            if act.startswith("move "):
                parts = act.split()
                slot = int(parts[1])
                is_mega = len(parts) >= 3 and parts[2] == "mega"
                mv = req.moves[slot - 1]
                val = self._estimate_attack_score(own_active, own_obs, mv, opp_obs, opp_belief, state) if own_active else 0.0
                if is_mega:
                    # Prefer Mega Evolving right away when attacking (immediate stat/ability boost)
                    val += 14.0
                best_move_score = max(best_move_score, val)
                scored.append((val, act))

            elif act.startswith("switch "):
                slot = int(act.split()[1])
                cand = req.party[slot - 1]
                # Discourage switching repeatedly or when we already have a strong attack
                loop_penalty = 25.0 + 30.0 * self._consecutive_switches
                val = self._switch_score(cand, opp_obs, opp_belief, state) - loop_penalty
                scored.append((val, act))

        # Tiny jitter for tie-breaking without destabilizing strong choices
        scored.sort(key=lambda item: item[0] + self._rng.uniform(-0.25, 0.25), reverse=True)
        chosen = scored[0][1]

        if chosen.startswith("switch "):
            self._consecutive_switches += 1
        else:
            self._consecutive_switches = 0
        return chosen
