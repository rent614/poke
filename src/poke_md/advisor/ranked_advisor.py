"""Phase 4: real-time Ranked Match Advisor for Pokemon Champions Regulation M-D Singles.

Usage while playing a ranked game on the real console/app:

* At Team Preview, enter the opponent's 6 species -> ranked 6->3 picks (lead + 2 bench).
* Each turn, enter what you see (actives, HP%, revealed moves/item, hazards...) -> ranked
  move / Mega move / switch recommendations with reasons, plus the updated opponent belief.

The scorer reuses :class:`HeuristicAgent` damage / switch heuristics and can optionally be
blended with a trained neural agent exposing (duck-typed)::

    preview_probabilities(state: BattleState, req: RequestState) -> Sequence[float]  # len 60
    action_probabilities(state: BattleState, req: RequestState) -> Sequence[float]   # len 14

Run interactively with ``python -m poke_md.advisor.ranked_advisor --team my_team.txt``.
"""

from __future__ import annotations

import argparse
import copy
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from poke_md.agents.belief import SpeciesBelief, lookup_move_info
from poke_md.agents.heuristic_agent import HeuristicAgent
from poke_md.mechanics.team import PokemonSet, Team, load_meta_pool
from poke_md.mechanics.type_chart import type_effectiveness
from poke_md.rl.encoder import (
    ALL_PREVIEW_ORDERS,
    NUM_BATTLE_ACTIONS,
    NUM_PREVIEW_ACTIONS,
    action_to_index,
)
from poke_md.showdown.protocol import (
    BattleState,
    MoveOption,
    ObservedPokemon,
    OwnPokemonSlot,
    RequestState,
    extract_legal_actions,
    normalize_id,
)

_HAZARD_KEYS = ("stealth_rock", "spikes", "toxic_spikes", "sticky_web")
_PIVOT_MOVES = {"uturn", "voltswitch", "flipturn", "partingshot"}
_HAZARD_MOVES = {"stealthrock", "spikes", "toxicspikes", "stickyweb"}
_SWITCH_PENALTY = 25.0  # tempo cost of a voluntary switch (the opponent gets a free action)
_SWITCH_GAIN_WEIGHT = 0.5  # matchup-improvement -> move-score scale
_MEGA_BONUS = 14.0


@dataclass
class PreviewRecommendation:
    lead: str
    bench: list[str]
    order_cmd: str
    score: float
    mega_count: int
    reasons: list[str] = field(default_factory=list)


@dataclass
class ActionRecommendation:
    action: str
    label: str
    score: float
    reasons: list[str] = field(default_factory=list)


def _eff_label(eff: float) -> str:
    if eff == 0.0:
        return "無効 (immune)"
    if eff >= 4.0:
        return "4倍抜群 (x4)"
    if eff >= 2.0:
        return "効果抜群 (x2)"
    if eff <= 0.25:
        return "1/4 (x0.25)"
    if eff < 1.0:
        return "いまひとつ (x0.5)"
    return "等倍 (x1)"


def _set_stats(pset: PokemonSet) -> dict[str, int]:
    """Lv50 stats when base stats are known, else an empty dict (heuristics use defaults)."""
    if not pset.base_stats or len(pset.base_stats) < 6:
        return {}
    try:
        from poke_md.mechanics.sp import calc_lv50_stats

        stats = calc_lv50_stats(pset.base_stats, pset.sp, pset.nature, pset.ivs)
        return {k: v for k, v in stats.items() if k != "hp"}
    except Exception:
        return {}


class RankedMatchAdvisor:
    """Team Preview and per-turn decision support for live ranked Singles games."""

    def __init__(
        self,
        own_team: Team,
        meta_sets: Optional[Sequence[PokemonSet]] = None,
        neural_agent: Any = None,
        neural_weight: float = 0.5,
    ) -> None:
        if not own_team.pokemon:
            raise ValueError("own_team must contain at least one Pokemon")
        self.own_team = own_team
        self.neural_agent = neural_agent
        self.neural_weight = float(neural_weight)
        self._heur = HeuristicAgent(meta_sets=meta_sets, seed=0, name="AdvisorHeuristic")
        self._heur.reset("p1")
        self.belief = self._heur.belief
        # Register own team typings (useful for species missing from the meta pool).
        for pset in own_team.pokemon:
            if pset.types:
                self.belief._species_types.setdefault(normalize_id(pset.species), list(pset.types))
        self._stats = [_set_stats(p) for p in own_team.pokemon]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _own_slot(self, idx: int, hp_frac: float = 1.0, active: bool = False, status: Optional[str] = None) -> OwnPokemonSlot:
        pset = self.own_team.pokemon[idx]
        hp_frac = max(0.0, min(1.0, float(hp_frac)))
        return OwnPokemonSlot(
            slot=idx + 1,
            ident=f"p1: {pset.species}",
            species=pset.species,
            hp_frac=hp_frac,
            hp_current=int(round(hp_frac * 100)),
            hp_max=100,
            status=status,
            fainted=hp_frac <= 0.0,
            active=active,
            stats=dict(self._stats[idx]),
            moves=[normalize_id(m) for m in pset.moves],
            ability=normalize_id(pset.ability),
            item=pset.item,
        )

    def _find_own(self, species: str) -> int:
        key = normalize_id(species.split("-Mega")[0])
        for i, p in enumerate(self.own_team.pokemon):
            if normalize_id(p.species) == key:
                return i
        for i, p in enumerate(self.own_team.pokemon):
            if normalize_id(p.species).startswith(key) or key.startswith(normalize_id(p.species)):
                return i
        raise KeyError(f"{species!r} is not in your team ({', '.join(p.species for p in self.own_team.pokemon)})")

    def _best_hit(self, pset: PokemonSet, opp: SpeciesBelief) -> tuple[float, str, float]:
        """(score, move, effectiveness) of the best attacking move of ``pset`` vs ``opp``."""
        own_types = self.belief.get_types(pset.species)
        best = (0.0, "", 1.0)
        for mv in pset.moves:
            info = lookup_move_info(mv)
            if info.category == "Status" or info.base_power <= 0:
                continue
            eff = type_effectiveness(info.move_type, opp.types, defender_ability=opp.likely_ability)
            stab = 1.5 if info.move_type in own_types else 1.0
            score = info.base_power * stab * eff * info.accuracy
            if score > best[0]:
                best = (score, info.name, eff)
        return best

    def _neural_probs(self, method: str, state: BattleState, req: RequestState, size: int) -> Optional[list[float]]:
        fn = getattr(self.neural_agent, method, None) if self.neural_agent is not None else None
        if fn is None:
            return None
        try:
            probs = [float(p) for p in fn(state, req)]
        except Exception:
            return None
        return probs if len(probs) == size else None

    # ------------------------------------------------------------------
    # Team Preview
    # ------------------------------------------------------------------
    def recommend_team_preview(self, opponent_species: Sequence[str], top_k: int = 5) -> list[PreviewRecommendation]:
        """Rank all 60 (lead, unordered bench pair) picks against ``opponent_species``."""
        team = self.own_team.pokemon
        if len(team) < 3:
            raise ValueError("Team Preview needs at least 3 Pokemon")
        opp_names = [s.strip() for s in opponent_species if s and s.strip()]
        opp_beliefs = [self.belief.estimate_from_species(s) for s in opp_names]
        party = [self._own_slot(i) for i in range(len(team))]

        matchup = [[self._heur._mon_vs_species_score(party[i], ob) for ob in opp_beliefs] for i in range(len(team))]
        hits = [[self._best_hit(team[i], ob) for ob in opp_beliefs] for i in range(len(team))]
        is_mega = [p.is_mega_stone_holder() for p in team]

        neural: Optional[list[float]] = None
        if self.neural_agent is not None and len(team) == 6:
            state = BattleState(format_id="advisor")
            state.sides["p2"].preview_species = list(opp_names)
            req = RequestState(rqid=0, side_id="p1", team_preview=True, max_team_size=3, party=party)
            neural = self._neural_probs("preview_probabilities", state, req, NUM_PREVIEW_ACTIONS)

        def lead_utility(i: int) -> tuple[float, list[str]]:
            mids = {normalize_id(m) for m in team[i].moves}
            bonus, tags = 0.0, []
            if mids & _HAZARD_MOVES:
                bonus += 0.35
                tags.append("設置技 (hazards)")
            if normalize_id(team[i].item) == "focussash":
                bonus += 0.30
                tags.append("きあいのタスキ (Focus Sash)")
            if mids & _PIVOT_MOVES:
                bonus += 0.20
                tags.append("対面操作 (pivot)")
            return bonus, tags

        candidates: list[tuple[float, int, tuple[int, int, int]]] = []
        for idx, order in enumerate(ALL_PREVIEW_ORDERS):
            picks = tuple(int(ch) - 1 for ch in order)
            if any(p >= len(team) for p in picks):
                continue
            mega_count = sum(1 for p in picks if is_mega[p])
            coverage = 0.0
            for j in range(len(opp_beliefs)):
                vs = [matchup[p][j] for p in picks]
                coverage += max(vs) + 0.25 * sum(vs) / len(vs)
            norm = max(1, len(opp_beliefs))
            coverage /= norm  # scale-free w.r.t. how many opponents were entered
            mega_bonus = 0.35 if mega_count == 1 else (-1.2 * (mega_count - 1) if mega_count > 1 else 0.0)
            types = {t for p in picks for t in self.belief.get_types(team[p].species)}
            diversity = 0.08 * len(types)
            lead_avg = (sum(matchup[picks[0]]) / norm) if opp_beliefs else 0.0
            lead_bonus, _ = lead_utility(picks[0])
            score = coverage + mega_bonus + diversity + 0.3 * lead_avg + lead_bonus
            if neural is not None:
                # Relative-to-uniform log-odds so the heuristic stays in charge unless the net is confident.
                score += self.neural_weight * math.log(max(1e-6, neural[idx]) * NUM_PREVIEW_ACTIONS)
            candidates.append((score, mega_count, picks))

        # Regulation M-D: only one Mega Evolution per battle -> never bring two Mega stones if avoidable.
        valid = [c for c in candidates if c[1] <= 1] or candidates
        valid.sort(key=lambda c: c[0], reverse=True)

        recs: list[PreviewRecommendation] = []
        for score, mega_count, picks in valid[: max(1, top_k)]:
            reasons: list[str] = []
            for j, name in enumerate(opp_names):
                best_p = max(picks, key=lambda p: matchup[p][j])
                hit_score, move, eff = hits[best_p][j]
                if matchup[best_p][j] > 0 and eff >= 2.0:
                    reasons.append(f"◎ {team[best_p].species} → {name}: {move} {_eff_label(eff)}")
                elif matchup[best_p][j] <= 0:
                    reasons.append(f"⚠ {name} への有効打が薄い (weak answer to {name})")
            mega_mons = [team[p] for p in picks if is_mega[p]]
            if mega_mons:
                reasons.append(f"メガ枠 (Mega slot): {mega_mons[0].species} @ {mega_mons[0].item}")
            else:
                reasons.append("メガ枠なし (no Mega in this pick)")
            _, lead_tags = lead_utility(picks[0])
            lead_txt = f"先発 (lead) {team[picks[0]].species}"
            if lead_tags:
                lead_txt += ": " + " / ".join(lead_tags)
            reasons.append(lead_txt)
            recs.append(
                PreviewRecommendation(
                    lead=team[picks[0]].species,
                    bench=[team[p].species for p in picks[1:]],
                    order_cmd="team " + "".join(str(p + 1) for p in picks),
                    score=round(score, 4),
                    mega_count=mega_count,
                    reasons=reasons,
                )
            )
        return recs

    # ------------------------------------------------------------------
    # In-battle turn
    # ------------------------------------------------------------------
    def build_turn_state(
        self,
        own_active: str,
        own_hp_frac: float,
        opp_active: str,
        opp_hp_frac: float,
        own_bench: Sequence[tuple[str, float]] = (),
        opp_revealed_moves: Sequence[str] = (),
        opp_revealed_item: Optional[str] = None,
        opp_revealed_ability: Optional[str] = None,
        can_mega: bool = False,
        own_status: Optional[str] = None,
        opp_status: Optional[str] = None,
        own_boosts: Optional[dict[str, int]] = None,
        opp_boosts: Optional[dict[str, int]] = None,
        own_hazards: Optional[dict[str, int]] = None,
        opp_hazards: Optional[dict[str, int]] = None,
        turn: int = 1,
    ) -> tuple[BattleState, RequestState]:
        """Construct a synthetic (BattleState, RequestState) for side ``p1`` from live inputs."""
        state = BattleState(format_id="advisor", turn=int(turn))
        own_side, opp_side = state.sides["p1"], state.sides["p2"]

        act_idx = self._find_own(own_active)
        act_set = self.own_team.pokemon[act_idx]
        own_obs = ObservedPokemon(
            species=act_set.species,
            nickname=act_set.species,
            hp_frac=max(0.0, min(1.0, own_hp_frac)),
            status=own_status,
            fainted=own_hp_frac <= 0.0,
            active=True,
        )
        for k, v in (own_boosts or {}).items():
            if k in own_obs.boosts:
                own_obs.boosts[k] = max(-6, min(6, int(v)))
        own_side.team[own_obs.nickname] = own_obs
        own_side.active_key = own_obs.nickname
        own_side.mega_used = not can_mega and act_set.is_mega_stone_holder()

        opp_is_mega = "-mega" in opp_active.lower()
        opp_obs = ObservedPokemon(
            species=opp_active,
            nickname=opp_active,
            hp_frac=max(0.0, min(1.0, opp_hp_frac)),
            status=opp_status,
            active=True,
            revealed_moves=[m for m in opp_revealed_moves if m],
            revealed_item=opp_revealed_item or None,
            revealed_ability=opp_revealed_ability or None,
            is_mega=opp_is_mega,
        )
        for k, v in (opp_boosts or {}).items():
            if k in opp_obs.boosts:
                opp_obs.boosts[k] = max(-6, min(6, int(v)))
        opp_side.team[opp_obs.nickname] = opp_obs
        opp_side.active_key = opp_obs.nickname
        opp_side.preview_species = [opp_active]
        opp_side.mega_used = opp_is_mega

        for side, hz in ((own_side, own_hazards), (opp_side, opp_hazards)):
            for k, v in (hz or {}).items():
                if k in side.hazards:
                    side.hazards[k] = int(v)

        party = [self._own_slot(act_idx, own_hp_frac, active=True, status=own_status)]
        for entry in own_bench:
            if isinstance(entry, str):
                species, hp = entry, 1.0
            else:
                species, hp = entry
            b_idx = self._find_own(species)
            if b_idx == act_idx or any(p.slot == b_idx + 1 for p in party):
                continue
            slot = self._own_slot(b_idx, float(hp))
            party.append(slot)
            bench_obs = ObservedPokemon(species=slot.species, nickname=slot.species, hp_frac=slot.hp_frac, fainted=slot.fainted)
            own_side.team[bench_obs.nickname] = bench_obs
        # Renumber to Showdown-style request slots (active first).
        for i, mon in enumerate(party, start=1):
            mon.slot = i

        force_switch = own_hp_frac <= 0.0
        moves = [] if force_switch else [
            MoveOption(slot=i, move_id=normalize_id(m), move_name=m, pp=8, max_pp=8)
            for i, m in enumerate(act_set.moves[:4], start=1)
        ]
        req = RequestState(
            rqid=int(turn),
            side_id="p1",
            force_switch=force_switch,
            can_mega_evo=bool(can_mega) and not force_switch,
            moves=moves,
            party=party,
        )
        return state, req

    def recommend_turn(
        self,
        own_active: str,
        own_hp_frac: float,
        opp_active: str,
        opp_hp_frac: float,
        own_bench: Sequence[tuple[str, float]] = (),
        opp_revealed_moves: Sequence[str] = (),
        opp_revealed_item: Optional[str] = None,
        opp_revealed_ability: Optional[str] = None,
        can_mega: bool = False,
        own_status: Optional[str] = None,
        opp_status: Optional[str] = None,
        own_boosts: Optional[dict[str, int]] = None,
        opp_boosts: Optional[dict[str, int]] = None,
        own_hazards: Optional[dict[str, int]] = None,
        opp_hazards: Optional[dict[str, int]] = None,
        turn: int = 1,
        top_k: int = 3,
    ) -> tuple[SpeciesBelief, list[ActionRecommendation]]:
        """Score every legal move / Mega move / switch and return (opponent belief, top-K)."""
        state, req = self.build_turn_state(
            own_active, own_hp_frac, opp_active, opp_hp_frac, own_bench,
            opp_revealed_moves, opp_revealed_item, opp_revealed_ability, can_mega,
            own_status, opp_status, own_boosts, opp_boosts, own_hazards, opp_hazards, turn,
        )
        own_side, opp_side = state.sides["p1"], state.sides["p2"]
        opp_obs = opp_side.active_pokemon
        own_obs = own_side.active_pokemon
        assert opp_obs is not None
        opp_belief = self.belief.estimate_observed(opp_obs)
        own_active_slot = req.active_slot
        own_types = self.belief.get_types(own_active_slot.species) if own_active_slot else []

        neural = self._neural_probs("action_probabilities", state, req, NUM_BATTLE_ACTIONS)

        # Value of staying in, measured with the same matchup heuristic as switch candidates
        # (entry hazards zeroed: the active Pokemon does not pay them again).
        stay_value = 0.0
        if own_active_slot is not None and not req.force_switch:
            no_hz = copy.deepcopy(state)
            for k in no_hz.sides["p1"].hazards:
                no_hz.sides["p1"].hazards[k] = 0
            stay_value = self._heur._switch_score(own_active_slot, opp_obs, opp_belief, no_hz)

        recs: list[ActionRecommendation] = []
        for act in extract_legal_actions(req):
            parts = act.split()
            reasons: list[str] = []
            if parts[0] == "move" and own_active_slot is not None:
                slot = int(parts[1])
                is_mega = len(parts) >= 3 and parts[2] == "mega"
                mv = req.moves[slot - 1]
                info = lookup_move_info(mv.move_id)
                score = self._heur._estimate_attack_score(own_active_slot, own_obs, mv, opp_obs, opp_belief, state)
                if info.category != "Status":
                    eff = type_effectiveness(info.move_type, opp_belief.types, defender_ability=opp_belief.likely_ability)
                    reasons.append(f"{info.move_type} 技: {_eff_label(eff)}")
                    if info.move_type in own_types:
                        reasons.append("タイプ一致 (STAB)")
                    if score >= 45.0 and eff > 0:
                        reasons.append("高打点・撃破も視野 (high damage / KO range)")
                    if info.priority > 0:
                        reasons.append(f"先制技 (priority +{info.priority})")
                    if info.accuracy < 1.0:
                        reasons.append(f"命中 {int(info.accuracy * 100)}%")
                else:
                    reasons.append(f"変化技 (status: {info.tag or 'other'})")
                if is_mega:
                    score += _MEGA_BONUS
                    reasons.append("メガシンカで能力・特性が強化 (Mega Evolve now)")
                label = f"{mv.move_name}" + (" + メガシンカ" if is_mega else "")
            elif parts[0] == "switch":
                cand = req.party[int(parts[1]) - 1]
                raw = self._heur._switch_score(cand, opp_obs, opp_belief, state)
                if req.force_switch:
                    score = raw
                else:
                    # A voluntary switch forgoes this turn's attack: only worth it for a clear matchup gain.
                    gain = raw - stay_value
                    score = _SWITCH_GAIN_WEIGHT * gain - _SWITCH_PENALTY
                    reasons.append(f"対面改善度 (matchup gain) {gain:+.0f}")
                cand_set = self.own_team.pokemon[self._find_own(cand.species)]
                _, move, eff = self._best_hit(cand_set, opp_belief)
                if move:
                    reasons.append(f"{move} が {_eff_label(eff)}")
                cand_types = self.belief.get_types(cand.species)
                resisted = [
                    m for m, _ in opp_belief.likely_moves
                    if lookup_move_info(m).base_power > 0
                    and type_effectiveness(lookup_move_info(m).move_type, cand_types, defender_ability=cand.ability) < 1.0
                ]
                if resisted:
                    reasons.append("受けられる技 (resists): " + ", ".join(resisted[:3]))
                if own_side.hazards.get("stealth_rock", 0) and normalize_id(cand.item) != "heavydutyboots":
                    reasons.append(f"ステルスロック被弾 x{type_effectiveness('Rock', cand_types):g}")
                reasons.append(f"残りHP {int(round(cand.hp_frac * 100))}%")
                label = f"交代 → {cand.species} (switch)"
            else:
                score, label = 0.0, act

            if neural is not None:
                idx = action_to_index(act)
                if 0 <= idx < NUM_BATTLE_ACTIONS:
                    score += self.neural_weight * 20.0 * neural[idx]
                    reasons.append(f"NN 方策確率 {neural[idx]:.0%}")
            recs.append(ActionRecommendation(action=act, label=label, score=round(score, 3), reasons=reasons))

        recs.sort(key=lambda r: r.score, reverse=True)
        return opp_belief, recs[: max(1, top_k)]


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
def format_preview_report(recs: Sequence[PreviewRecommendation], opponent_species: Sequence[str] = ()) -> str:
    lines = ["=== Team Preview 推奨選出 (6→3) ==="]
    if opponent_species:
        lines.append("相手 (opponent): " + ", ".join(opponent_species))
    for rank, r in enumerate(recs, start=1):
        lines.append(
            f"#{rank} [{r.order_cmd}] 先発 {r.lead} / 控え {', '.join(r.bench)}  score={r.score:.2f}  mega={r.mega_count}"
        )
        for reason in r.reasons:
            lines.append(f"    - {reason}")
    return "\n".join(lines)


def format_turn_report(belief: SpeciesBelief, recs: Sequence[ActionRecommendation], turn: Optional[int] = None) -> str:
    head = "=== 行動推奨" + (f" (turn {turn})" if turn is not None else "") + " ==="
    lines = [head, f"相手推定 (opponent belief): {belief.species} [{'/'.join(belief.types)}]"]
    if belief.likely_moves:
        lines.append("  予想技: " + ", ".join(f"{m} {p:.0%}" for m, p in belief.likely_moves[:6]))
    if belief.likely_item:
        lines.append(f"  予想持ち物: {belief.likely_item}")
    if belief.likely_ability:
        lines.append(f"  予想特性: {belief.likely_ability}")
    if belief.is_mega_candidate:
        lines.append("  メガシンカの可能性あり (Mega candidate)")
    for rank, r in enumerate(recs, start=1):
        lines.append(f"#{rank} {r.label}  [{r.action}]  score={r.score:.1f}")
        for reason in r.reasons:
            lines.append(f"    - {reason}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Interactive CLI
# ---------------------------------------------------------------------------
def _parse_pairs(text: str) -> list[tuple[str, float]]:
    """Parse ``"Garchomp:80, Heatran:100"`` into ``[("Garchomp", 0.8), ("Heatran", 1.0)]``."""
    out: list[tuple[str, float]] = []
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        name, _, hp = chunk.partition(":")
        try:
            frac = float(hp) / 100.0 if hp.strip() else 1.0
        except ValueError:
            frac = 1.0
        out.append((name.strip(), frac))
    return out


def _parse_kv(text: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for chunk in text.split(","):
        k, _, v = chunk.strip().partition("=")
        if k and v:
            try:
                out[k.strip()] = int(v)
            except ValueError:
                pass
    return out


def _ask(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except EOFError:
        return ""


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Pokemon Champions Reg M-D Singles ranked advisor")
    parser.add_argument("--team", help="Showdown export paste of your 6 Pokemon")
    parser.add_argument("--meta-pool", default="data/reg_md_meta_pool.json", help="meta pool JSON (priors)")
    parser.add_argument("--team-index", type=int, default=0, help="benchmark team index if --team is omitted")
    args = parser.parse_args(argv)

    meta_sets: list[PokemonSet] = []
    bench_teams: list[Team] = []
    if Path(args.meta_pool).exists():
        meta_sets, bench_teams = load_meta_pool(args.meta_pool)
    if args.team:
        team = Team.from_showdown_paste(Path(args.team).read_text(encoding="utf-8"), name="My Team")
    elif bench_teams:
        team = bench_teams[args.team_index % len(bench_teams)]
    else:
        print("--team か --meta-pool が必要です (need --team or a meta pool)", file=sys.stderr)
        return 2

    advisor = RankedMatchAdvisor(team, meta_sets=meta_sets)
    print("自分のチーム: " + ", ".join(p.species for p in team.pokemon))
    opp = [s.strip() for s in _ask("相手の6匹 (comma separated): ").split(",") if s.strip()]
    if opp:
        print(format_preview_report(advisor.recommend_team_preview(opp), opp))

    turn = 1
    print("\n各ターンの入力 (空行で終了 / empty line to quit)")
    while True:
        own = _parse_pairs(_ask(f"[T{turn}] 自分の場 Species:HP% : "))
        if not own:
            break
        opp_act = _parse_pairs(_ask(f"[T{turn}] 相手の場 Species:HP% : "))
        if not opp_act:
            break
        bench = _parse_pairs(_ask("控え Species:HP%, ... : "))
        moves = [m.strip() for m in _ask("相手の判明技 (comma): ").split(",") if m.strip()]
        item = _ask("相手の判明持ち物 (空可): ") or None
        can_mega = _ask("メガシンカ可能? [y/N]: ").lower().startswith("y")
        own_hz = _parse_kv(_ask("自分側の設置物 e.g. stealth_rock=1,spikes=2 : "))
        try:
            belief, recs = advisor.recommend_turn(
                own[0][0], own[0][1], opp_act[0][0], opp_act[0][1],
                own_bench=bench, opp_revealed_moves=moves, opp_revealed_item=item,
                can_mega=can_mega, own_hazards=own_hz, turn=turn,
            )
        except KeyError as exc:
            print(f"入力エラー: {exc}")
            continue
        print(format_turn_report(belief, recs, turn))
        turn += 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
