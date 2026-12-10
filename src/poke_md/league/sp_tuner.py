"""Stage-2 Champions Stat Point (SP) Optimizer.

After Stage 1 (Universal League / Evolutionary Search) locks in the strongest
6-Pokemon skeletons (species, moves, items, natures), this module tunes each
slot's Champions SP spread (0..32 per stat, total <= 66) using:

1. Exact Level-50 meta speed-tier breakpoints (both raw and +1 setup tiers).
2. Role-aware Champions SP archetypes (bulky sweepers, mixed-bulk walls,
   high-HP Def/SpD splits, Assault Vest spreads, speed-crept pivots).
3. Coordinate ascent with Common Random Numbers (fixed gauntlet & seeds)
   so small stat advantages aren't drowned out by battle RNG.
4. Optional local refinement around winning non-baseline spreads.
5. Strictly isolated hold-out verification gate so a tuned spread is only
   adopted when it preserves or improves unseen generalization.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from ..agents.base import BattleAgent
from ..agents.tactical_agent import TacticalSearchAgent
from ..eval.runner import MatchupStats, evaluate_matchup
from ..mechanics.sp import (
    MAX_SP_PER_STAT,
    MAX_TOTAL_SP,
    NATURE_MODIFIERS,
    STATS,
    calc_lv50_stat,
    calc_lv50_stats,
    validate_sp_spread,
)
from ..mechanics.team import PokemonSet, Team
from ..showdown.bridge import ShowdownBridge
from ..showdown.protocol import normalize_id

MatchupEvalFn = Callable[[Team, Team, int], MatchupStats]

_SPEED_BOOST_MOVES = frozenset({
    "dragondance",
    "quiverdance",
    "shellsmash",
    "agility",
    "shiftgear",
    "rockpolish",
    "autotomize",
    "scaleshot",
    "flamecharge",
    "trailblaze",
    "rapidspin",
    "tidyup",
    "victorydance",
})

_SUPPORT_MOVES = frozenset({
    "recover",
    "roost",
    "slackoff",
    "softboiled",
    "moonlight",
    "morningsun",
    "synthesis",
    "shoreup",
    "milkdrink",
    "strengthsap",
    "wish",
    "rest",
    "sleeptalk",
    "stealthrock",
    "spikes",
    "toxicspikes",
    "stickyweb",
    "willowisp",
    "thunderwave",
    "toxic",
    "spore",
    "yawn",
    "taunt",
    "encore",
    "glare",
    "nuzzle",
    "trickroom",
    "whirlwind",
    "roar",
    "haze",
    "leechseed",
    "protect",
    "substitute",
    "defog",
    "reflect",
    "lightscreen",
    "auroraveil",
    "partingshot",
    "chillyreception",
    "teleport",
})

_TRICK_ROOM_NATURES = frozenset({"brave", "quiet", "relaxed", "sassy"})

# Fallback Reg M-D Lv50 speed targets when opponent base stats are absent
_DEFAULT_META_SPEEDS = [
    102,  # neutral base 80 uninvested / bulky pivot tier
    112,  # neutral base 90 uninvested
    120,  # fast bulky base 85/90
    132,  # neutral base 80 max / base 100 mid
    137,  # Adamant base 85 max (Rillaboom)
    145,  # neutral base 93 max
    152,  # neutral base 100 max (Charizard/Zapdos/Heatran-ish)
    167,  # Jolly/Timid base 100 max (Charizard / Salamence)
    169,  # Jolly base 102 max (Garchomp)
    178,  # Timid base 110 max (Latias / Latios / Gengar)
    189,  # Jolly base 120 max (Sneasler / Dugtrio)
]


def _canonical_sp(sp: dict[str, int]) -> dict[str, int]:
    """Normalize an SP dict to integer values in 0..32 with sum <= 66, dropping zeros."""
    out = {s: max(0, min(MAX_SP_PER_STAT, int(sp.get(s, 0)))) for s in STATS}
    excess = sum(out.values()) - MAX_TOTAL_SP
    if excess > 0:
        for s in reversed(STATS):
            if excess <= 0:
                break
            take = min(excess, out[s])
            out[s] -= take
            excess -= take
    return {s: v for s, v in out.items() if v > 0}


def _sp_tuple(sp: dict[str, int]) -> tuple[int, int, int, int, int, int]:
    return tuple(int(sp.get(s, 0)) for s in STATS)  # type: ignore[return-value]


def _format_sp_short(sp: dict[str, int]) -> str:
    labels = {"hp": "H", "atk": "A", "def": "B", "spa": "C", "spd": "D", "spe": "S"}
    parts = [f"{labels[s]}{int(sp.get(s, 0))}" for s in STATS if int(sp.get(s, 0)) > 0]
    return " ".join(parts) if parts else "0"


def _effective_base_stats(mon: PokemonSet) -> dict[str, int]:
    if mon.base_stats and all(s in mon.base_stats for s in STATS):
        return {s: int(mon.base_stats[s]) for s in STATS}
    return {s: 85 for s in STATS}


def _infer_role(mon: PokemonSet) -> str:
    """Classify a PokemonSet into 'physical', 'special', or 'wall'."""
    bs = _effective_base_stats(mon)
    tags = {t.lower() for t in mon.role_tags}
    nature_key = (mon.nature or "Hardy").strip().title()
    boosted, hindered = NATURE_MODIFIERS.get(nature_key, (None, None))

    support_count = sum(1 for m in mon.moves if normalize_id(m) in _SUPPORT_MOVES)
    if "wall" in tags or "physical_wall" in tags or "special_wall" in tags or "support" in tags:
        if support_count >= 1 or boosted in ("def", "spd"):
            return "wall"
    if support_count >= 3:
        return "wall"
    if boosted in ("def", "spd") and (
        support_count >= 1 or int(mon.sp.get("def", 0)) >= 16 or int(mon.sp.get("spd", 0)) >= 16
    ):
        return "wall"
    if boosted == "atk" or hindered == "spa":
        return "physical"
    if boosted == "spa" or hindered == "atk":
        return "special"
    if "physical" in tags or "physical_attacker" in tags:
        return "physical"
    if "special" in tags or "special_attacker" in tags:
        return "special"
    if bs["atk"] >= bs["spa"] + 10:
        return "physical"
    if bs["spa"] >= bs["atk"] + 10:
        return "special"
    if bs["hp"] + bs["def"] + bs["spd"] >= 275 and max(bs["atk"], bs["spa"]) < 100:
        return "wall"
    return "physical" if bs["atk"] >= bs["spa"] else "special"


def collect_meta_speed_targets(teams: Sequence[Team]) -> list[tuple[int, str]]:
    """Collect distinct Lv50 Speed benchmarks from a set of opponent teams."""
    seen: dict[int, str] = {}
    for team in teams:
        for mon in team.pokemon:
            if not mon.base_stats or "spe" not in mon.base_stats:
                continue
            spe_sp = int(mon.sp.get("spe", 0))
            spe_iv = int(mon.ivs.get("spe", 31))
            try:
                val = calc_lv50_stat("spe", int(mon.base_stats["spe"]), spe_sp, mon.nature, spe_iv)
            except ValueError:
                continue
            if val not in seen:
                seen[val] = mon.species
    if not seen:
        return [(v, f"tier{v}") for v in _DEFAULT_META_SPEEDS]
    return sorted(seen.items(), key=lambda kv: kv[0])


def min_sp_to_outspeed(
    base_spe: int,
    nature: str,
    target_speed: int,
    iv: int = 31,
    boost_multiplier: float = 1.0,
) -> Optional[int]:
    """Return minimal Champions SP (0..32) needed to strictly outspeed ``target_speed``."""
    for sp in range(MAX_SP_PER_STAT + 1):
        val = calc_lv50_stat("spe", base_spe, sp, nature, iv)
        eff = int(val * boost_multiplier)
        if eff > target_speed:
            return sp
    return None


def _allocate_bulk_remainder(
    base_stats: dict[str, int],
    primary: dict[str, int],
    prefer_bulk: str = "hp",
) -> dict[str, int]:
    """Allocate remaining SP (up to 66 total) cleanly across HP / Def / SpD."""
    sp = {s: int(primary.get(s, 0)) for s in STATS}
    rem = MAX_TOTAL_SP - sum(sp.values())
    if rem <= 0:
        return _canonical_sp(sp)

    # Order bulk stats according to preference and base-stat efficiency.
    # For very high HP mons (e.g. Dondozo 150, Snorlax 160), Def/SpD beats HP.
    if prefer_bulk == "def":
        order = ["def", "hp", "spd"]
    elif prefer_bulk == "spd":
        order = ["spd", "hp", "def"]
    elif prefer_bulk == "mixed":
        # Split remainder evenly between Def and SpD if HP is already high/invested
        if sp["hp"] >= 24 or base_stats["hp"] >= 120:
            order = ["def", "spd", "hp"] if base_stats["def"] <= base_stats["spd"] else ["spd", "def", "hp"]
        else:
            order = ["hp", "def", "spd"]
    else:
        order = ["def", "spd", "hp"] if base_stats["hp"] >= 125 and sp["hp"] == 0 else ["hp", "def", "spd"]

    for stat in order:
        if rem <= 0:
            break
        room = MAX_SP_PER_STAT - sp[stat]
        if room <= 0:
            continue
        add = min(rem, room)
        sp[stat] += add
        rem -= add
    return _canonical_sp(sp)


def generate_sp_candidates(
    mon: PokemonSet,
    meta_speed_targets: Optional[Sequence[tuple[int, str]]] = None,
    max_candidates: int = 7,
) -> list[tuple[dict[str, int], str]]:
    """Generate role-aware, Champions-legal candidate SP spreads for one Pokemon.

    Always returns ``(current_sp, "baseline")`` as the first entry.
    """
    bs = _effective_base_stats(mon)
    role = _infer_role(mon)
    nature_low = (mon.nature or "Hardy").strip().lower()
    is_tr = nature_low in _TRICK_ROOM_NATURES or any(
        normalize_id(m) == "trickroom" for m in mon.moves
    )
    has_speed_boost = any(normalize_id(m) in _SPEED_BOOST_MOVES for m in mon.moves)
    is_av = normalize_id(mon.item) == "assaultvest"
    spe_iv = int(mon.ivs.get("spe", 31))

    candidates: list[tuple[dict[str, int], str]] = []
    seen: set[tuple[int, int, int, int, int, int]] = set()

    def add_cand(sp_dict: dict[str, int], label: str) -> None:
        clean = _canonical_sp(sp_dict)
        if validate_sp_spread(clean):
            return
        key = _sp_tuple(clean)
        if key not in seen:
            seen.add(key)
            candidates.append((clean, label))

    # 0. Baseline always first
    add_cand(dict(mon.sp), "baseline")

    # Gather reachable meta speed-tier breakpoints (skip for Trick Room mons)
    speed_targets = list(meta_speed_targets) if meta_speed_targets else [
        (v, f"tier{v}") for v in _DEFAULT_META_SPEEDS
    ]
    speed_cands: list[tuple[int, str]] = []
    if not is_tr and bs["spe"] >= 45:
        raw_hits: list[tuple[int, str]] = []
        for target_val, target_name in speed_targets:
            req = min_sp_to_outspeed(bs["spe"], mon.nature, target_val, iv=spe_iv, boost_multiplier=1.0)
            if req is not None and 4 <= req <= 28:
                raw_hits.append((req, f"outspeed_{target_name}({target_val})"))
            if has_speed_boost:
                req_b = min_sp_to_outspeed(bs["spe"], mon.nature, target_val, iv=spe_iv, boost_multiplier=1.5)
                if req_b is not None and 4 <= req_b <= 26:
                    raw_hits.append((req_b, f"+1_outspeed_{target_name}({target_val})"))
        # Pick up to 2 well-spaced distinct breakpoints (one lower/bulky, one upper-mid)
        if raw_hits:
            raw_hits.sort(key=lambda x: x[0])
            # Deduplicate near-identical SP values (within 2 SP)
            spaced: list[tuple[int, str]] = []
            for req, lbl in raw_hits:
                if not spaced or req - spaced[-1][0] >= 4:
                    spaced.append((req, lbl))
            if len(spaced) <= 2:
                speed_cands = spaced
            else:
                speed_cands = [spaced[len(spaced) // 3], spaced[(2 * len(spaced)) // 3]]

    if role in ("physical", "special"):
        off = "atk" if role == "physical" else "spa"
        # 1. Exact meta speed-creep bulky attacker spreads
        for req_spe, lbl in speed_cands:
            add_cand(
                _allocate_bulk_remainder(bs, {off: 32, "spe": req_spe}, prefer_bulk="hp"),
                f"speed_creep:{lbl}",
            )

        # 2. Classic max-speed vs bulky-max-offense alternatives
        if not is_tr and bs["spe"] >= 70:
            add_cand({off: 32, "spe": 32, "hp": 2}, "max_offense_speed")
        add_cand(_allocate_bulk_remainder(bs, {off: 32}, prefer_bulk="hp"), "bulky_max_offense")

        # 3. Role-specific bulk splits (physical defense / special defense / setup bulk)
        if is_av:
            # Assault Vest multiplies SpD by 1.5x -> HP + Def or Offense + Def shines
            add_cand({off: 26, "hp": 24, "def": 16}, "av_phys_bulk")
            add_cand({off: 24, "hp": 32, "def": 10}, "av_hp_def")
        elif is_tr or bs["spe"] < 70:
            add_cand({off: 28, "hp": 26, "def": 12}, "bulky_off_def")
            add_cand({off: 28, "hp": 26, "spd": 12}, "bulky_off_spd")
            add_cand({off: 20, "hp": 32, "def": 14}, "tank_off_def")
            add_cand({off: 20, "hp": 32, "spd": 14}, "tank_off_spd")
        else:
            # Mid/fast sweeper: bulky offensive splits that keep high speed or setup bulk
            add_cand({off: 28, "spe": 22, "hp": 16}, "bulky_sweeper_hp")
            add_cand({off: 24, "spe": 20, "hp": 14, "def": 8}, "bulky_sweeper_def")
            add_cand({off: 24, "spe": 20, "hp": 14, "spd": 8}, "bulky_sweeper_spd")
            add_cand({off: 32, "hp": 20, "def": 14}, "slow_bulky_def")
    else:
        # Wall / Support / Bulky pivot
        if bs["hp"] >= 120:
            # Huge-HP walls benefit strongly from mixed Def/SpD rather than dumping everything in HP
            add_cand({"hp": 20, "def": 24, "spd": 22}, "high_hp_mixed_bulk")
            add_cand({"hp": 14, "def": 28, "spd": 24}, "high_hp_def_spd")
        add_cand({"hp": 32, "def": 32, "spd": 2}, "pure_phys_wall")
        add_cand({"hp": 32, "def": 2, "spd": 32}, "pure_spec_wall")
        add_cand({"hp": 32, "def": 18, "spd": 16}, "mixed_bulk_def")
        add_cand({"hp": 32, "def": 12, "spd": 22}, "mixed_bulk_spd")
        if not is_tr and speed_cands:
            req_spe, lbl = speed_cands[0]
            main_def = "def" if bs["def"] >= bs["spd"] else "spd"
            add_cand(
                _allocate_bulk_remainder(bs, {"hp": 32, "spe": min(req_spe, 16)}, prefer_bulk=main_def),
                f"wall_creep:{lbl}",
            )
        elif not is_tr:
            main_def = "def" if bs["def"] >= bs["spd"] else "spd"
            add_cand({"hp": 32, main_def: 24, "spe": 10}, "wall_speed_creep")
        # Offensive-bulk pivot option
        off = "atk" if bs["atk"] >= bs["spa"] else "spa"
        main_def = "def" if bs["def"] >= bs["spd"] else "spd"
        add_cand({"hp": 32, main_def: 20, off: 14}, "bulky_pivot_offense")

    return candidates[: max(1, int(max_candidates))]


def _generate_local_refinements(sp: dict[str, int], role: str) -> list[tuple[dict[str, int], str]]:
    """Generate 2 small ±4 SP neighbor perturbations around a winning spread."""
    cur = {s: int(sp.get(s, 0)) for s in STATS}
    neighbors: list[tuple[dict[str, int], str]] = []
    seen = {_sp_tuple(cur)}

    if role in ("physical", "special"):
        off = "atk" if role == "physical" else "spa"
        pairs = [("spe", "hp"), ("hp", "spe"), (off, "hp"), ("hp", "def"), ("hp", "spd")]
    else:
        pairs = [("def", "spd"), ("spd", "def"), ("def", "spe"), ("hp", "def")]

    for donor, receiver in pairs:
        if len(neighbors) >= 2:
            break
        if cur[donor] < 4 or cur[receiver] > MAX_SP_PER_STAT - 4:
            continue
        nxt = dict(cur)
        nxt[donor] -= 4
        nxt[receiver] += 4
        clean = _canonical_sp(nxt)
        key = _sp_tuple(clean)
        if not validate_sp_spread(clean) and key not in seen:
            seen.add(key)
            neighbors.append((clean, f"local_refine:{donor}-4/{receiver}+4"))
    return neighbors


@dataclass
class SlotTuningDiff:
    slot_index: int
    species: str
    item: str
    nature: str
    old_sp: dict[str, int]
    new_sp: dict[str, int]
    old_stats: dict[str, int]
    new_stats: dict[str, int]
    old_winrate: float
    new_winrate: float
    reason: str

    @property
    def changed(self) -> bool:
        return _sp_tuple(self.old_sp) != _sp_tuple(self.new_sp)

    @property
    def delta(self) -> float:
        return self.new_winrate - self.old_winrate

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_index": self.slot_index,
            "species": self.species,
            "item": self.item,
            "nature": self.nature,
            "changed": self.changed,
            "old_sp": dict(self.old_sp),
            "new_sp": dict(self.new_sp),
            "old_stats": dict(self.old_stats),
            "new_stats": dict(self.new_stats),
            "old_winrate": round(self.old_winrate, 4),
            "new_winrate": round(self.new_winrate, 4),
            "delta": round(self.delta, 4),
            "reason": self.reason,
        }


@dataclass
class SPTuningResult:
    original_team: Team
    tuned_team: Team
    adopted: bool
    gauntlet_before: float
    gauntlet_after: float
    gauntlet_games: int
    holdout_before: Optional[float] = None
    holdout_after: Optional[float] = None
    holdout_games: int = 0
    slot_diffs: list[SlotTuningDiff] = field(default_factory=list)
    elapsed_sec: float = 0.0

    @property
    def final_team(self) -> Team:
        return self.tuned_team if self.adopted else self.original_team

    @property
    def num_slots_changed(self) -> int:
        return sum(1 for d in self.slot_diffs if d.changed)

    def summary_lines(self) -> list[str]:
        status = "ADOPTED (採用)" if self.adopted else "KEPT BASELINE (元の配分を維持)"
        lines = [
            f"=== Stage-2 SP Tuning: {self.original_team.name} -> {status} ({self.elapsed_sec:.1f}s) ===",
            f"  Gauntlet ({self.gauntlet_games} games): {self.gauntlet_before:.1%} -> {self.gauntlet_after:.1%} ({self.gauntlet_after - self.gauntlet_before:+.1%})",
        ]
        if self.holdout_before is not None and self.holdout_after is not None:
            lines.append(
                f"  Hold-out ({self.holdout_games} games): {self.holdout_before:.1%} -> {self.holdout_after:.1%} ({self.holdout_after - self.holdout_before:+.1%})"
            )
        for d in self.slot_diffs:
            mark = "*" if d.changed else " "
            lines.append(
                f"  {mark} [{d.slot_index + 1}] {d.species} ({d.nature}): "
                f"{_format_sp_short(d.old_sp)} -> {_format_sp_short(d.new_sp)} "
                f"[{d.reason}, {d.delta:+.1%}]"
            )
        return lines

    def to_dict(self) -> dict[str, Any]:
        return {
            "team_name": self.original_team.name,
            "adopted": self.adopted,
            "num_slots_changed": self.num_slots_changed,
            "gauntlet_before": round(self.gauntlet_before, 4),
            "gauntlet_after": round(self.gauntlet_after, 4),
            "gauntlet_games": self.gauntlet_games,
            "holdout_before": round(self.holdout_before, 4) if self.holdout_before is not None else None,
            "holdout_after": round(self.holdout_after, 4) if self.holdout_after is not None else None,
            "holdout_games": self.holdout_games,
            "elapsed_sec": round(self.elapsed_sec, 2),
            "slot_diffs": [d.to_dict() for d in self.slot_diffs],
            "final_team": self.final_team.to_dict(),
            "final_paste": self.final_team.to_showdown_paste(),
            "summary_lines": self.summary_lines(),
        }


class SPOptimizer:
    """Coordinate-ascent Champions SP optimizer with Common Random Numbers & Hold-out gate."""

    def __init__(
        self,
        bridge: Optional[ShowdownBridge],
        agent_factory: Optional[Callable[[], BattleAgent]] = None,
        meta_sets: Optional[Sequence[PokemonSet]] = None,
        games_per_opponent: int = 2,
        max_candidates_per_slot: int = 7,
        min_improvement: float = 0.015,
        refine_winners: bool = True,
        num_workers: int = 4,
        seed: int = 42,
        matchup_evaluator: Optional[MatchupEvalFn] = None,
    ) -> None:
        self.bridge = bridge
        if agent_factory is None:
            meta_copy = list(meta_sets) if meta_sets else []
            agent_factory = lambda: TacticalSearchAgent(meta_sets=meta_copy)  # noqa: E731
        self.agent_factory = agent_factory
        self.games_per_opponent = max(2, int(games_per_opponent))
        self.max_candidates_per_slot = max(2, int(max_candidates_per_slot))
        self.min_improvement = max(0.0, float(min_improvement))
        self.refine_winners = bool(refine_winners)
        self.num_workers = max(1, int(num_workers))
        self.seed = int(seed)
        self.matchup_evaluator = matchup_evaluator
        self._packed_cache: dict[str, str] = {}

    def _packed(self, team: Team) -> str:
        assert self.bridge is not None
        paste = team.to_showdown_paste()
        if paste not in self._packed_cache:
            self._packed_cache[paste] = self.bridge.pack_team(team)
        return self._packed_cache[paste]

    def _eval_against(
        self,
        team: Team,
        opponents: Sequence[Team],
        n_games: int,
        base_seed: int,
    ) -> tuple[float, int]:
        """Evaluate ``team`` against ``opponents`` using fixed seeds (CRN)."""
        if not opponents:
            return 0.0, 0
        team_packed = self._packed(team) if self.matchup_evaluator is None and self.bridge is not None else None
        wins = 0.0
        total_games = 0
        for idx, opp in enumerate(opponents):
            opp_seed = base_seed + idx * 1009
            if self.matchup_evaluator is not None:
                stats = self.matchup_evaluator(team, opp, opp_seed)
            else:
                if self.bridge is None:
                    raise RuntimeError("ShowdownBridge is required when matchup_evaluator is not provided.")
                stats = evaluate_matchup(
                    bridge=self.bridge,
                    team1=team,
                    team2=opp,
                    agent1_factory=self.agent_factory,
                    agent2_factory=self.agent_factory,
                    n_games=n_games,
                    num_workers=self.num_workers,
                    swap_sides=True,
                    base_seed=opp_seed,
                    team1_packed=team_packed,
                    team2_packed=self._packed(opp),
                )
            g = stats.p1_wins + stats.p2_wins + stats.ties
            wins += stats.p1_wins + 0.5 * stats.ties
            total_games += g
        return (wins / total_games if total_games > 0 else 0.0), total_games

    def tune_team(
        self,
        team: Team,
        gauntlet_opponents: Sequence[Team],
        holdout_opponents: Optional[Sequence[Team]] = None,
        holdout_before_winrate: Optional[float] = None,
        holdout_games_per_opponent: int = 2,
        passes: int = 1,
        verbose: bool = True,
    ) -> SPTuningResult:
        """Optimize SP spreads slot-by-slot against ``gauntlet_opponents``.

        If ``holdout_opponents`` are provided, verifies the tuned team on the
        unseen hold-out set and only adopts it when ``holdout_after >= holdout_before``.
        """
        t0 = time.time()
        original = copy.deepcopy(team)
        current = copy.deepcopy(team)

        speed_targets = collect_meta_speed_targets(gauntlet_opponents)
        gauntlet_seed = self.seed + 50501

        baseline_wr, gauntlet_games = self._eval_against(
            current, gauntlet_opponents, self.games_per_opponent, gauntlet_seed
        )
        cur_wr = baseline_wr

        if verbose:
            print(
                f"[SP Tuner] Start '{current.name}': gauntlet baseline={baseline_wr:.1%} "
                f"({gauntlet_games} games vs {len(gauntlet_opponents)} opponents)"
            )

        best_reasons: list[str] = ["kept_baseline"] * len(current.pokemon)
        slot_before_wr: list[float] = [baseline_wr] * len(current.pokemon)
        slot_after_wr: list[float] = [baseline_wr] * len(current.pokemon)

        for pass_idx in range(max(1, int(passes))):
            any_improved = False
            for slot_idx in range(len(current.pokemon)):
                mon = current.pokemon[slot_idx]
                role = _infer_role(mon)
                cands = generate_sp_candidates(
                    mon,
                    meta_speed_targets=speed_targets,
                    max_candidates=self.max_candidates_per_slot,
                )
                slot_before_wr[slot_idx] = cur_wr
                best_sp = dict(mon.sp)
                best_wr = cur_wr
                best_reason = best_reasons[slot_idx]

                # Candidate 0 is baseline (already evaluated as cur_wr under identical CRN seeds)
                for cand_sp, cand_label in cands[1:]:
                    trial = copy.deepcopy(current)
                    trial.pokemon[slot_idx].sp = dict(cand_sp)
                    wr, _ = self._eval_against(
                        trial, gauntlet_opponents, self.games_per_opponent, gauntlet_seed
                    )
                    if wr >= best_wr + self.min_improvement:
                        best_wr = wr
                        best_sp = dict(cand_sp)
                        best_reason = cand_label

                # Optional local ±4 refinement around a winning non-baseline spread
                if self.refine_winners and _sp_tuple(best_sp) != _sp_tuple(mon.sp):
                    for ref_sp, ref_label in _generate_local_refinements(best_sp, role):
                        trial = copy.deepcopy(current)
                        trial.pokemon[slot_idx].sp = dict(ref_sp)
                        wr, _ = self._eval_against(
                            trial, gauntlet_opponents, self.games_per_opponent, gauntlet_seed
                        )
                        if wr >= best_wr + (self.min_improvement * 0.5):
                            best_wr = wr
                            best_sp = dict(ref_sp)
                            best_reason = f"{best_reason}+{ref_label}"

                if _sp_tuple(best_sp) != _sp_tuple(mon.sp):
                    old_str = _format_sp_short(mon.sp)
                    current.pokemon[slot_idx].sp = dict(best_sp)
                    cur_wr = best_wr
                    best_reasons[slot_idx] = best_reason
                    any_improved = True
                    if verbose:
                        print(
                            f"  [pass {pass_idx + 1} slot {slot_idx + 1}] {mon.species}: "
                            f"{old_str} -> {_format_sp_short(best_sp)} "
                            f"({slot_before_wr[slot_idx]:.1%} -> {cur_wr:.1%}, {best_reason})"
                        )
                slot_after_wr[slot_idx] = cur_wr
            if not any_improved:
                break

        # Build per-slot diffs with exact Lv50 stats
        diffs: list[SlotTuningDiff] = []
        for idx, (orig_mon, tuned_mon) in enumerate(zip(original.pokemon, current.pokemon)):
            bs = _effective_base_stats(orig_mon)
            old_stats = calc_lv50_stats(bs, orig_mon.sp, orig_mon.nature, orig_mon.ivs)
            new_stats = calc_lv50_stats(bs, tuned_mon.sp, tuned_mon.nature, tuned_mon.ivs)
            diffs.append(
                SlotTuningDiff(
                    slot_index=idx,
                    species=orig_mon.species,
                    item=orig_mon.item,
                    nature=orig_mon.nature,
                    old_sp=dict(orig_mon.sp),
                    new_sp=dict(tuned_mon.sp),
                    old_stats=old_stats,
                    new_stats=new_stats,
                    old_winrate=slot_before_wr[idx],
                    new_winrate=slot_after_wr[idx],
                    reason=best_reasons[idx],
                )
            )

        any_changed = any(d.changed for d in diffs)
        holdout_before = holdout_before_winrate
        holdout_after: Optional[float] = None
        holdout_games = 0
        adopted = False

        if any_changed:
            if holdout_opponents:
                # Always evaluate original and tuned under identical CRN holdout seeds
                # so adoption decisions are never distorted by seed mismatch.
                holdout_seed = self.seed + 90901
                holdout_before, holdout_games = self._eval_against(
                    original, holdout_opponents, holdout_games_per_opponent, holdout_seed
                )
                holdout_after, holdout_games = self._eval_against(
                    current, holdout_opponents, holdout_games_per_opponent, holdout_seed
                )
                # Adopt only if unseen hold-out performance is preserved or improved
                adopted = holdout_after >= holdout_before
            else:
                adopted = cur_wr > baseline_wr

        elapsed = time.time() - t0
        result = SPTuningResult(
            original_team=original,
            tuned_team=current,
            adopted=adopted,
            gauntlet_before=baseline_wr,
            gauntlet_after=cur_wr,
            gauntlet_games=gauntlet_games,
            holdout_before=holdout_before,
            holdout_after=holdout_after,
            holdout_games=holdout_games,
            slot_diffs=diffs,
            elapsed_sec=elapsed,
        )
        if verbose:
            for line in result.summary_lines():
                print(line)
        return result


def build_gauntlet(
    league: Any,
    target_team: Team,
    nemesis_team: Optional[Team] = None,
    size: int = 12,
) -> list[Team]:
    """Assemble a strong, diverse opponent gauntlet from a RankedLeague (+ optional Nemesis)."""
    gauntlet: list[Team] = []
    seen_names: set[str] = {target_team.name}
    if nemesis_team is not None:
        gauntlet.append(nemesis_team)
        seen_names.add(nemesis_team.name)

    # Pull top Elo teams + stratified coverage from the league
    lb = league.leaderboard(top_k=max(size * 2, 24))
    for entry in lb:
        if len(gauntlet) >= size:
            break
        if entry.team.name in seen_names:
            continue
        gauntlet.append(entry.team)
        seen_names.add(entry.team.name)
    return gauntlet

