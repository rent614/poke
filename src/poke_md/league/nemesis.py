"""Adversarial Nemesis / minimax hole-finder for Regulation M-D teams.

Given a target team, :class:`NemesisFinder` inspects its defensive type chart and
greedily assembles a legal 6-Pokemon "Nemesis" counter team from the candidate pool
using a submodular (probabilistic) set-cover objective, so that every member of the
target team is threatened by at least one Nemesis member.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

from poke_md.agents.belief import MOVE_DEX, MoveInfo, lookup_move_info
from poke_md.mechanics.team import PokemonSet, Team, base_species
from poke_md.mechanics.type_chart import TYPES, type_effectiveness
from poke_md.showdown.protocol import normalize_id

if TYPE_CHECKING:
    from poke_md.agents.base import BattleAgent
    from poke_md.showdown.bridge import ShowdownBridge

# ---------------------------------------------------------------------------
# Move metadata (supplements belief.MOVE_DEX for moves seen in the full-dex pool)
# ---------------------------------------------------------------------------
_EXTRA_RAW_MOVES: list[tuple[str, str, str, int, float]] = [
    ("Aerial Ace", "Flying", "Physical", 60, 1.0),
    ("Alluring Voice", "Fairy", "Special", 80, 1.0),
    ("Ancient Power", "Rock", "Special", 60, 1.0),
    ("Apple Acid", "Grass", "Special", 80, 1.0),
    ("Aqua Tail", "Water", "Physical", 90, 0.9),
    ("Armor Cannon", "Fire", "Special", 120, 1.0),
    ("Aura Wheel", "Electric", "Physical", 110, 1.0),
    ("Beak Blast", "Flying", "Physical", 100, 1.0),
    ("Belly Drum", "Normal", "Status", 0, 1.0),
    ("Boomburst", "Normal", "Special", 140, 1.0),
    ("Bullet Seed", "Grass", "Physical", 75, 1.0),
    ("Coil", "Poison", "Status", 0, 1.0),
    ("Darkest Lariat", "Dark", "Physical", 85, 1.0),
    ("Destiny Bond", "Ghost", "Status", 0, 1.0),
    ("Double-Edge", "Normal", "Physical", 120, 1.0),
    ("Dual Wingbeat", "Flying", "Physical", 80, 0.9),
    ("Electroweb", "Electric", "Special", 55, 0.95),
    ("Eruption", "Fire", "Special", 150, 1.0),
    ("Extrasensory", "Psychic", "Special", 80, 1.0),
    ("Facade", "Normal", "Physical", 70, 1.0),
    ("Feint", "Normal", "Physical", 30, 1.0),
    ("Gigaton Hammer", "Steel", "Physical", 160, 1.0),
    ("Glaive Rush", "Dragon", "Physical", 120, 1.0),
    ("Grass Knot", "Grass", "Special", 80, 1.0),
    ("Grav Apple", "Grass", "Physical", 80, 1.0),
    ("Gyro Ball", "Steel", "Physical", 80, 1.0),
    ("Haze", "Ice", "Status", 0, 1.0),
    ("Head Smash", "Rock", "Physical", 150, 0.8),
    ("Headlong Rush", "Ground", "Physical", 120, 1.0),
    ("High Jump Kick", "Fighting", "Physical", 130, 0.9),
    ("Hyper Beam", "Normal", "Special", 150, 0.9),
    ("Ice Hammer", "Ice", "Physical", 100, 0.9),
    ("Icicle Spear", "Ice", "Physical", 75, 1.0),
    ("Icy Wind", "Ice", "Special", 55, 0.95),
    ("Leaf Blade", "Grass", "Physical", 90, 1.0),
    ("Light of Ruin", "Fairy", "Special", 140, 0.9),
    ("Lunge", "Bug", "Physical", 80, 1.0),
    ("Mega Kick", "Normal", "Physical", 120, 0.75),
    ("Megahorn", "Bug", "Physical", 120, 0.85),
    ("Meteor Assault", "Fighting", "Physical", 150, 1.0),
    ("Meteor Mash", "Steel", "Physical", 90, 0.9),
    ("Moonlight", "Fairy", "Status", 0, 1.0),
    ("Mountain Gale", "Ice", "Physical", 100, 0.85),
    ("Muddy Water", "Water", "Special", 90, 0.85),
    ("Night Daze", "Dark", "Special", 85, 0.95),
    ("Pain Split", "Normal", "Status", 0, 1.0),
    ("Petal Blizzard", "Grass", "Physical", 90, 1.0),
    ("Poison Jab", "Poison", "Physical", 80, 1.0),
    ("Pollen Puff", "Bug", "Special", 90, 1.0),
    ("Population Bomb", "Normal", "Physical", 100, 0.9),
    ("Power Whip", "Grass", "Physical", 120, 0.85),
    ("Psychic Fangs", "Psychic", "Physical", 85, 1.0),
    ("Psyshield Bash", "Psychic", "Physical", 70, 0.9),
    ("Raging Fury", "Fire", "Physical", 120, 1.0),
    ("Round", "Normal", "Special", 60, 1.0),
    ("Seed Bomb", "Grass", "Physical", 80, 1.0),
    ("Shell Smash", "Normal", "Status", 0, 1.0),
    ("Skitter Smack", "Bug", "Physical", 70, 0.9),
    ("Stored Power", "Psychic", "Special", 60, 1.0),
    ("Supercell Slam", "Electric", "Physical", 100, 0.95),
    ("Superpower", "Fighting", "Physical", 120, 1.0),
    ("Thief", "Dark", "Physical", 60, 1.0),
    ("Throat Chop", "Dark", "Physical", 80, 1.0),
    ("Tidy Up", "Normal", "Status", 0, 1.0),
    ("Transform", "Normal", "Status", 0, 1.0),
    ("Tri Attack", "Normal", "Special", 80, 1.0),
    ("Upper Hand", "Fighting", "Physical", 65, 1.0),
    ("Volt Tackle", "Electric", "Physical", 120, 1.0),
    ("Water Spout", "Water", "Special", 150, 1.0),
    ("Zen Headbutt", "Psychic", "Physical", 80, 0.9),
]
_EXTRA_MOVES: dict[str, MoveInfo] = {
    normalize_id(m[0]): MoveInfo(name=m[0], move_type=m[1], category=m[2], base_power=m[3], accuracy=m[4])
    for m in _EXTRA_RAW_MOVES
}


def move_info(move: str) -> MoveInfo:
    """Look up move metadata (belief.MOVE_DEX first, then the full-dex supplement)."""
    key = normalize_id(move)
    if key in MOVE_DEX:
        return MOVE_DEX[key]
    if key in _EXTRA_MOVES:
        return _EXTRA_MOVES[key]
    return lookup_move_info(move)


def is_status_move(move: str) -> bool:
    return move_info(move).category == "Status" or move_info(move).base_power <= 0


# ---------------------------------------------------------------------------
# Shared Reg M-D legality helpers
# ---------------------------------------------------------------------------
def species_key(species: str) -> str:
    return normalize_id(base_species(species))


def can_add(chosen: Sequence[PokemonSet], cand: PokemonSet, max_megas: int = 1) -> bool:
    """True if ``cand`` respects Species/Item clauses and the Mega cap w.r.t. ``chosen``."""
    sk = species_key(cand.species)
    ik = normalize_id(cand.item or "")
    if not ik:
        return False
    for ex in chosen:
        if species_key(ex.species) == sk or normalize_id(ex.item or "") == ik:
            return False
    if cand.is_mega_stone_holder() and sum(1 for m in chosen if m.is_mega_stone_holder()) >= max_megas:
        return False
    return True


# ---------------------------------------------------------------------------
# Damage-ish scoring
# ---------------------------------------------------------------------------
_GROUND_IMMUNE_ABILITIES = {"levitate", "eartheater"}


def _stat(p: PokemonSet, stat: str) -> float:
    """Approximate Lv50 stat (31 IVs, neutral nature; 1 SP ~= 1 stat point)."""
    base = float((p.base_stats or {}).get(stat, 80))
    sp = float((p.sp or {}).get(stat, 0))
    if stat == "hp":
        return base + 75.0 + sp
    return base + 20.0 + sp


def _types(p: PokemonSet) -> list[str]:
    return [t for t in (p.types or []) if t in TYPES] or ["Normal"]


def _eff(move_type: str, target: PokemonSet) -> float:
    try:
        eff = type_effectiveness(move_type, _types(target), target.ability)
    except ValueError:
        return 1.0
    if move_type == "Ground" and normalize_id(target.item or "") == "airballoon":
        return 0.0
    return eff


def _damaging_moves(p: PokemonSet) -> list[MoveInfo]:
    return [mi for mi in (move_info(m) for m in p.moves if m) if mi.category != "Status" and mi.base_power > 0]


def _attack_score(attacker: PokemonSet, defender: PokemonSet) -> float:
    """Best single-hit damage estimate (fraction of defender HP, Lv50 formula) of attacker vs defender."""
    best = 0.0
    atk_types = set(_types(attacker))
    item = normalize_id(attacker.item or "")
    for mi in _damaging_moves(attacker):
        phys = mi.category == "Physical"
        a = _stat(attacker, "atk" if phys else "spa")
        d = _stat(defender, "def" if phys else "spd")
        stab = 1.5 if mi.move_type in atk_types else 1.0
        if normalize_id(attacker.ability or "") == "adaptability" and stab > 1.0:
            stab = 2.0
        boost = 1.0
        if item in ("choiceband",) and phys or item in ("choicespecs",) and not phys:
            boost = 1.5
        elif item == "lifeorb":
            boost = 1.3
        ability = normalize_id(attacker.ability or "")
        if ability in ("hugepower", "purepower") and phys:
            boost *= 2.0
        elif ability in ("slowstart", "truant"):
            boost *= 0.5
        base_dmg = 22.0 * mi.base_power * a / d / 50.0 + 2.0
        dmg = base_dmg * min(1.0, mi.accuracy) * stab * boost * _eff(mi.move_type, defender)
        best = max(best, dmg / _stat(defender, "hp"))
    return best


def _counter_score(cand: PokemonSet, target: PokemonSet) -> tuple[float, float, float]:
    """Return (counter, offense, walling) of ``cand`` vs ``target``, each in [0, 1]."""
    off_raw = _attack_score(cand, target)
    taken_raw = _attack_score(target, cand)
    offense = min(1.0, off_raw)  # 1.0 ~= OHKO
    walling = max(0.0, 1.0 - min(1.0, taken_raw))
    speed_bonus = 0.08 if _stat(cand, "spe") > _stat(target, "spe") else 0.0
    counter = min(1.0, offense * (0.45 + 0.55 * walling + speed_bonus))
    return counter, offense, walling


# ---------------------------------------------------------------------------
# Report dataclass
# ---------------------------------------------------------------------------
@dataclass
class WeaknessReport:
    team_name: str
    unresisted_attack_types: list[str]
    top_threat_species: list[tuple[str, float]]
    nemesis_team: Team
    nemesis_winrate: Optional[float] = None
    summary_lines: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "team_name": self.team_name,
            "unresisted_attack_types": list(self.unresisted_attack_types),
            "top_threat_species": [[s, round(float(v), 4)] for s, v in self.top_threat_species],
            "nemesis_team": self.nemesis_team.to_dict(),
            "nemesis_team_paste": self.nemesis_team.to_showdown_paste(),
            "nemesis_winrate": None if self.nemesis_winrate is None else round(float(self.nemesis_winrate), 4),
            "summary_lines": list(self.summary_lines),
        }


# ---------------------------------------------------------------------------
# Nemesis finder
# ---------------------------------------------------------------------------
class NemesisFinder:
    def __init__(self, candidate_sets: Sequence[PokemonSet], seed: int = 42) -> None:
        self.candidate_sets: list[PokemonSet] = [
            c for c in candidate_sets if c.species and (c.item or "").strip() and not c.validate()
        ]
        if not self.candidate_sets:
            raise ValueError("NemesisFinder needs at least one valid candidate set")
        self.seed = seed
        self._rng = random.Random(seed)

    # ------------------------------------------------------------ type chart
    def analyze_weaknesses(self, team: Team) -> tuple[list[str], list[str]]:
        mons = list(team.pokemon)
        lines: list[str] = []
        unresisted: list[str] = []
        for atk in TYPES:
            effs = [_eff(atk, m) for m in mons]
            se = sum(1 for e in effs if e >= 2.0)
            res = sum(1 for e in effs if e < 1.0)
            if (se >= 3 and res == 0) or (se >= 4 and res <= 1):
                unresisted.append(atk)
                lines.append(f"[穴/Hole] {atk}: 抜群 {se} 体・半減以下 {res} 体 (SE on {se}, resisted by {res})")
        if not unresisted:
            lines.append("[OK] 3体以上に一貫する攻撃タイプなし (no attacking type sweeps the team)")

        # Physical / special balance (offense and defense)
        phys = sum(1 for m in mons for mi in _damaging_moves(m) if mi.category == "Physical")
        spec = sum(1 for m in mons for mi in _damaging_moves(m) if mi.category == "Special")
        total = phys + spec
        if total:
            ratio = phys / total
            if ratio >= 0.75:
                lines.append(f"[偏り/Imbalance] 攻撃技が物理偏重 ({phys}/{total} physical) — 物理受け(Intimidate/Will-O-Wisp)に弱い")
            elif ratio <= 0.25:
                lines.append(f"[偏り/Imbalance] 攻撃技が特殊偏重 ({spec}/{total} special) — 特殊受け(Assault Vest/特防型)に弱い")
        dsum = sum(_stat(m, "def") for m in mons)
        sdsum = sum(_stat(m, "spd") for m in mons)
        if dsum > sdsum * 1.2:
            lines.append("[耐久/Bulk] 特殊耐久が薄い (team is notably weaker on the special side)")
        elif sdsum > dsum * 1.2:
            lines.append("[耐久/Bulk] 物理耐久が薄い (team is notably weaker on the physical side)")

        # Ground immunity
        if not any(_eff("Ground", m) == 0.0 for m in mons):
            lines.append("[地面/Ground] 地面技の無効枠なし (no Flying/Levitate/Earth Eater/Air Balloon)")
        # Fairy / Steel answers
        fairy_resist = any(_eff("Fairy", m) < 1.0 for m in mons)
        fairy_hit = any(mi.move_type in ("Poison", "Steel") for m in mons for mi in _damaging_moves(m))
        if not fairy_resist or not fairy_hit:
            lines.append(
                f"[フェアリー/Fairy] 回答不足 (resist={'yes' if fairy_resist else 'no'}, SE hit={'yes' if fairy_hit else 'no'})"
            )
        steel_hit = any(mi.move_type in ("Fire", "Fighting", "Ground") for m in mons for mi in _damaging_moves(m))
        if not steel_hit:
            lines.append("[鋼/Steel] 鋼への抜群打点 (Fire/Fighting/Ground) なし")
        # Stealth Rock
        sr_weak = [
            m.species for m in mons
            if _eff("Rock", m) >= 2.0 and normalize_id(m.ability or "") != "magicguard"
        ]
        if len(sr_weak) >= 2:
            lines.append(f"[ステロ/Stealth Rock] 岩弱点 {len(sr_weak)} 体: {', '.join(sr_weak)}")
        return unresisted, lines

    # ---------------------------------------------------------- nemesis build
    def _score_matrix(self, team: Team) -> list[list[float]]:
        return [[_counter_score(c, t)[0] for t in team.pokemon] for c in self.candidate_sets]

    def build_nemesis(self, team: Team, name: Optional[str] = None) -> WeaknessReport:
        unresisted, diag = self.analyze_weaknesses(team)
        targets = list(team.pokemon)
        target_keys = {species_key(t.species) for t in targets}
        matrix = self._score_matrix(team)
        n_t = max(1, len(targets))

        # Hole-exploitation bonus: candidate STAB attacks in an unresisted type
        hole_bonus: list[float] = []
        for c in self.candidate_sets:
            move_types = {mi.move_type for mi in _damaging_moves(c)}
            stab_holes = set(_types(c)) & move_types & set(unresisted)
            hole_bonus.append(0.06 * len(stab_holes) + 0.02 * len(move_types & set(unresisted)))

        # Individual threat ranking (top threats)
        indiv = sorted(
            ((sum(row) / n_t + hole_bonus[i], i) for i, row in enumerate(matrix)),
            reverse=True,
        )
        top_threats: list[tuple[str, float]] = []
        seen_sp: set[str] = set()
        for score, i in indiv:
            c = self.candidate_sets[i]
            sk = species_key(c.species)
            if sk in seen_sp or sk in target_keys:
                continue
            seen_sp.add(sk)
            label = c.set_id or f"{c.species} @ {c.item}"
            top_threats.append((label, round(score, 4)))
            if len(top_threats) >= 8:
                break

        # Greedy submodular probabilistic set cover:
        #   F(S) = sum_t [1 - prod_{c in S} (1 - counter(c, t))]
        uncovered = [1.0] * len(targets)
        chosen: list[PokemonSet] = []
        chosen_idx: list[int] = []
        noise = [self._rng.random() * 1e-4 for _ in self.candidate_sets]
        while len(chosen) < 6:
            best_i, best_gain = -1, -1.0
            for i, c in enumerate(self.candidate_sets):
                if i in chosen_idx or not can_add(chosen, c):
                    continue
                gain = sum(u * matrix[i][j] for j, u in enumerate(uncovered))
                gain += hole_bonus[i] * (sum(uncovered) / n_t) + noise[i]
                if gain > best_gain:
                    best_gain, best_i = gain, i
            if best_i < 0:
                break
            chosen_idx.append(best_i)
            chosen.append(copy.deepcopy(self.candidate_sets[best_i]))
            for j in range(len(targets)):
                uncovered[j] *= 1.0 - matrix[best_i][j]

        nemesis = Team(
            name=name or f"Nemesis of {team.name}",
            pokemon=chosen,
            archetype="nemesis_counter",
            notes=f"Submodular set-cover counter team vs '{team.name}'",
        )
        errors = nemesis.validate_reg_md()
        if errors:
            raise RuntimeError(f"Failed to build a legal Nemesis team: {errors}")

        summary = [f"=== Nemesis report: {team.name} ==="]
        summary.extend(diag)
        summary.append(
            "[脅威/Top threats] " + ", ".join(f"{s} ({v:.2f})" for s, v in top_threats[:5])
        )
        for j, t in enumerate(targets):
            best = max(chosen_idx, key=lambda i: matrix[i][j])
            summary.append(
                f"  {t.species}: 対策 {self.candidate_sets[best].species} "
                f"(counter {matrix[best][j]:.2f}, 残存カバー率 residual {uncovered[j]:.2f})"
            )
        summary.append("[Nemesis] " + " / ".join(f"{p.species} @ {p.item}" for p in chosen))
        return WeaknessReport(
            team_name=team.name,
            unresisted_attack_types=unresisted,
            top_threat_species=top_threats,
            nemesis_team=nemesis,
            summary_lines=summary,
        )

    # -------------------------------------------------------------- evaluate
    def evaluate_against_nemesis(
        self,
        team: Team,
        bridge: Optional[ShowdownBridge],
        agent_factory: Callable[[], BattleAgent],
        n_games: int = 6,
        num_workers: int = 4,
        seed: int = 42,
        matchup_evaluator: Optional[Callable[[Team, Team, int], Any]] = None,
    ) -> WeaknessReport:
        report = self.build_nemesis(team)
        if matchup_evaluator is not None:
            stats = matchup_evaluator(team, report.nemesis_team, seed)
        else:
            if bridge is None:
                raise ValueError("bridge is required when matchup_evaluator is not provided")
            from poke_md.eval.runner import evaluate_matchup

            stats = evaluate_matchup(
                bridge, team, report.nemesis_team, agent_factory, agent_factory,
                n_games=n_games, num_workers=num_workers, base_seed=seed,
            )
        wr = float(getattr(stats, "p1_winrate", stats))
        report.nemesis_winrate = wr
        verdict = "堅牢 (robust)" if wr >= 0.5 else "穴あり (exploitable)"
        report.summary_lines.append(f"[勝率/Winrate] {team.name} vs Nemesis: {wr:.1%} — {verdict}")
        return report
