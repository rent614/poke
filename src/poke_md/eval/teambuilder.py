"""Evolutionary teambuilder for Pokemon Champions Regulation M-D Singles."""

from __future__ import annotations

import copy
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from poke_md.agents.base import BattleAgent
from poke_md.agents.belief import lookup_move_info
from poke_md.agents.heuristic_agent import HeuristicAgent
from poke_md.eval.runner import MatchupStats, evaluate_matchup
from poke_md.mechanics.sp import MAX_SP_PER_STAT, MAX_TOTAL_SP, STATS
from poke_md.mechanics.team import PokemonSet, Team
from poke_md.showdown.bridge import ShowdownBridge
from poke_md.showdown.protocol import normalize_id


def _base_species_key(species: str) -> str:
    return normalize_id(species.split("-")[0])


_EXTRA_STATUS_MOVES = frozenset(
    {
        "stealthrock", "spikes", "toxicspikes", "stickyweb", "defog", "haze",
        "recover", "roost", "slackoff", "softboiled", "rest", "wish", "moonlight",
        "morningsun", "synthesis", "shoreup", "milkdrink", "strengthsap", "painsplit",
        "swordsdance", "dragondance", "nastyplot", "calmmind", "quiverdance", "bulkup",
        "irondefense", "agility", "coil", "shellsmash", "bellydrum", "curse", "workup",
        "willowisp", "thunderwave", "toxic", "spore", "yawn", "glare", "taunt", "encore",
        "trick", "switcheroo", "partingshot", "whirlwind", "roar", "substitute", "protect",
        "reflect", "lightscreen", "auroraveil", "tailwind", "trickroom", "leechseed",
        "sleeptalk", "destinybond", "teleport", "chillyreception", "batonpass", "tidyup",
    }
)


def _is_status_move(move_name: str) -> bool:
    key = normalize_id(move_name)
    if key in _EXTRA_STATUS_MOVES:
        return True
    return lookup_move_info(move_name).category == "Status"


def _is_mega_stone_name(item: str) -> bool:
    low = item.strip().lower()
    if not low or low == "eviolite":
        return False
    return low.endswith("ite") or low.endswith("ite x") or low.endswith("ite y") or low.endswith("ite z")


_CHOICE_ITEMS = frozenset({"choiceband", "choicespecs", "choicescarf"})
_CHOICE_ALLOWED_STATUS = frozenset({"trick", "switcheroo"})
# Trick / Switcheroo only make sense when the held item is worth handing to the opponent.
_TRICK_MOVES = frozenset({"trick", "switcheroo"})
_TRICK_ITEMS = frozenset({
    "choiceband", "choicespecs", "choicescarf", "flameorb", "toxicorb",
    "blacksludge", "stickybarb", "laggingtail", "ironball",
})


def _is_choice_item(item: str) -> bool:
    return normalize_id(item) in _CHOICE_ITEMS


def _is_bad_move_for_choice(move_name: str) -> bool:
    if not _is_status_move(move_name):
        return False
    return normalize_id(move_name) not in _CHOICE_ALLOWED_STATUS


@dataclass
class EvaluatedTeam:
    """A candidate Regulation M-D team scored against the meta benchmark pool."""

    team: Team
    winrate: float
    min_matchup_winrate: float
    fitness: float
    details: dict[str, MatchupStats] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "team": self.team.to_dict(),
            "winrate": round(self.winrate, 4),
            "min_matchup_winrate": round(self.min_matchup_winrate, 4),
            "fitness": round(self.fitness, 4),
            "details": {k: v.to_dict() for k, v in self.details.items()},
        }


MatchupEvalFn = Callable[[Team, Team, int], MatchupStats]


class EvolutionaryTeamBuilder:
    """Optimizes 6-Pokemon Regulation M-D teams (composition + Champions SP spreads) against a meta pool."""

    def __init__(
        self,
        bridge: Optional[ShowdownBridge],
        candidate_sets: Sequence[PokemonSet],
        benchmark_teams: Sequence[Team],
        agent_factory: Optional[Callable[[], BattleAgent]] = None,
        population_size: int = 12,
        games_per_benchmark: int = 4,
        num_workers: int = 4,
        seed: int = 42,
        elite_count: int = 3,
        mutation_rate: float = 0.4,
        mutate_sp: bool = True,
        mutate_moves: bool = True,
        mutate_item: bool = True,
        mutate_nature: bool = True,
        species_pools: Optional[dict[str, dict[str, Any]]] = None,
        max_megas_per_team: int = 1,
        sampling_mode: str = "ucb",
        ucb_c: float = 0.45,
        freerider_penalty: float = 0.04,
        seed_from_benchmarks: bool = True,
        matchup_evaluator: Optional[MatchupEvalFn] = None,
    ) -> None:
        self.bridge = bridge
        self.candidate_sets = list(candidate_sets)
        self.benchmark_teams = list(benchmark_teams)
        self.population_size = max(2, population_size)
        self.games_per_benchmark = max(1, games_per_benchmark)
        self.num_workers = max(1, num_workers)
        self.seed = seed
        self.elite_count = max(1, min(elite_count, self.population_size // 2))
        self.mutation_rate = mutation_rate
        self.mutate_sp = mutate_sp
        self.mutate_moves = mutate_moves
        self.mutate_item = mutate_item
        self.mutate_nature = mutate_nature
        self.species_pools: dict[str, dict[str, Any]] = {
            normalize_id(k): v for k, v in (species_pools or {}).items()
        }
        self.max_megas_per_team = max_megas_per_team
        self.sampling_mode = sampling_mode
        self.ucb_c = ucb_c
        self.freerider_penalty = freerider_penalty
        self.seed_from_benchmarks = seed_from_benchmarks
        self._rng = random.Random(seed)
        self._matchup_evaluator = matchup_evaluator

        if agent_factory is not None:
            self.agent_factory = agent_factory
        else:
            meta_copy = list(self.candidate_sets)
            self.agent_factory = lambda: HeuristicAgent(meta_sets=meta_copy)

        self._benchmark_packed: dict[str, str] = {}
        self.history: list[dict[str, Any]] = []
        self.total_set_trials: int = 0
        self.set_stats: dict[str, dict[str, Any]] = {}
        for idx, c in enumerate(self.candidate_sets):
            sid = c.set_id or f"{normalize_id(c.species)}_{idx}"
            if not c.set_id:
                c.set_id = sid
            self.set_stats[sid] = {
                "set_id": sid,
                "species": c.species,
                "item": c.item,
                "trials": 0,
                "total_fitness": 0.0,
                "is_curated": bool(getattr(c, "is_curated", False)),
            }

    # ------------------------------------------------------------------
    # Team sampling, crossover, mutation (respecting Reg M-D rules)
    # ------------------------------------------------------------------
    def _can_add(self, chosen: list[PokemonSet], cand: PokemonSet, enforce_mega_cap: bool = True) -> bool:
        sp_key = _base_species_key(cand.species)
        item_key = normalize_id(cand.item)
        for existing in chosen:
            if _base_species_key(existing.species) == sp_key:
                return False
            if item_key and normalize_id(existing.item) == item_key:
                return False
        if enforce_mega_cap and cand.is_mega_stone_holder():
            mega_cnt = sum(1 for m in chosen if m.is_mega_stone_holder())
            if mega_cnt >= self.max_megas_per_team:
                return False
        return True

    def _ucb_score(self, sid: str) -> float:
        st = self.set_stats.get(sid)
        n_total = max(2, self.total_set_trials + 2)
        if not st or st["trials"] <= 0:
            # High exploration bonus so untested minor Pokemon get fair trials
            return 0.55 + self.ucb_c * math.sqrt(math.log(n_total))
        mean = st["total_fitness"] / st["trials"]
        return mean + self.ucb_c * math.sqrt(math.log(n_total) / st["trials"])

    def _record_bandit_feedback(self, evaluated: Sequence[EvaluatedTeam]) -> None:
        for ev in evaluated:
            for mon in ev.team.pokemon:
                sid = mon.set_id or normalize_id(mon.species)
                if sid not in self.set_stats:
                    self.set_stats[sid] = {
                        "set_id": sid,
                        "species": mon.species,
                        "item": mon.item,
                        "trials": 0,
                        "total_fitness": 0.0,
                        "is_curated": bool(getattr(mon, "is_curated", False)),
                    }
                self.set_stats[sid]["trials"] += 1
                self.set_stats[sid]["total_fitness"] += float(ev.fitness)
                self.total_set_trials += 1

    def top_performing_sets(self, min_trials: int = 2, top_k: int = 20) -> list[dict[str, Any]]:
        """Return sets ranked by empirical mean team fitness (great for dark-horse discovery)."""
        rows: list[dict[str, Any]] = []
        for sid, st in self.set_stats.items():
            if st["trials"] < min_trials:
                continue
            mean_fit = st["total_fitness"] / st["trials"]
            rows.append(
                {
                    "set_id": sid,
                    "species": st["species"],
                    "item": st["item"],
                    "trials": int(st["trials"]),
                    "mean_fitness": round(mean_fit, 4),
                    "ucb_score": round(self._ucb_score(sid), 4),
                    "is_curated": bool(st.get("is_curated", False)),
                }
            )
        rows.sort(key=lambda r: (r["mean_fitness"], r["trials"]), reverse=True)
        return rows[: max(1, top_k)]

    def _ordered_candidate_pool(self) -> list[PokemonSet]:
        pool = list(self.candidate_sets)
        if self.sampling_mode != "ucb":
            self._rng.shuffle(pool)
            return pool
        # Noisy UCB1 ordering: mixes strong empirical performers with untested dark horses
        scored = [
            (self._ucb_score(c.set_id) + self._rng.gauss(0.0, 0.14), c)
            for c in pool
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        return [c for _, c in scored]

    def _fill_team(self, base_mons: list[PokemonSet], name: str) -> Team:
        chosen = [copy.deepcopy(m) for m in base_mons]
        pool = self._ordered_candidate_pool()

        # Pass 1: enforce mega cap (<= 1 mega stone per team)
        for cand in pool:
            if len(chosen) >= 6:
                break
            if self._can_add(chosen, cand, enforce_mega_cap=True):
                chosen.append(copy.deepcopy(cand))

        # Pass 2: relax mega cap if candidate pool is tiny
        if len(chosen) < 6:
            for cand in pool:
                if len(chosen) >= 6:
                    break
                if self._can_add(chosen, cand, enforce_mega_cap=False):
                    chosen.append(copy.deepcopy(cand))

        if len(chosen) != 6:
            raise ValueError(
                f"Could not assemble a valid 6-Pokemon Reg M-D team from {len(self.candidate_sets)} candidate sets "
                "(need at least 6 distinct species with distinct items)."
            )
        return Team(name=name, pokemon=chosen, archetype="evolved")

    def sample_random_team(self, name: str) -> Team:
        return self._fill_team([], name=name)

    def _mutate_sp_spread(self, pset: PokemonSet) -> None:
        """Perturb Champions SP spread while preserving 0 <= sp <= 32 and sum(sp) <= 66."""
        sp = {s: int(pset.sp.get(s, 0)) for s in STATS}
        # Pick one stat to transfer SP from and one stat to transfer SP to
        nonzero = [s for s in STATS if sp[s] >= 2]
        under_cap = [s for s in STATS if sp[s] <= MAX_SP_PER_STAT - 2]
        if not nonzero or not under_cap:
            return
        donor = self._rng.choice(nonzero)
        receiver = self._rng.choice([s for s in under_cap if s != donor] or under_cap)
        delta = self._rng.choice([2, 4])
        delta = min(delta, sp[donor], MAX_SP_PER_STAT - sp[receiver])
        if delta <= 0:
            return
        sp[donor] -= delta
        sp[receiver] += delta
        # Ensure sum never exceeds MAX_TOTAL_SP
        excess = sum(sp.values()) - MAX_TOTAL_SP
        if excess > 0:
            sp[receiver] = max(0, sp[receiver] - excess)
        pset.sp = {k: v for k, v in sp.items() if v > 0}

    def crossover(self, parent1: Team, parent2: Team, child_name: str) -> Team:
        combined = list(parent1.pokemon) + list(parent2.pokemon)
        self._rng.shuffle(combined)
        chosen: list[PokemonSet] = []
        for mon in combined:
            if len(chosen) >= 6:
                break
            if self._can_add(chosen, mon, enforce_mega_cap=True):
                chosen.append(copy.deepcopy(mon))
        return self._fill_team(chosen, name=child_name)

    def _lookup_species_pool(self, species: str) -> Optional[dict[str, Any]]:
        if not self.species_pools:
            return None
        exact = self.species_pools.get(normalize_id(species))
        if exact:
            return exact
        return self.species_pools.get(_base_species_key(species))

    def _mutate_move_slot(self, pset: PokemonSet) -> bool:
        pool = self._lookup_species_pool(pset.species)
        if not pool or not pset.moves:
            return False
        viable_moves = list(pool.get("viable_moves", []))
        slot_idx = self._rng.randrange(len(pset.moves))
        kept_moves = [m for i, m in enumerate(pset.moves) if i != slot_idx]
        existing_ids = {normalize_id(m) for m in pset.moves}
        is_av = normalize_id(pset.item) == "assaultvest"
        is_choice = _is_choice_item(pset.item)
        has_trick_item = normalize_id(pset.item) in _TRICK_ITEMS

        # Track (move_type, category) of kept standard (non-priority, non-pivot) attacks
        kept_standard_attacks: set[tuple[str, str]] = set()
        for km in kept_moves:
            kinfo = lookup_move_info(km)
            if kinfo.category != "Status" and kinfo.priority <= 0 and kinfo.tag != "pivot":
                kept_standard_attacks.add((kinfo.move_type.lower(), kinfo.category))

        candidates = []
        for m in viable_moves:
            if normalize_id(m) in existing_ids:
                continue
            if is_av and _is_status_move(m):
                continue
            if is_choice and _is_bad_move_for_choice(m):
                continue
            if not has_trick_item and normalize_id(m) in _TRICK_MOVES:
                continue
            minfo = lookup_move_info(m)
            # Avoid redundant same-type & same-category standard attack (e.g. Earthquake + Stomping Tantrum)
            # while still permitting priority (Aqua Jet + Liquidation) and pivot (Volt Switch + Thunderbolt)
            if (
                minfo.category != "Status"
                and minfo.priority <= 0
                and minfo.tag != "pivot"
                and (minfo.move_type.lower(), minfo.category) in kept_standard_attacks
            ):
                continue
            candidates.append(m)

        if not candidates:
            return False
        pset.moves[slot_idx] = self._rng.choice(candidates)
        return True

    def _mutate_item_slot(self, pset: PokemonSet, team_mons: Sequence[PokemonSet]) -> bool:
        pool = self._lookup_species_pool(pset.species)
        if not pool:
            return False
        # Protect Mega-reliant low-BST Pokemon (e.g., Mawile BST=380, Sableye=380, Lopunny=480)
        # from losing their Mega Stone and turning into a dead non-Mega slot.
        if pset.is_mega_stone_holder() and pset.base_stats:
            bst = sum(int(v) for v in pset.base_stats.values())
            if 0 < bst < 490:
                return False

        viable_items = list(pool.get("viable_items", []))
        other_items = {normalize_id(m.item) for m in team_mons if m is not pset and m.item}
        other_megas = sum(1 for m in team_mons if m is not pset and m.is_mega_stone_holder())
        has_status = any(_is_status_move(mv) for mv in pset.moves)
        has_bad_choice_move = any(_is_bad_move_for_choice(mv) for mv in pset.moves)
        has_trick_move = any(normalize_id(mv) in _TRICK_MOVES for mv in pset.moves)
        cur_item_id = normalize_id(pset.item)
        is_ground_immune = (
            "flying" in {t.lower() for t in pset.types}
            or normalize_id(pset.ability) in {"levitate", "eartheater"}
        )

        candidates = []
        for it in viable_items:
            it_id = normalize_id(it)
            if not it_id or it_id == cur_item_id or it_id in other_items:
                continue
            if it_id == "airballoon" and is_ground_immune:
                continue
            if _is_mega_stone_name(it) and other_megas >= self.max_megas_per_team:
                continue
            if it_id == "assaultvest" and has_status:
                continue
            if it_id in _CHOICE_ITEMS and has_bad_choice_move:
                continue
            if has_trick_move and it_id not in _TRICK_ITEMS:
                continue
            candidates.append(it)

        if not candidates:
            return False
        pset.item = self._rng.choice(candidates)
        return True

    def _mutate_nature_slot(self, pset: PokemonSet) -> bool:
        pool = self._lookup_species_pool(pset.species)
        if not pool:
            return False
        cur = pset.nature.lower()
        candidates = [n for n in pool.get("viable_natures", []) if n.lower() != cur]
        if not candidates:
            return False
        pset.nature = self._rng.choice(candidates)
        return True

    def _apply_fine_tune_mutations(self, team: Team) -> None:
        """Apply move / item / nature / SP mutations on 1-2 slots, preserving Reg M-D legality."""
        if not team.pokemon:
            return
        target_indices = self._rng.sample(range(len(team.pokemon)), k=min(2, len(team.pokemon)))
        for idx in target_indices:
            mon = team.pokemon[idx]
            snapshot = copy.deepcopy(mon)
            changed = False
            if self.mutate_moves and self._rng.random() < 0.6:
                changed = self._mutate_move_slot(mon) or changed
            if self.mutate_item and self._rng.random() < 0.45:
                changed = self._mutate_item_slot(mon, team.pokemon) or changed
            if self.mutate_nature and self._rng.random() < 0.35:
                changed = self._mutate_nature_slot(mon) or changed
            if self.mutate_sp and self._rng.random() < 0.55:
                self._mutate_sp_spread(mon)
                changed = True

            # Verify live Showdown legality if bridge is available (ultra-fast via persistent worker)
            if changed and self.bridge is not None:
                try:
                    ok, _ = self.bridge.validate_single_set(mon.to_showdown_paste())
                    if not ok:
                        team.pokemon[idx] = snapshot
                except Exception:
                    pass

    def mutate(self, team: Team, name: str) -> Team:
        mons = [copy.deepcopy(m) for m in team.pokemon]
        has_fine_tuning = bool(self.species_pools) and (self.mutate_moves or self.mutate_item or self.mutate_nature)

        # If fine-tuning is enabled, sometimes keep all 6 species and purely optimize moves/items/natures/SP
        if has_fine_tuning and self._rng.random() < 0.4:
            mutated = Team(name=name, pokemon=mons, archetype="evolved")
        else:
            n_replace = 2 if self._rng.random() < 0.25 else 1
            drop_indices = set(self._rng.sample(range(len(mons)), k=min(n_replace, len(mons))))
            kept = [m for idx, m in enumerate(mons) if idx not in drop_indices]
            mutated = self._fill_team(kept, name=name)

        self._apply_fine_tune_mutations(mutated)
        return mutated

    # ------------------------------------------------------------------
    # Team evaluation
    # ------------------------------------------------------------------
    def _ensure_benchmark_packed(self) -> None:
        if self._matchup_evaluator is not None or self.bridge is None:
            return
        for bteam in self.benchmark_teams:
            if bteam.name not in self._benchmark_packed:
                self._benchmark_packed[bteam.name] = self.bridge.pack_team(bteam)

    def evaluate_team(self, team: Team, gen_idx: int, member_idx: int) -> EvaluatedTeam:
        self._ensure_benchmark_packed()
        details: dict[str, MatchupStats] = {}
        team_packed: Optional[str] = None
        if self._matchup_evaluator is None:
            if self.bridge is None:
                raise RuntimeError("ShowdownBridge is required when matchup_evaluator is not provided.")
            team_packed = self.bridge.pack_team(team)

        winrates: list[float] = []
        for b_idx, bteam in enumerate(self.benchmark_teams):
            game_seed = self.seed + gen_idx * 1009 + member_idx * 97 + b_idx * 17
            if self._matchup_evaluator is not None:
                stats = self._matchup_evaluator(team, bteam, game_seed)
            else:
                assert self.bridge is not None
                stats = evaluate_matchup(
                    bridge=self.bridge,
                    team1=team,
                    team2=bteam,
                    agent1_factory=self.agent_factory,
                    agent2_factory=self.agent_factory,
                    n_games=self.games_per_benchmark,
                    num_workers=self.num_workers,
                    swap_sides=True,
                    base_seed=game_seed,
                    team1_packed=team_packed,
                    team2_packed=self._benchmark_packed.get(bteam.name),
                )
            details[bteam.name] = stats
            winrates.append(stats.p1_winrate)

        avg_wr = sum(winrates) / len(winrates) if winrates else 0.0
        min_wr = min(winrates) if winrates else 0.0
        # Reward both high average winrate and resilience against the hardest meta matchup
        fitness = 0.75 * avg_wr + 0.25 * min_wr

        # Freerider / dead-slot check: penalize slots that are almost never brought in 6->3 preview
        total_picks_by_species: dict[str, int] = {}
        total_tracked_games = 0
        for st in details.values():
            if st.p1_slot_picks:
                total_tracked_games += max(0, st.p1_wins + st.p2_wins + st.ties)
                for sp, cnt in st.p1_slot_picks.items():
                    key = normalize_id(sp)
                    total_picks_by_species[key] = total_picks_by_species.get(key, 0) + int(cnt)

        if total_tracked_games > 0 and self.freerider_penalty > 0.0:
            unused_slots = 0
            for mon in team.pokemon:
                picks = total_picks_by_species.get(normalize_id(mon.species), 0)
                if (picks / total_tracked_games) < 0.05:
                    unused_slots += 1
            if unused_slots > 0:
                fitness = max(0.0, fitness - self.freerider_penalty * unused_slots)
            else:
                # Small bonus when all 6 team members genuinely contribute across matchups
                fitness = min(1.0, fitness + 0.02)

        return EvaluatedTeam(
            team=team,
            winrate=avg_wr,
            min_matchup_winrate=min_wr,
            fitness=fitness,
            details=details,
        )

    # ------------------------------------------------------------------
    # Checkpointing (for Google Drive persistence / Colab resume)
    # ------------------------------------------------------------------
    def _save_checkpoint(
        self,
        checkpoint_path: Path,
        generation: int,
        evaluated: list[EvaluatedTeam],
    ) -> None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "generation": generation,
            "seed": self.seed,
            "population_size": self.population_size,
            "games_per_benchmark": self.games_per_benchmark,
            "sampling_mode": self.sampling_mode,
            "total_set_trials": self.total_set_trials,
            "set_stats": self.set_stats,
            "history": self.history,
            "evaluated": [item.to_dict() for item in evaluated],
        }
        tmp_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(checkpoint_path)

    @staticmethod
    def _load_checkpoint(
        checkpoint_path: Path,
    ) -> tuple[int, list[Team], list[dict[str, Any]], list[EvaluatedTeam], dict[str, dict[str, Any]], int]:
        raw = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        gen = int(raw.get("generation", -1))
        history = list(raw.get("history", []))
        saved_stats = dict(raw.get("set_stats", {}))
        total_trials = int(raw.get("total_set_trials", 0))
        evaluated: list[EvaluatedTeam] = []
        teams: list[Team] = []
        for entry in raw.get("evaluated", []):
            team = Team.from_dict(entry["team"])
            teams.append(team)
            details: dict[str, MatchupStats] = {}
            for bname, d in entry.get("details", {}).items():
                details[bname] = MatchupStats(
                    team1_name=d.get("team1_name", team.name),
                    team2_name=d.get("team2_name", bname),
                    games=int(d.get("games", 0)),
                    p1_wins=int(d.get("p1_wins", 0)),
                    p2_wins=int(d.get("p2_wins", 0)),
                    ties=int(d.get("ties", 0)),
                    errors=int(d.get("errors", 0)),
                    avg_turns=float(d.get("avg_turns", 0.0)),
                )
            evaluated.append(
                EvaluatedTeam(
                    team=team,
                    winrate=float(entry.get("winrate", 0.0)),
                    min_matchup_winrate=float(entry.get("min_matchup_winrate", 0.0)),
                    fitness=float(entry.get("fitness", 0.0)),
                    details=details,
                )
            )
        return gen, teams, history, evaluated, saved_stats, total_trials

    # ------------------------------------------------------------------
    # Main Evolutionary Loop
    # ------------------------------------------------------------------
    def _breed_next_generation(self, ranked: list[EvaluatedTeam], gen_idx: int) -> list[Team]:
        elites = [copy.deepcopy(e.team) for e in ranked[: self.elite_count]]
        next_pop: list[Team] = list(elites)

        # Tournament selection + crossover/mutation
        parents_pool = ranked[: max(self.elite_count + 2, len(ranked) // 2)]
        child_idx = 0
        while len(next_pop) < self.population_size:
            child_idx += 1
            cname = f"gen{gen_idx:02d}_cand{child_idx:02d}"
            if self._rng.random() < 0.15:
                # Fresh immigrant to maintain diversity
                child = self.sample_random_team(cname)
            else:
                p1 = self._rng.choice(parents_pool).team
                p2 = self._rng.choice(parents_pool).team
                child = self.crossover(p1, p2, cname)
                if self._rng.random() < self.mutation_rate:
                    child = self.mutate(child, cname)
            next_pop.append(child)
        return next_pop

    def run(
        self,
        generations: int = 5,
        checkpoint_path: Optional[str | Path] = None,
        verbose: bool = True,
    ) -> list[EvaluatedTeam]:
        """Run evolutionary optimization, resuming from ``checkpoint_path`` if it exists."""
        ckpt = Path(checkpoint_path) if checkpoint_path is not None else None
        start_gen = 0
        evaluated: list[EvaluatedTeam] = []

        if ckpt is not None and ckpt.exists():
            saved_gen, _, saved_history, saved_eval, saved_stats, saved_trials = self._load_checkpoint(ckpt)
            self.history = saved_history
            if saved_stats:
                self.set_stats.update(saved_stats)
                self.total_set_trials = saved_trials
            evaluated = sorted(saved_eval, key=lambda x: x.fitness, reverse=True)
            start_gen = saved_gen + 1
            if verbose:
                print(f"[Teambuilder] Resumed from {ckpt} (completed gen {saved_gen}, best fitness={evaluated[0].fitness:.3f})")
            if start_gen >= generations:
                return evaluated
            population = self._breed_next_generation(evaluated, start_gen)
        else:
            population = []
            # Warm-start ~25% of gen00 from mutated strong meta cores + ~75% fresh full-dex exploration
            if self.seed_from_benchmarks and self.benchmark_teams:
                n_warm = max(1, min(len(self.benchmark_teams), self.population_size // 4))
                warm_sources = self._rng.sample(self.benchmark_teams, k=n_warm)
                for idx, src_team in enumerate(warm_sources):
                    try:
                        mutated_seed = self.mutate(src_team, f"gen00_warm{idx+1:02d}")
                        if not mutated_seed.validate_reg_md():
                            population.append(mutated_seed)
                    except Exception:
                        pass
            while len(population) < self.population_size:
                population.append(self.sample_random_team(f"gen00_cand{len(population)+1:02d}"))

        for gen in range(start_gen, generations):
            evaluated = [
                self.evaluate_team(team, gen_idx=gen, member_idx=idx)
                for idx, team in enumerate(population)
            ]
            evaluated.sort(key=lambda x: x.fitness, reverse=True)
            self._record_bandit_feedback(evaluated)

            best = evaluated[0]
            avg_fit = sum(e.fitness for e in evaluated) / len(evaluated)
            self.history.append(
                {
                    "generation": gen,
                    "best_team": best.team.name,
                    "best_fitness": round(best.fitness, 4),
                    "best_winrate": round(best.winrate, 4),
                    "best_min_winrate": round(best.min_matchup_winrate, 4),
                    "mean_fitness": round(avg_fit, 4),
                }
            )
            if verbose:
                print(
                    f"[Gen {gen:02d}] best={best.team.name} "
                    f"winrate={best.winrate:.1%} min={best.min_matchup_winrate:.1%} "
                    f"fitness={best.fitness:.3f} (pop_mean={avg_fit:.3f})"
                )
            if ckpt is not None:
                self._save_checkpoint(ckpt, generation=gen, evaluated=evaluated)

            if gen + 1 < generations:
                population = self._breed_next_generation(evaluated, gen + 1)

        return evaluated
