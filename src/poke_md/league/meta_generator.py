"""Empirical meta generator: samples realistic, legal Reg M-D opponent teams.

Weights every candidate set by benchmark/replay usage, curated priors and a non-zero
tail for niche Pokemon, and uses a teammate co-occurrence graph so sampled teams look
like real ranked cores while still covering the full dex via wildcard slots.
"""

from __future__ import annotations

import copy
import random
from collections import defaultdict
from typing import Optional, Sequence

from poke_md.league.nemesis import can_add, is_status_move, species_key
from poke_md.mechanics.team import PokemonSet, Team
from poke_md.showdown.protocol import normalize_id

_TAIL_WEIGHT = 0.25
_CURATED_WEIGHT = 1.0
_BENCHMARK_BOOST = 2.0
_SYNERGY_COEF = 1.5

_FALLBACK_ITEMS = (
    "Leftovers", "Sitrus Berry", "Focus Sash", "Life Orb", "Rocky Helmet", "Assault Vest",
    "Air Balloon", "Shuca Berry", "Weakness Policy", "Black Glasses", "Mystic Water",
    "Magnet", "Dragon Fang", "Choice Scarf", "Choice Band", "Choice Specs",
)
_NEEDS_NO_STATUS = {"assaultvest", "choicescarf", "choiceband", "choicespecs"}


class EmpiricalMetaGenerator:
    def __init__(
        self,
        candidate_sets: Sequence[PokemonSet],
        benchmark_teams: Sequence[Team] = (),
        species_weights: Optional[dict[str, float]] = None,
        wildcard_prob: float = 0.18,
        seed: int = 42,
    ) -> None:
        self.candidate_sets: list[PokemonSet] = [
            c for c in candidate_sets if c.species and (c.item or "").strip() and not c.validate()
        ]
        if len({species_key(c.species) for c in self.candidate_sets}) < 6:
            raise ValueError("Need candidate sets covering at least 6 distinct species")
        self.wildcard_prob = float(wildcard_prob)
        self.rng = random.Random(seed)
        self.species_weights: dict[str, float] = {}
        for k, v in (species_weights or {}).items():
            self.species_weights[normalize_id(k)] = float(v)
        self.cooccurrence: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.meta_weights: list[float] = [
            _CURATED_WEIGHT if c.is_curated else _TAIL_WEIGHT for c in self.candidate_sets
        ]
        self._by_species: dict[str, list[int]] = defaultdict(list)
        for i, c in enumerate(self.candidate_sets):
            self._by_species[species_key(c.species)].append(i)
        pool_items = {normalize_id(c.item): c.item for c in self.candidate_sets}
        self._fallback_items = [it for it in _FALLBACK_ITEMS if normalize_id(it) in pool_items]
        if benchmark_teams:
            self.update_weights_from_teams(benchmark_teams, boost=_BENCHMARK_BOOST)

    # ---------------------------------------------------------------- weights
    def _match_index(self, mon: PokemonSet) -> Optional[int]:
        if mon.set_id:
            for i, c in enumerate(self.candidate_sets):
                if c.set_id == mon.set_id:
                    return i
        idxs = self._by_species.get(species_key(mon.species), [])
        if not idxs:
            return None
        item = normalize_id(mon.item or "")
        for i in idxs:
            if normalize_id(self.candidate_sets[i].item) == item:
                return i
        moves = {normalize_id(m) for m in mon.moves}
        return max(idxs, key=lambda i: len(moves & {normalize_id(m) for m in self.candidate_sets[i].moves}))

    def update_weights_from_teams(self, teams: Sequence[Team], boost: float = 1.0) -> None:
        for team in teams:
            keys = []
            for mon in team.pokemon:
                sk = species_key(mon.species)
                keys.append(sk)
                idx = self._match_index(mon)
                if idx is not None:
                    self.meta_weights[idx] += boost
                self.species_weights[sk] = self.species_weights.get(sk, 1.0) + 0.25 * boost
            for a in keys:
                for b in keys:
                    if a != b:
                        self.cooccurrence[a][b] += boost

    def _weight(self, i: int) -> float:
        c = self.candidate_sets[i]
        sw = self.species_weights.get(species_key(c.species))
        if sw is None:
            sw = self.species_weights.get(normalize_id(c.species), 1.0)
        return max(1e-6, self.meta_weights[i] * max(0.0, sw))

    def _synergy(self, chosen: Sequence[PokemonSet], i: int) -> float:
        if not chosen:
            return 1.0
        sk = species_key(self.candidate_sets[i].species)
        total = 0.0
        for m in chosen:
            row = self.cooccurrence.get(species_key(m.species))
            if row:
                norm = max(row.values()) or 1.0
                total += row.get(sk, 0.0) / norm
        return 1.0 + _SYNERGY_COEF * total / len(chosen)

    # --------------------------------------------------------------- sampling
    def _pick(self, chosen: list[PokemonSet], wildcard: bool) -> Optional[int]:
        legal = [i for i, c in enumerate(self.candidate_sets) if can_add(chosen, c)]
        if not legal:
            return None
        if wildcard:
            return self.rng.choice(legal)
        weights = [self._weight(i) * self._synergy(chosen, i) for i in legal]
        return self.rng.choices(legal, weights=weights, k=1)[0]

    def sample_team(self, name: Optional[str] = None, allow_wildcard: bool = True) -> Team:
        for _ in range(50):
            chosen: list[PokemonSet] = []
            while len(chosen) < 6:
                wild = allow_wildcard and self.rng.random() < self.wildcard_prob
                idx = self._pick(chosen, wild)
                if idx is None:
                    break
                chosen.append(copy.deepcopy(self.candidate_sets[idx]))
            team = Team(name=name or "meta_gen", pokemon=chosen, archetype="empirical_meta")
            if len(chosen) == 6 and not team.validate_reg_md():
                return team
        raise RuntimeError("Could not sample a legal Reg M-D team from candidate_sets")

    def sample_teams(self, n: int, prefix: str = "meta_gen", allow_wildcard: bool = True) -> list[Team]:
        teams: list[Team] = []
        seen: set[frozenset[str]] = set()
        attempts = 0
        while len(teams) < n and attempts < max(50, n * 30):
            attempts += 1
            team = self.sample_team(name=f"{prefix}_{len(teams):04d}", allow_wildcard=allow_wildcard)
            comp = frozenset(species_key(p.species) for p in team.pokemon)
            if comp in seen:
                continue
            seen.add(comp)
            teams.append(team)
        return teams

    # ----------------------------------------------------------- replay import
    @staticmethod
    def _parse_log(log: str) -> dict[str, dict[str, dict]]:
        """Return {side: {species_key: {"species", "moves", "item", "mega"}}} from a replay log."""
        sides: dict[str, dict[str, dict]] = {"p1": {}, "p2": {}}
        nick: dict[str, str] = {}

        def entry(side: str, species: str) -> dict:
            sk = species_key(species)
            return sides[side].setdefault(sk, {"species": species, "moves": set(), "item": "", "mega": False})

        def resolve(ident: str) -> tuple[Optional[str], Optional[dict]]:
            side = ident[:2]
            if side not in sides:
                return None, None
            sk = nick.get(ident.split(":", 1)[0][:2] + ":" + ident.split(":", 1)[-1].strip())
            if sk is None or sk not in sides[side]:
                return side, None
            return side, sides[side][sk]

        for raw in log.splitlines():
            parts = raw.split("|")
            if len(parts) < 3:
                continue
            tag = parts[1]
            if tag == "poke" and len(parts) >= 4 and parts[2] in sides:
                entry(parts[2], parts[3].split(",")[0].strip())
            elif tag in ("switch", "drag", "replace") and len(parts) >= 4:
                ident = parts[2]
                side = ident[:2]
                if side not in sides:
                    continue
                species = parts[3].split(",")[0].strip()
                e = entry(side, species)
                nick[side + ":" + ident.split(":", 1)[-1].strip()] = species_key(e["species"])
            elif tag == "move" and len(parts) >= 4:
                _, e = resolve(parts[2])
                if e is not None and len(e["moves"]) < 4:
                    e["moves"].add(parts[3].strip())
            elif tag in ("-item", "-enditem") and len(parts) >= 4:
                _, e = resolve(parts[2])
                if e is not None and not e["item"] and not any("[from]" in p for p in parts[4:]):
                    e["item"] = parts[3].strip()
            elif tag == "-mega" and len(parts) >= 3:
                _, e = resolve(parts[2])
                if e is not None:
                    e["mega"] = True
                    if len(parts) >= 5 and parts[4].strip():
                        e["item"] = parts[4].strip()
        return sides

    def _best_set_for(self, info: dict, chosen: list[PokemonSet]) -> Optional[PokemonSet]:
        idxs = self._by_species.get(species_key(info["species"]), [])
        if not idxs:
            return None
        moves = {normalize_id(m) for m in info["moves"]}
        item = normalize_id(info["item"])

        def score(i: int) -> float:
            c = self.candidate_sets[i]
            s = len(moves & {normalize_id(m) for m in c.moves})
            if item and normalize_id(c.item) == item:
                s += 3.0
            if info["mega"] == c.is_mega_stone_holder():
                s += 1.0
            s += 0.5 if c.is_curated else 0.0
            s += 2.0 if can_add(chosen, c) else 0.0
            return s

        best = copy.deepcopy(self.candidate_sets[max(idxs, key=score)])
        if can_add(chosen, best):
            return best
        # Repair: replace a duplicate item / extra Mega Stone with a free fallback item
        used = {normalize_id(p.item) for p in chosen}
        has_status = any(is_status_move(m) for m in best.moves)
        for it in self._fallback_items:
            key = normalize_id(it)
            if key in used or (has_status and key in _NEEDS_NO_STATUS):
                continue
            fixed = copy.deepcopy(best)
            fixed.item = it
            fixed.set_id = (best.set_id or normalize_id(best.species)) + "-repaired"
            if can_add(chosen, fixed):
                return fixed
        return None

    def _team_from_side(self, side_info: dict[str, dict], name: str) -> Optional[Team]:
        if len(side_info) != 6:
            return None
        # Revealed Megas first so they keep their stone; then most-informed mons.
        infos = sorted(side_info.values(), key=lambda e: (not e["mega"], -len(e["moves"]) - bool(e["item"])))
        chosen: list[PokemonSet] = []
        for info in infos:
            pset = self._best_set_for(info, chosen)
            if pset is None:
                return None
            chosen.append(pset)
        team = Team(name=name, pokemon=chosen, archetype="replay")
        return team if not team.validate_reg_md() else None

    def fetch_replay_teams(
        self,
        format_id: str,
        max_replays: int = 30,
        max_pages: int = 3,
        timeout: float = 10.0,
    ) -> list[Team]:
        try:
            from poke_md.rl.replay_dataset import fetch_showdown_replay_ids, fetch_showdown_replay_log

            ids = fetch_showdown_replay_ids(format_id, max_pages=max_pages, timeout=timeout)
        except Exception:
            return []
        teams: list[Team] = []
        for rid in ids[: max(0, max_replays)]:
            try:
                log = fetch_showdown_replay_log(rid, timeout=timeout)
                sides = self._parse_log(log)
            except Exception:
                continue
            for side, info in sides.items():
                try:
                    team = self._team_from_side(info, name=f"replay_{rid}_{side}")
                except Exception:
                    team = None
                if team is not None:
                    teams.append(team)
        return teams
